"""Sensor and infrastructure placement for probabilistic or deterministic coverage."""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from ...opt_modeller import Binary, Continuous, Model, quicksum
from ...opt_modeller.utils.exceptions import NumericalStabilityError
from .._base import (
    Solution,
    Template,
    _quadratized,
    binary_budget_penalty,
    budget_exceeded,
    dyadic_penalty,
    finite_real,
    polynomial,
    positive_integer,
    real_array,
    slack_weights,
    squared_penalty,
)
from ..combinatorial.set_systems import _MAX_HUBO_FREQUENCY, MaximumCoverage, SetCover


@dataclass(frozen=True)
class SensorCoverageSolution(Solution):
    """``sensors`` lists the chosen candidate sites and ``detection`` maps each target to
    its detection probability. ``objective`` is the expected detected target weight (with a
    budget) or the sensor cost (with a required probability)."""

    sensors: list
    detection: dict


class SensorCoverageOptimization(Template):
    """Place sensors (cameras, detectors, gauges, base stations) at candidate sites.

    ``detection`` gives the probability that a sensor at each candidate detects each target:
    a candidates-by-targets matrix, or a mapping from candidate to ``{target: probability}``
    (missing pairs are 0). Sensors detect independently, so a target is detected with
    probability ``1 - prod(1 - p)`` over the chosen sensors; probabilities of 0 and 1 give
    deterministic coverage. ``costs`` maps candidates to costs (default 1) and ``weights``
    targets to importance (default 1).

    With a ``budget`` on total cost and/or ``max_sensors``, the expected detected weight is
    maximized. With ``required_probability``, every target must be detected with at least
    that probability at least cost.
    """

    formulations = ("MILP", "HUBO", "QUBO")

    def __init__(self, detection, *, costs=None, weights=None, budget=None, max_sensors=None, required_probability=None):
        if hasattr(detection, "items"):
            self.candidates = list(detection)
            self.targets = list(dict.fromkeys(t for row in detection.values() for t in row))
            index = {t: j for j, t in enumerate(self.targets)}
            self.p = np.zeros((len(self.candidates), len(self.targets)))
            for i, row in enumerate(detection.values()):
                for t, value in row.items():
                    self.p[i, index[t]] = finite_real(value, "detection probability", nonnegative=True)
        else:
            self.p = real_array(detection, "detection", ndim=2, nonnegative=True)
            self.candidates, self.targets = list(range(self.p.shape[0])), list(range(self.p.shape[1]))
        if (self.p > 1).any():
            raise ValueError("Detection probabilities must lie in [0, 1]")
        self.costs = _values(costs, self.candidates, "costs")
        self.weights = _values(weights, self.targets, "weights")
        if (self.costs < 0).any() or (self.weights < 0).any():
            raise ValueError("costs and weights must be non-negative")
        self.deterministic = bool(np.isin(self.p, (0.0, 1.0)).all())
        self.budget = None if budget is None else finite_real(budget, "budget", nonnegative=True)
        self.max_sensors = None if max_sensors is None else positive_integer(max_sensors, "max_sensors", minimum=0)
        self.required = None if required_probability is None else finite_real(required_probability, "required_probability")
        if self.required is not None:
            if not 0 < self.required <= 1:
                raise ValueError("required_probability must lie in (0, 1]")
            if self.budget is not None or self.max_sensors is not None:
                raise ValueError("Give a budget or max_sensors to maximize coverage, or required_probability to "
                                 "cover every target at least cost, not both")
            short = [self.targets[j] for j in np.flatnonzero(~self._meets(list(range(len(self.candidates)))))]
            if short:
                raise ValueError(f"Target {short[0]!r} cannot reach the required probability even with every sensor")
        elif self.budget is None and self.max_sensors is None:
            raise ValueError("Give a budget or max_sensors to maximize coverage, or required_probability to cover every target")
        # Deterministic problems are set problems.
        subsets = {i: np.flatnonzero(self.p[i] == 1).tolist() for i in range(len(self.candidates))}
        self.core = None
        if self.deterministic and self.required is not None:
            self.core = SetCover(subsets, self.costs, universe=range(len(self.targets)))
        elif self.deterministic and (self.budget is None) != (self.max_sensors is None):
            limit = self.budget if self.budget is not None else self.max_sensors
            self.core = MaximumCoverage(subsets, limit, costs=self.costs if self.budget is not None else None,
                                        element_weights=dict(enumerate(self.weights)))

    # Probabilities ---------------------------------------------------------------------------

    def _seen_by(self, j):
        return np.flatnonzero(self.p[:, j] > 0)

    def _detection(self, chosen):
        """Return each target's detection probability ``1 - prod(1 - p)`` over the sensors
        ``chosen``, from a sum of log-miss terms: ``1 - p`` rounds to 1 for tiny ``p``."""

        with np.errstate(divide="ignore"):  # log(0) = -inf for a certain sensor
            return -np.expm1(np.log1p(-self.p[chosen]).sum(axis=0))

    def _meets(self, chosen):
        """Return whether the sensors ``chosen`` detect each target with the required
        probability, as the MILP states it: certainty needs a certain sensor."""

        probabilities = self.p[chosen]
        direct = (probabilities >= self.required).any(axis=0)
        if self.required == 1 or len(chosen) <= 1:
            return direct
        need = -math.log1p(-self.required)
        with np.errstate(divide="ignore", under="ignore"):
            gains = np.minimum(-np.log1p(-probabilities), need) / need
        total = gains.sum(axis=0)
        meets = direct | (total >= 1)
        borderline = np.flatnonzero(~direct & (np.abs(total - 1) <= 8 * len(chosen) * np.finfo(float).eps))
        if len(borderline):
            permitted_miss = 1 - Fraction(self.required)
            for j in borderline:
                miss = math.prod(1 - Fraction(float(p)) for p in probabilities[:, j] if p)
                meets[j] = miss <= permitted_miss
        return meets

    def _build(self, formulation, penalty):
        if self.core is not None:
            return self.core._build(formulation, penalty)
        if self.required is not None:
            if formulation != "MILP":
                raise ValueError("A required detection probability is a log-linear constraint without an exact "
                                 f"{formulation} form; use formulation='MILP'")
            return self._requirement_milp()
        if formulation == "MILP":
            return self._coverage_milp()
        model = self._coverage_hubo(penalty)
        return _quadratized(model) if formulation == "QUBO" else model

    def _requirement_milp(self):
        x = [Binary(f"x[{i}]") for i in range(len(self.candidates))]
        model = Model("sensor_coverage")
        need = math.inf if self.required == 1 else -math.log1p(-self.required)
        for j in range(len(self.targets)):
            seen = self._seen_by(j)
            if math.isinf(need):
                certain = [x[i] for i in seen if self.p[i, j] == 1]
                model.add_constraint(quicksum(certain) >= 1, label=f"detect[{j}]")
                continue
            # 1 - prod(1 - p) >= alpha  <=>  sum -ln(1 - p) x >= -ln(1 - alpha); capping each
            # term at the requirement keeps the constraint exact and finite. Express the
            # row in billionths of the target so absolute solver tolerances cannot hide
            # a substantial relative shortfall at small probabilities.
            gains = [min(-math.log1p(-self.p[i, j]) if self.p[i, j] < 1 else math.inf, need) / need
                     for i in seen]
            model.add_constraint(quicksum((1e9 * g) * x[i] for g, i in zip(gains, seen)) >= 1e9,
                                 label=f"detect[{j}]")
            partial = {i for i in seen if self.p[i, j] < self.required}
            if partial:
                model.add_constraint(quicksum(x[i] if i in partial else 2 * x[i] for i in seen) >= 2,
                                     label=f"min_detectors[{j}]")
        model.minimize(quicksum(float(c) * x[i] for i, c in enumerate(self.costs) if c))
        return model

    def _limits(self, model, x):
        if self.budget is not None:
            affordable = self.costs <= self.budget
            for i in np.flatnonzero(~affordable):
                model.add_constraint(x[i] == 0, label=f"budget_excludes[{i}]")
            model.add_constraint(quicksum(float(self.costs[i]) * x[i] for i in np.flatnonzero(affordable)
                                          if self.costs[i]) <= self.budget, label="budget")
        if self.max_sensors is not None:
            model.add_constraint(quicksum(x) <= self.max_sensors, label="max_sensors")

    def _coverage_milp(self):
        x = [Binary(f"x[{i}]") for i in range(len(self.candidates))]
        model = Model("sensor_coverage")
        self._limits(model, x)
        detected = []
        for j in range(len(self.targets)):
            if not self.weights[j]:
                continue
            # Miss probability, one chosen sensor at a time: m_k = m_{k-1} (1 - p_k x_k).
            # Maximizing detection pushes each w_k = m_{k-1} x_k to its upper bounds.
            miss = 1.0
            for k, i in enumerate(self._seen_by(j)):
                w = Continuous(f"w[{j},{k}]", 0.0, 1.0)
                model.add_constraint(w <= x[i])
                model.add_constraint(w <= miss)
                following = Continuous(f"m[{j},{k}]", 0.0, 1.0)
                model.add_constraint(following == miss - float(self.p[i, j]) * w)
                miss = following
            detected.append(float(self.weights[j]) * (1 - miss))
        model.maximize(quicksum(detected))
        return model

    def _coverage_hubo(self, penalty):
        x = [Binary(f"x[{i}]") for i in range(len(self.candidates))]
        variables = list(x)
        terms = []
        for j in range(len(self.targets)):
            seen = self._seen_by(j)
            if not self.weights[j]:
                continue
            if len(seen) > _MAX_HUBO_FREQUENCY:
                raise ValueError(f"Target {self.targets[j]!r} is seen from {len(seen)} sites, so its HUBO term would "
                                 f"expand into 2**{len(seen)} monomials; use formulation='MILP'")
            # weight (1 - prod(1 - p x)) expanded over subsets of the sites that see it.
            expansion = [((), 1.0)]
            for i in seen:
                expansion = [e for m, c in expansion for e in ((m, c), (m + (x[i],), -c * float(self.p[i, j])))]
            # The empty monomial cancels: weight * 1 - weight * 1.
            terms += [(-float(self.weights[j]) * c, m) for m, c in expansion if m]
        energy = polynomial([(c, m) for c, m in terms if c])
        if penalty is None:
            # The expected detected weight lies between 0 and its value with every sensor, for
            # any selection; a bound at that scale keeps small detection probabilities
            # distinguishable beside the penalty.
            penalty = dyadic_penalty(math.fsum(self.weights * self._detection(list(range(len(self.candidates))))))
        if self.budget is not None:
            energy = energy - binary_budget_penalty(x, self.costs, self.budget, penalty)
        if self.max_sensors is not None and self.max_sensors < len(x):
            bits = slack_weights(self.max_sensors)
            start = len(variables)
            variables += [Binary(f"s[count,{b}]") for b in range(len(bits))]
            group = np.r_[np.arange(len(x)), np.arange(start, start + len(bits))]
            energy = energy - squared_penalty(variables, [group], [np.concatenate((np.ones(len(x)), bits))],
                                              [self.max_sensors], penalty)
        model = Model("sensor_coverage")
        model.maximize(energy)
        return model

    def _decode(self, values, result):
        chosen = [i for i in range(len(self.candidates)) if values[f"x[{i}]"] > 0.5]
        decoded = self.evaluate([self.candidates[i] for i in chosen], result)
        if self.required is not None and result is not None and not decoded.feasible:
            raise NumericalStabilityError(f"Solver placement fails the detection requirement: {decoded.violations[0]}")
        return decoded

    def evaluate(self, sensors, result=None):
        """Return the solution placing ``sensors`` (candidate labels), with its value and
        every violated limit or requirement."""

        position = {c: i for i, c in enumerate(self.candidates)}
        sensors = list(sensors)
        unknown = [c for c in sensors if c not in position]
        if unknown:
            raise ValueError(f"Sensor {unknown[0]!r} is not a candidate site")
        chosen = sorted({position[c] for c in sensors})
        detection = self._detection(chosen)
        cost = math.fsum(self.costs[chosen])
        violations = []
        if self.budget is not None and budget_exceeded(self.costs[chosen], self.budget, cost):
            violations.append(f"The sensors cost {cost:.17g}, beyond the budget {self.budget:.17g}")
        if self.max_sensors is not None and len(chosen) > self.max_sensors:
            violations.append(f"{len(chosen)} sensors are placed, more than {self.max_sensors}")
        if self.required is not None:
            violations += [f"Target {self.targets[j]!r} is detected with probability {detection[j]:.17g}, below "
                           f"{self.required:g}" for j in np.flatnonzero(~self._meets(chosen))]
            objective = cost
        else:
            objective = math.fsum(self.weights * detection)
        return SensorCoverageSolution(objective, tuple(violations), result, [self.candidates[i] for i in chosen],
                                dict(zip(self.targets, detection.tolist())))


def _values(values, labels, name):
    if values is None:
        return np.ones(len(labels))
    if hasattr(values, "items"):
        unknown = [k for k in values if k not in set(labels)]
        if unknown:
            raise ValueError(f"{name} names unknown {unknown[0]!r}")
        return real_array([values.get(k, 1.0) for k in labels], name)
    array = real_array(values, name, ndim=1)
    if len(array) != len(labels):
        raise ValueError(f"{name} needs one value per entry")
    return array
