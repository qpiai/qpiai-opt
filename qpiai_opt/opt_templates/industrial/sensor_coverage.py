"""Sensor and infrastructure placement for probabilistic or deterministic coverage."""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from ..._numeric import finite_sum_products
from ...opt_modeller import Binary, Continuous, Model, quicksum
from ...opt_modeller.converters import _preserves_energy_order
from ...opt_modeller.utils.exceptions import NumericalStabilityError
from .._base import (
    Solution,
    Template,
    _add_binary_limit_carries,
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
            if any(not hasattr(row, "items") for row in detection.values()):
                raise TypeError("detection must map each candidate to target probabilities")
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

    def _singleton_weights(self):
        """Round the total value of each site after combining its target contributions."""

        weights = [Fraction(float(weight)) for weight in self.weights]
        exact = [sum(weight * Fraction(float(p)) for weight, p in zip(weights, row) if weight and p)
                 for row in self.p]
        try:
            rounded = [float(value) for value in exact]
        except OverflowError as exc:
            raise NumericalStabilityError("A site's weighted detection exceeds binary64 range") from exc
        order = sorted(zip(exact, rounded))
        if any(value > 0 and not coefficient for value, coefficient in order) or any(
            a < b and r == c
            for (a, r), (b, c) in zip(order, order[1:])
        ):
            raise NumericalStabilityError("Binary64 cannot distinguish the weights of the candidate sites. Rescale the weights.")
        return rounded

    def _detection(self, chosen):
        """Return each target's detection probability ``1 - prod(1 - p)`` over the sensors
        ``chosen``, from a sum of log-miss terms: ``1 - p`` rounds to 1 for tiny ``p``."""

        if len(chosen) == 1:
            return self.p[chosen[0]].copy()
        with np.errstate(divide="ignore"):  # log(0) = -inf for a certain sensor
            return -np.expm1(np.log1p(-self.p[chosen]).sum(axis=0))

    def _meets(self, chosen):
        """Check the inclusive probability requirement in the input's exact units."""

        limit = 1 - Fraction(self.required)
        probabilities = self.p[chosen]
        meets = (probabilities >= self.required).any(axis=0)
        if limit and len(chosen) > 1:
            for j in np.flatnonzero(~meets):
                product = Fraction(1)
                for p in probabilities[:, j]:
                    if p:
                        product *= 1 - Fraction(float(p))
                        if product <= limit:
                            meets[j] = True
                            break
        return meets

    def _build(self, formulation, penalty):
        if self.core is not None:
            return self.core._build(formulation, penalty)
        if self.required is not None:
            if formulation != "MILP":
                raise ValueError("Required probabilities from probabilistic sensors use formulation='MILP'.")
            return self._requirement_milp()
        if formulation == "MILP":
            return self._coverage_milp()
        model = self._coverage_hubo(penalty)
        return _quadratized(model) if formulation == "QUBO" else model

    def _requirement_milp(self):
        x = [Binary(f"x[{i}]") for i in range(len(self.candidates))]
        model = Model("sensor_coverage")
        limit = 1 - Fraction(self.required)
        for j in range(len(self.targets)):
            seen = self._seen_by(j)
            direct = [x[i] for i in seen if self.p[i, j] >= self.required]
            partial = sorted((1 - Fraction(float(self.p[i, j])), int(i)) for i in seen
                             if self.p[i, j] < self.required)
            label = f"detect[{j}]"
            best = Fraction(1)
            for count, (miss, _) in enumerate(partial, 1):
                best *= miss
                if best <= limit:
                    break
            else:
                model.add_constraint(quicksum(direct) >= 1, label=label)
                continue
            # If the weakest count sensors also suffice, the probability rule
            # is exactly a cardinality constraint.
            if math.prod(miss for miss, _ in partial[-count:]) <= limit:
                model.add_constraint(quicksum(x[i] for _, i in partial) + count * quicksum(direct) >= count,
                                     label=label)
                continue
            misses, sites = zip(*partial)
            weights, cutoff = _detection_threshold(misses, limit)
            variables = [x[i] for i in sites] + direct
            weights.extend([cutoff] * len(direct))
            if sum(weights) < 2**45:
                model.add_constraint(quicksum(w * v for w, v in zip(weights, variables)) >= cutoff, label=label)
            else:
                _add_binary_limit_carries(model, variables, weights, sum(weights) - cutoff, label, complement=True)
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
        if self.max_sensors == 0:
            model.maximize(0)
            return model
        if len(x) <= 1 or self.max_sensors == 1:
            model.maximize(quicksum(c * v for c, v in zip(self._singleton_weights(), x) if c))
            return model
        detected = []
        for j in range(len(self.targets)):
            if not self.weights[j]:
                continue
            seen = self._seen_by(j)
            if not len(seen):
                continue
            largest = float(self.p[seen, j].max())
            unit = math.ldexp(1.0, math.frexp(largest)[1] - 1)
            # D is cumulative detection in units of the largest individual detection.
            # Each chosen sensor adds (p / unit) * (1 - unit * D).
            detection = 0
            upper = 0.0
            for k, i in enumerate(seen):
                probability = float(self.p[i, j])
                gain = probability / unit
                increment = Continuous(f"w[{j},{k}]", 0.0, gain)
                model.add_constraint(increment <= gain * x[i])
                if k:
                    model.add_constraint(increment <= gain - probability * detection)
                upper += gain
                following = Continuous(f"d[{j},{k}]", 0.0, upper)
                model.add_constraint(following == detection + increment)
                detection = following
            weight = float(self.weights[j]) * unit
            if not weight:
                raise NumericalStabilityError("Weighted detection is too small for the MILP objective")
            detected.append(weight * detection)
        model.maximize(quicksum(detected))
        return model

    def _coverage_hubo(self, penalty):
        x = [Binary(f"x[{i}]") for i in range(len(self.candidates))]
        variables = list(x)
        if self.max_sensors == 1:
            coefficients = self._singleton_weights()
            if penalty is None and (self.budget is not None or len(x) > 1):
                upper = math.fsum(coefficients) if self.budget is not None else max(coefficients, default=0.0)
                penalty = dyadic_penalty(upper)
            # A quadratic conflict per pair leaves the singleton coefficients
            # intact. Removing one sensor saves at least one conflict penalty.
            terms = [(value, (v,)) for v, value in zip(x, coefficients) if value]
            terms.extend((-penalty, (v, x[j])) for i, v in enumerate(x) for j in range(i + 1, len(x)))
            energy = polynomial(terms)
            if self.budget is not None:
                energy -= binary_budget_penalty(x, self.costs, self.budget, penalty)
            model = Model("sensor_coverage")
            model.maximize(energy)
            return model
        exact = {}
        all_detected_weight = Fraction()
        if self.max_sensors != 0:
            for j in range(len(self.targets)):
                if not self.weights[j]:
                    continue
                seen = self._seen_by(j)
                if len(seen) > _MAX_HUBO_FREQUENCY:
                    raise ValueError(f"Target {self.targets[j]!r} is seen from {len(seen)} sites, so its HUBO term would "
                                     f"expand into 2**{len(seen)} monomials; use formulation='MILP'")
                weight = Fraction(float(self.weights[j]))
                miss = Fraction(1)
                expansion = []
                for i in seen:
                    probability = Fraction(float(self.p[i, j]))
                    miss *= 1 - probability
                    expansion += [(m + (int(i),), -c * probability) for m, c in expansion]
                    expansion.append(((int(i),), weight * probability))
                for monomial, coefficient in expansion:
                    exact[monomial] = exact.get(monomial, 0) + coefficient
                all_detected_weight += weight * (1 - miss)
        try:
            coefficients = {key: float(value) for key, value in exact.items()}
        except OverflowError as exc:
            raise NumericalStabilityError("Weighted detection coefficients exceed binary64 range") from exc
        errors = {key: Fraction(value) - exact[key] for key, value in coefficients.items() if value != exact[key]}
        if errors and not _preserves_energy_order(exact, errors):
            raise NumericalStabilityError(
                "Binary64 coefficients cannot preserve the weighted detection objective. Rescale weights or use MILP."
            )
        energy = polynomial([(c, tuple(x[i] for i in key)) for key, c in coefficients.items() if c])
        if penalty is None and (self.budget is not None or self.max_sensors is not None and self.max_sensors < len(x)):
            try:
                penalty = dyadic_penalty(float(all_detected_weight))
            except OverflowError as exc:
                raise NumericalStabilityError("The detection objective needs a penalty beyond binary64 range") from exc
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
            meets = self._meets(chosen)
            for j in np.flatnonzero(meets != (detection >= self.required)):
                detection[j] = float(1 - math.prod(1 - Fraction(float(p)) for p in self.p[chosen, j]))
            violations += [f"Target {self.targets[j]!r} does not meet the required detection probability "
                           f"of {self.required:.17g}" for j in np.flatnonzero(~meets)]
            objective = cost
        else:
            objective = finite_sum_products(zip(self.weights, detection))
        return SensorCoverageSolution(objective, tuple(violations), result, [self.candidates[i] for i in chosen],
                                dict(zip(self.targets, detection.tolist())))


def _log_units(miss, bits):
    """Integer lower and upper bounds for minus log(miss) in units of 2**-bits."""

    exponent = miss.denominator.bit_length() - miss.numerator.bit_length() + 1
    roots = max(bits.bit_length() + 2, exponent.bit_length())
    guard = 32
    while True:
        precision = bits + roots + guard
        unit = 1 << precision
        lower, remainder = divmod(miss.numerator << precision, miss.denominator)
        upper = lower + bool(remainder)
        if not lower:
            guard *= 2
            continue
        # Let r = miss**(1 / 2**roots). Repeated integer square roots enclose
        # r near one, where the series for -log(r) converges quickly.
        for _ in range(roots):
            lower = math.isqrt(lower << precision)
            upper = math.isqrt((upper << precision) - 1) + 1
        small, large = unit - upper, unit - lower
        lo_power, hi_power = small, large
        lo, hi, k = 0, 0, 1
        while hi_power > 2:
            lo += lo_power // k
            hi += (hi_power + k - 1) // k
            lo_power = (lo_power * small) >> precision
            hi_power = (hi_power * large + unit - 1) >> precision
            k += 1
        # The remaining terms of sum(t**k / k) are bounded by a geometric sum.
        hi += (hi_power * unit + lower - 1) // lower
        lower_units = lo >> guard
        upper_units = (hi + (1 << guard) - 1) >> guard
        if upper_units - lower_units <= 2:
            return lower_units, upper_units
        guard += 16


def _detection_threshold(misses, limit):
    """Return an integer threshold equivalent to the probability requirement."""

    if len(misses) <= 24:
        bounds = [_log_units(miss, 36) for miss in misses]
        low, high = _log_units(limit, 36)
        weights = [hi for _, hi in bounds]
        safe = high + sum(hi - lo for lo, hi in bounds)
        # Only activities in [low, safe) can disagree with the compact row.
        # Meet in the middle to find and check these assignments exactly.
        middle = len(misses) // 2
        halves = []
        for start, end in ((0, middle), (middle, len(misses))):
            states = [(0, Fraction(1))]
            for k in range(start, end):
                states += [(activity + weights[k], product * misses[k]) for activity, product in states]
            halves.append(states)
        left, right = halves
        right.sort(key=lambda state: state[0])
        activities = [activity for activity, _ in right]
        feasible, forbidden = safe, low - 1
        checked = 0
        for activity, product in left:
            first = bisect_left(activities, low - activity)
            last = bisect_right(activities, safe - 1 - activity)
            checked += last - first
            if checked > 2**18:
                break
            for other, other_product in right[first:last]:
                total = activity + other
                if product * other_product <= limit:
                    feasible = min(feasible, total)
                else:
                    forbidden = max(forbidden, total)
            if forbidden >= feasible:
                break
        else:
            return [min(w, feasible) for w in weights], feasible

    # Products of the misses and the threshold are dyadic. A nonzero gap is
    # at least 2**-denominator_bits. Minus log has slope magnitude at least
    # one on (0, 1], so this also bounds the separation in log units.
    denominator_bits = max(limit.denominator.bit_length() - 1,
                           sum(value.denominator.bit_length() - 1 for value in misses))
    bits = denominator_bits + (2 * len(misses) + 4).bit_length()
    bounds = {miss: _log_units(miss, bits) for miss in dict.fromkeys(misses)}
    cutoff = _log_units(limit, bits)[0]
    return [min(bounds[miss][1], cutoff) for miss in misses], cutoff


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
