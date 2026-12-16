"""Data association for multi-object tracking: 2-D (track-to-measurement) and multi-sensor or
multi-scan (S-D) assignment."""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass

import numpy as np

from ...opt_modeller import Binary, Continuous, Model, quicksum
from .._base import (
    Solution,
    Template,
    anchored_linear_terms,
    binary_energy,
    finite_real,
    real_array,
    strictly_above,
)


@dataclass(frozen=True)
class AssociationSolution(Solution):
    """``associations`` lists the selected hypotheses as tuples with one measurement index
    (or ``None``) per list; ``unassigned`` maps each list to its measurements left out
    (missed tracks or false alarms). ``objective`` is the total cost."""

    associations: list
    unassigned: dict


class MeasurementAssociation(Template):
    """Associate measurements across lists (tracks, sensors or scans) at least total cost.

    ``sizes`` gives the number of measurements in each list. ``hypotheses`` lists
    ``(members, cost)``: ``members`` holds one measurement index or ``None`` per list, and
    ``cost`` is the hypothesis's negative log-likelihood (ratio). Every measurement belongs
    to at most one selected hypothesis; one left out costs its ``unassigned_costs`` (a number,
    one number per list, or one value per measurement of each list), such as the cost of a
    missed detection or a false alarm.

    ``from_costs`` builds the two-dimensional track-to-measurement problem and
    ``from_tracks`` its gated likelihood costs from Kalman predictions.
    """

    formulations = ("MILP", "QUBO")

    def __init__(self, hypotheses, sizes, *, unassigned_costs=0.0):
        sizes = list(sizes)
        if not sizes or any(not isinstance(s, numbers.Integral) or isinstance(s, bool) or s < 0 for s in sizes):
            raise ValueError("sizes must list a non-negative count of measurements per list")
        self.sizes = [int(v) for v in sizes]
        L = len(self.sizes)
        self.unassigned = []
        if not hasattr(unassigned_costs, "__len__"):
            value = finite_real(unassigned_costs, "unassigned_costs")
            self.unassigned = [np.full(s, value) for s in self.sizes]
        else:
            if len(unassigned_costs) != L:
                raise ValueError("unassigned_costs needs one entry per list")
            for s, entry in zip(self.sizes, unassigned_costs):
                row = real_array(entry, "unassigned_costs")  # one list's number or per-measurement costs
                row = np.full(s, float(row)) if row.ndim == 0 else row
                if row.shape != (s,):
                    raise ValueError("unassigned_costs per list must be one number or one per measurement")
                self.unassigned.append(row)
        members, costs, seen = [], [], {}
        for entry in hypotheses:
            if len(entry) != 2:
                raise ValueError(f"Hypothesis {entry!r} must be (members, cost)")
            tup, cost = tuple(entry[0]), entry[1]
            if len(tup) != L:
                raise ValueError(f"Hypothesis {tup!r} needs one entry per list ({L})")
            for s, i in enumerate(tup):
                if i is not None and (not isinstance(i, numbers.Integral) or isinstance(i, bool) or not 0 <= i < self.sizes[s]):
                    raise ValueError(f"Hypothesis {tup!r} names a measurement outside list {s}")
            tup = tuple(None if i is None else int(i) for i in tup)
            if all(i is None for i in tup):
                continue
            cost = finite_real(cost, f"cost of hypothesis {tup!r}")
            if tup in seen:  # the same association listed twice: keep the cheaper cost
                costs[seen[tup]] = min(costs[seen[tup]], cost)
                continue
            seen[tup] = len(members)
            members.append(tup)
            costs.append(cost)
        self.hypotheses = members
        self.costs = np.array(costs)
        # Selecting a hypothesis saves the unassigned costs of its measurements: one rounding
        # of the exact difference, so its sign is exact.
        self.constant = math.fsum(float(u) for row in self.unassigned for u in row)
        self.reduced = np.array([math.fsum([c, *(-self.unassigned[s][i] for s, i in enumerate(h) if i is not None)])
                                 for h, c in zip(members, costs)])
        self.users = {}
        for k, h in enumerate(members):
            for s, i in enumerate(h):
                if i is not None:
                    self.users.setdefault((s, i), []).append(k)

    @classmethod
    def from_costs(cls, costs, *, miss_costs=0.0, false_alarm_costs=0.0):
        """Two-dimensional association: ``costs[t][m]`` of assigning measurement ``m`` to
        track ``t`` (``inf`` outside the gate), ``miss_costs`` of a track left without a
        measurement and ``false_alarm_costs`` of a measurement left without a track."""

        matrix = real_array(costs, "costs", ndim=2, allow_infinite=True)
        if np.isneginf(matrix).any():
            raise ValueError("costs cannot be -inf")
        tracks, measurements = matrix.shape
        hypotheses = [((t, m), float(matrix[t, m])) for t in range(tracks) for m in range(measurements)
                      if np.isfinite(matrix[t, m])]
        return cls(hypotheses, (tracks, measurements), unassigned_costs=(miss_costs, false_alarm_costs))

    @classmethod
    def from_tracks(cls, predictions, covariances, measurements, *, detection_probability=0.9,
                    clutter_density=1e-3, gate_probability=0.99):
        """Global nearest-neighbour association from predicted measurements of the tracks and
        their innovation covariances ``S``: assigning measurement ``z`` to a track costs
        ``-ln(P_D N(z; z_hat, S) / clutter_density)``, a missed track ``-ln(1 - P_D)`` and
        pairs outside the ``gate_probability`` chi-square gate are not considered."""

        from scipy.stats import chi2

        z_hat = real_array(predictions, "predictions", ndim=2)
        cov = real_array(covariances, "covariances", ndim=3)
        z = real_array(measurements, "measurements", ndim=2)
        dim = z_hat.shape[1]
        if cov.shape != (len(z_hat), dim, dim) or (len(z) and z.shape[1] != dim):
            raise ValueError("predictions, covariances and measurements must agree in count and dimension")
        pd = finite_real(detection_probability, "detection_probability", nonnegative=True)
        density = finite_real(clutter_density, "clutter_density", nonnegative=True)
        gate = finite_real(gate_probability, "gate_probability", nonnegative=True)
        if not 0 < pd < 1 or density <= 0 or not 0 < gate <= 1:
            raise ValueError("detection_probability and gate_probability must lie in (0, 1) and (0, 1], clutter_density be positive")
        threshold = chi2.ppf(gate, dim) if gate < 1 else math.inf
        costs = np.full((len(z_hat), len(z)), math.inf)
        for t in range(len(z_hat)):
            S = cov[t]
            if np.abs(S - S.T).max() > 1e-9 * np.abs(S).max():
                raise ValueError(f"The covariance of track {t} is not symmetric")
            # A Cholesky factor exists exactly when S is positive definite. The symmetric part
            # is formed without S + S.T, which overflows for entries above half the float range.
            try:
                lower = np.linalg.cholesky(S + (S.T - S) / 2)
            except np.linalg.LinAlgError as exc:
                raise ValueError(f"The covariance of track {t} is not positive definite") from exc
            logdet = dim * math.log(2 * math.pi) + 2 * math.fsum(np.log(np.diag(lower)))
            for m in range(len(z)):
                w = np.linalg.solve(lower, z[m] - z_hat[t])
                d2 = float(w @ w)
                if d2 <= threshold:
                    # A difference of logarithms: pd / density overflows for a tiny density.
                    costs[t, m] = 0.5 * d2 + 0.5 * logdet - math.log(pd) + math.log(density)
        return cls.from_costs(costs, miss_costs=-math.log1p(-pd), false_alarm_costs=0.0)

    def _build(self, formulation, penalty):
        y = [Binary(f"y[{k}]") for k in range(len(self.hypotheses))]
        model = Model("measurement_association")
        useful = [k for k in range(len(y)) if self.reduced[k] < 0]  # others never lower the cost
        keep = set(useful)
        if formulation == "MILP":
            # The costs enter as given, with u = 1 - (selected users) per measurement, rather
            # than as reduced costs c - u: a reduced cost rounds, and when u dwarfs c that
            # rounding can erase the order of the hypotheses.
            cost, constant = [], []
            for s, size in enumerate(self.sizes):
                for i in range(size):
                    chosen = [y[k] for k in self.users.get((s, i), ()) if k in keep]
                    u = float(self.unassigned[s][i])
                    if not chosen:
                        constant.append(u)
                    elif u:
                        left = Continuous(f"u[{s},{i}]", 0.0, 1.0)
                        model.add_constraint(quicksum(chosen) + left == 1, label=f"measurement[{s},{i}]")
                        cost.append(u * left)
                    elif len(chosen) > 1:
                        model.add_constraint(quicksum(chosen) <= 1, label=f"measurement[{s},{i}]")
            cost += [float(self.costs[k]) * y[k] for k in useful]
            model.minimize(quicksum(cost) + math.fsum(constant))
            return model
        if penalty is None:
            # Dropping one hypothesis of a conflicting pair loses at most its saving.
            penalty = strictly_above(max([0.0, *(-self.reduced[k] for k in useful)]))
        pairs = {(a, b) for users in self.users.values() for n, a in enumerate(users) for b in users[n + 1:]
                 if a in keep and b in keep}
        pairs = np.array(sorted(pairs), dtype=np.int64).reshape(-1, 2)
        residuals = []
        for k in useful:
            terms = [self.costs[k], *(-self.unassigned[s][i] for s, i in enumerate(self.hypotheses[k])
                                     if i is not None), -self.reduced[k]]
            parts = []
            while residual := math.fsum(terms):
                parts.append(residual)
                terms.append(-residual)
            residuals.append(parts)
        energy = binary_energy(y, (np.array(useful, dtype=np.int64), self.reduced[useful]),
                               (pairs[:, 0], pairs[:, 1], np.full(len(pairs), penalty)), self.constant)
        for column in range(max(map(len, residuals), default=0)):
            pieces = [(y[k], parts[column]) for k, parts in zip(useful, residuals) if column < len(parts)]
            energy += anchored_linear_terms(pieces, name=f"r[{column}]")
        model.minimize(energy)
        return model

    def _decode(self, values, result):
        chosen = [k for k in range(len(self.hypotheses)) if values[f"y[{k}]"] > 0.5]
        return self.evaluate([self.hypotheses[k] for k in chosen], result)

    def evaluate(self, associations, result=None):
        """Return the solution selecting ``associations`` (hypothesis tuples), with its cost
        and every measurement used twice."""

        index = {h: k for k, h in enumerate(self.hypotheses)}
        associations = [tuple(h) for h in associations]  # read once: it may be an iterator
        violations, used, cost = [], {}, []
        for h in associations:
            if h not in index:
                violations.append(f"{h!r} is not a listed hypothesis")
                continue
            cost.append(self.costs[index[h]])
            for s, i in enumerate(h):
                if i is not None:
                    used[s, i] = used.get((s, i), 0) + 1
        violations += [f"Measurement {i} of list {s} is used {n} times" for (s, i), n in used.items() if n > 1]
        unassigned = {s: [i for i in range(size) if (s, i) not in used] for s, size in enumerate(self.sizes)}
        # The selected costs plus those of the measurements left out, summed exactly.
        cost += [self.unassigned[s][i] for s, members in unassigned.items() for i in members]
        return AssociationSolution(math.fsum(cost), tuple(violations), result, associations, unassigned)
