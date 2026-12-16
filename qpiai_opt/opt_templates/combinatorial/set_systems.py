"""Set systems: weighted set cover, set packing, set partitioning and maximum coverage."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np

from ...opt_modeller import Binary, Continuous, Model, dot, quicksum
from .._base import (
    Solution,
    Template,
    binary_budget_penalty,
    binary_energy,
    budget_exceeded,
    dyadic_penalty,
    finite_real,
    polynomial,
    real_array,
    slack_weights,
    squared_penalty,
    strictly_above,
)

# A HUBO coverage term of an element in f subsets expands into 2**f monomials.
_MAX_HUBO_FREQUENCY = 20


@dataclass(frozen=True)
class SetSelectionSolution(Solution):
    selected: list


@dataclass(frozen=True)
class CoverageSolution(SetSelectionSolution):
    covered: list


class _SetSystem(Template):
    """Subsets given as a mapping from label to elements, or as a sequence of element lists."""

    def __init__(self, subsets, values=None, name="costs"):
        items = list(subsets.items()) if hasattr(subsets, "items") else list(enumerate(subsets))
        self.labels = [label for label, _ in items]
        elements = {}
        self.members = []
        for label, members in items:
            members = list(dict.fromkeys(members))
            self.members.append([elements.setdefault(e, len(elements)) for e in members])
        self.elements = list(elements)
        self.containing = [[] for _ in self.elements]
        for s, members in enumerate(self.members):
            for e in members:
                self.containing[e].append(s)
        if values is None:
            self.values = np.ones(len(self.labels))
        elif hasattr(values, "items"):
            missing = [label for label in self.labels if label not in values]
            if missing:
                raise ValueError(f"{name} has no value for subset {missing[0]!r}")
            self.values = real_array([values[label] for label in self.labels], name)
        else:
            self.values = real_array(values, name, ndim=1)
            if len(self.values) != len(self.labels):
                raise ValueError(f"{name} must have one value per subset")

    def _require_universe(self, universe):
        """Set ``required``: the elements the constraints apply to (all by default)."""

        if universe is None:
            self.required = list(range(len(self.elements)))
            return
        universe = tuple(universe)
        position = {e: i for i, e in enumerate(self.elements)}
        missing = [e for e in universe if e not in position]
        if missing:
            raise ValueError(f"Element {missing[0]!r} belongs to no subset, so it cannot be covered")
        self.required = sorted({position[e] for e in universe})

    def _selected(self, values):
        return [s for s in range(len(self.labels)) if values[f"x[{s}]"] > 0.5]

    def _counts(self, selected):
        counts = np.zeros(len(self.elements), dtype=np.int64)
        for s in selected:
            counts[self.members[s]] += 1
        return counts

    def _variables(self):
        return [Binary(f"x[{s}]") for s in range(len(self.labels))]


class SetCover(_SetSystem):
    """Minimum-cost collection of subsets covering every element.

    ``universe`` optionally lists the elements to cover (each must belong to a subset);
    other elements of the subsets need not be covered.
    """

    formulations = ("MILP", "HUBO", "QUBO")

    def __init__(self, subsets, costs=None, *, universe=None):
        super().__init__(subsets, costs)
        self._require_universe(universe)

    def _build(self, formulation, penalty):
        x = self._variables()
        model = Model("set_cover")
        containing = [self.containing[e] for e in self.required]
        if formulation == "MILP":
            for e, sets in zip(self.required, containing):
                model.add_constraint(quicksum(x[s] for s in sets) >= 1, label=f"cover[{e}]")
            model.minimize(dot(self.values.tolist(), x))
            return model
        if formulation == "QUBO":
            if penalty is None:
                # Selecting every subset is a cover, so costs of a cover and of any selection
                # differ by at most the sum of absolute costs.
                penalty = strictly_above(math.fsum(np.abs(self.values)))
            # Element e is covered when sum_s x_s - 1 equals a slack in [0, f_e - 1].
            variables, groups, coefficients = _count_slacks(x, containing, [len(sets) - 1 for sets in containing])
            model.minimize(
                binary_energy(variables, (np.arange(len(x)), self.values))
                + squared_penalty(variables, groups, coefficients, [1.0] * len(groups), penalty)
            )
            return model
        if penalty is None:
            # Adding any subset that holds an uncovered element costs at most the largest cost.
            penalty = strictly_above(max(float(self.values.max(initial=0.0)), 0.0))
        terms = [(cost, (x[s],)) for s, cost in enumerate(self.values.tolist())]
        for e, sets in zip(self.required, containing):
            # prod_s (1 - x_s) is one exactly when element e is uncovered.
            terms += _expanded_product(penalty, [x[s] for s in sets], self.elements[e])
        model.minimize(polynomial(terms))
        return model

    def _decode(self, values, result):
        selected = self._selected(values)
        counts = self._counts(selected)
        violations = tuple(f"Element {self.elements[e]!r} is not covered" for e in self.required if counts[e] == 0)
        return SetSelectionSolution(
            math.fsum(self.values[selected]), violations, result, [self.labels[s] for s in selected]
        )


class SetPacking(_SetSystem):
    """Maximum-weight collection of pairwise disjoint subsets."""

    formulations = ("MILP", "QUBO")

    def __init__(self, subsets, weights=None):
        super().__init__(subsets, weights, "weights")

    def _overlaps(self):
        pairs = {
            (s, t) for sets in self.containing for s, t in itertools.combinations(sorted(sets), 2)
        }
        return np.array(sorted(pairs), dtype=np.int64).reshape(-1, 2)

    def _build(self, formulation, penalty):
        x = self._variables()
        model = Model("set_packing")
        if formulation == "MILP":
            for e, sets in enumerate(self.containing):
                if len(sets) > 1:
                    model.add_constraint(quicksum(x[s] for s in sets) <= 1, label=f"pack[{e}]")
            model.maximize(dot(self.values.tolist(), x))
            return model
        if penalty is None:
            # Dropping one of two overlapping subsets loses at most the largest weight.
            penalty = strictly_above(max(float(self.values.max(initial=0.0)), 0.0))
        pairs = self._overlaps()
        model.maximize(
            binary_energy(
                x, (np.arange(len(x)), self.values),
                (pairs[:, 0], pairs[:, 1], np.full(len(pairs), -penalty)),
            )
        )
        return model

    def _decode(self, values, result):
        selected = self._selected(values)
        counts = self._counts(selected)
        violations = tuple(
            f"Element {self.elements[e]!r} is in {counts[e]} selected subsets" for e in np.flatnonzero(counts > 1)
        )
        return SetSelectionSolution(
            math.fsum(self.values[selected]), violations, result, [self.labels[s] for s in selected]
        )


class SetPartitioning(_SetSystem):
    """Minimum-cost collection of subsets covering every element exactly once (exact cover).

    ``universe`` optionally lists the elements to cover (each must belong to a subset);
    other elements of the subsets are not constrained.
    """

    formulations = ("MILP", "QUBO")

    def __init__(self, subsets, costs=None, *, universe=None):
        super().__init__(subsets, costs)
        self._require_universe(universe)

    def _build(self, formulation, penalty):
        x = self._variables()
        model = Model("set_partitioning")
        groups = [self.containing[e] for e in self.required]
        if formulation == "MILP":
            for e, sets in zip(self.required, groups):
                model.add_constraint(quicksum(x[s] for s in sets) == 1, label=f"partition[{e}]")
            model.minimize(dot(self.values.tolist(), x))
            return model
        if penalty is None:
            # Costs of any two selections differ by at most the sum of absolute costs.
            penalty = strictly_above(math.fsum(np.abs(self.values)))
        model.minimize(
            dot(self.values.tolist(), x)
            + squared_penalty(x, groups, [np.ones(len(g)) for g in groups], [1.0] * len(groups), penalty)
        )
        return model

    def _decode(self, values, result):
        selected = self._selected(values)
        counts = self._counts(selected)
        violations = tuple(
            f"Element {self.elements[e]!r} is covered {counts[e]} times" for e in self.required if counts[e] != 1
        )
        return SetSelectionSolution(
            math.fsum(self.values[selected]), violations, result, [self.labels[s] for s in selected]
        )


class MaximumCoverage(_SetSystem):
    """Choose subsets within a budget to maximize the weight of covered elements.

    Without ``costs`` the budget is the number of subsets; with ``costs`` it bounds their
    total cost (budgeted maximum coverage). ``element_weights`` maps elements to
    non-negative weights (default 1).
    """

    formulations = ("MILP", "HUBO", "QUBO")

    def __init__(self, subsets, budget, *, costs=None, element_weights=None):
        super().__init__(subsets, costs)
        if costs is not None and (self.values < 0).any():
            raise ValueError("costs must be non-negative")
        self.budget = finite_real(budget, "budget", nonnegative=True)
        weights = element_weights or {}
        self.weights = real_array([weights.get(e, 1.0) for e in self.elements], "element_weights",
                                  nonnegative=True)

    def _greedy_value(self):
        """Return the covered weight of the greedy best-ratio selection within budget."""

        covered = np.zeros(len(self.elements), dtype=bool)
        chosen = set()
        cost = self.values.tolist()
        integral = all(value.is_integer() for value in cost if value <= self.budget)
        if integral:
            cost = [int(value) if value <= self.budget else math.inf for value in cost]
        spent = 0
        while True:
            best, best_ratio = None, 0.0
            for s, members in enumerate(self.members):
                gain = self.weights[members][~covered[members]].sum()
                if s in chosen or gain <= 0 or spent + cost[s] > self.budget:
                    continue
                ratio = gain / self.values[s] if self.values[s] > 0 else math.inf
                if best is None or ratio > best_ratio:
                    best, best_ratio = s, ratio
            if best is None:
                return math.fsum(self.weights[covered])
            chosen.add(best)
            spent += cost[best]
            covered[self.members[best]] = True

    def _build(self, formulation, penalty):
        x = self._variables()
        model = Model("maximum_coverage")
        if formulation == "MILP":
            z = [Continuous(f"z[{e}]", 0.0, 1.0) for e in range(len(self.elements))]
            for e, sets in enumerate(self.containing):
                model.add_constraint(z[e] <= quicksum(x[s] for s in sets), label=f"covered[{e}]")
            for i in np.flatnonzero(self.values > self.budget):
                model.add_constraint(x[i] == 0, label=f"budget_excludes[{i}]")
            model.add_constraint(dot(np.where(self.values <= self.budget, self.values, 0).tolist(), x)
                                 <= self.budget, label="budget")
            model.maximize(dot(self.weights.tolist(), z))
            return model
        if penalty is None:
            # Covered weight lies between the greedy value and the total weight; violations
            # of the budget or coverage equations cost at least the penalty weight.
            penalty = dyadic_penalty(math.fsum(self.weights) - self._greedy_value())
        if formulation == "QUBO":
            # c_e may be one only when sum_s x_s - c_e equals a slack in [0, f_e].
            covered = [Binary(f"c[{e}]") for e in range(len(self.elements))]
            groups = [[*sets, len(x) + e] for e, sets in enumerate(self.containing)]
            variables, groups, coefficients = _count_slacks(x + covered, groups, [len(sets) for sets in self.containing])
            for coefficient, sets in zip(coefficients, self.containing):
                coefficient[len(sets)] = -1.0  # c_e enters the count equation negatively
            coverage = binary_energy(variables, (len(x) + np.arange(len(covered)), self.weights))
            coverage = coverage + squared_penalty(variables, groups, coefficients, [0.0] * len(groups), -penalty)
        else:
            terms = [(w, ()) for w in self.weights.tolist() if w]
            for e, sets in enumerate(self.containing):
                if self.weights[e]:
                    terms += _expanded_product(-self.weights[e], [x[s] for s in sets], self.elements[e])
            coverage = polynomial(terms)
        model.maximize(coverage - binary_budget_penalty(x, self.values, self.budget, penalty))
        return model

    def _decode(self, values, result):
        selected = self._selected(values)
        covered = np.flatnonzero(self._counts(selected) > 0)
        spent = math.fsum(self.values[selected])
        violations = ((f"Selected cost {spent:.17g} exceeds the budget {self.budget:.17g}",)
                      if budget_exceeded(self.values[selected], self.budget, spent) else ())
        return CoverageSolution(
            math.fsum(self.weights[covered]), violations, result,
            [self.labels[s] for s in selected], [self.elements[e] for e in covered],
        )


def _expanded_product(weight, factors, element):
    """Return the monomials of ``weight * prod (1 - x)`` over ``factors``."""

    if len(factors) > _MAX_HUBO_FREQUENCY:
        raise ValueError(
            f"Element {element!r} belongs to {len(factors)} subsets, so its HUBO term would expand "
            f"into 2**{len(factors)} monomials; use formulation='MILP'"
        )
    return [
        ((-1) ** size * weight, subset)
        for size in range(len(factors) + 1)
        for subset in itertools.combinations(factors, size)
    ]


def _count_slacks(variables, groups, upper):
    """Append slack bits so that each group's count minus its slack can hit a target.

    Returns the extended variables, groups and coefficients: group ``g`` gets slack bits
    covering ``0..upper[g]``, entering with negative coefficients.
    """

    variables = list(variables)
    out_groups, coefficients = [], []
    for g, (members, high) in enumerate(zip(groups, upper)):
        bits = slack_weights(int(high))
        start = len(variables)
        variables += [Binary(f"t[{g},{b}]") for b in range(len(bits))]
        out_groups.append(np.concatenate((np.asarray(members, dtype=np.int64), np.arange(start, len(variables)))))
        coefficients.append(np.concatenate((np.ones(len(members)), -np.asarray(bits, dtype=float))))
    return variables, out_groups, coefficients
