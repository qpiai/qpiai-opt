"""Knapsack templates: 0-1, bounded, multidimensional, quadratic and multiple knapsacks."""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from ...opt_modeller import Binary, Integer, Model, dot, quicksum
from .._base import (
    Solution,
    Template,
    anchored_linear_terms,
    binary_budget_penalty,
    binary_energy,
    budget_exceeded,
    dyadic_penalty,
    integer_array,
    real_array,
    slack_weights,
)


def _needs_separate_profit(profits, penalty_scale):
    """Check whether objective and penalty terms fit on one exact binary64 grid."""

    if not penalty_scale:
        return False
    coefficients = [abs(float(value)) for value in profits if value]
    if not coefficients:
        return False
    largest = max(coefficients) + penalty_scale
    if not math.isfinite(largest):
        return True
    denominator_bits = max(value.as_integer_ratio()[1].bit_length() - 1 for value in coefficients)
    return math.frexp(largest)[1] + denominator_bits > 53


def _weighted_loads(weights, quantities, capacities):
    loads, overloaded = [], []
    selected = np.flatnonzero(quantities)
    for d, capacity in enumerate(capacities):
        terms = [int(w) * int(q) if w.is_integer() else w * int(q)
                 for w, q in zip(weights[selected, d].tolist(), quantities[selected])]
        load = math.fsum(terms)
        loads.append(load)
        if budget_exceeded(terms, float(capacity), load):
            overloaded.append(d)
    return loads, overloaded


@dataclass(frozen=True)
class KnapsackSolution(Solution):
    """``quantities[i]`` is the number of copies of item ``i`` packed; ``loads`` the used capacity."""

    quantities: list[int]
    loads: list[float]


@dataclass(frozen=True)
class MultipleKnapsackSolution(Solution):
    """``assignment`` maps packed items to their knapsack; ``loads[k]`` is knapsack ``k``'s load."""

    assignment: dict
    loads: list[list[float]]


def _weights_and_capacity(weights, capacity, items):
    """Return weights as an ``(items, dimensions)`` array and capacity as ``(dimensions,)``."""

    weights = real_array(weights, "weights", nonnegative=True)
    weights = weights[:, None] if weights.ndim == 1 else weights
    capacity = np.atleast_1d(real_array(capacity, "capacity", nonnegative=True))
    if weights.ndim != 2 or weights.shape[0] != items:
        raise ValueError("weights must hold one weight (or weight vector) per item")
    if capacity.ndim != 1:
        raise ValueError("capacity must be a real number or a vector")
    return weights, capacity


class Knapsack(Template):
    """Maximize the value of packed items within capacity.

    ``weights`` holds one weight per item, or one weight vector per item with a matching
    ``capacity`` vector (multidimensional knapsack). ``max_copies`` bounds the copies of
    each item (bounded knapsack; default one). ``pair_values[i][j]`` adds value when items
    ``i`` and ``j`` are both packed (quadratic knapsack, 0-1 items only).
    """

    formulations = ("MILP", "QUBO")

    def __init__(self, values, weights, capacity, *, max_copies=None, pair_values=None):
        self.values = real_array(values, "values", ndim=1)
        n = len(self.values)
        self.weights, self.capacity = _weights_and_capacity(weights, capacity, n)
        if len(self.capacity) != self.weights.shape[1]:
            raise ValueError("capacity must have one entry per weight dimension")
        self.copies = np.ones(n, dtype=np.int64) if max_copies is None else integer_array(
            max_copies, "max_copies", ndim=1, minimum=0
        )
        if len(self.copies) != n:
            raise ValueError("max_copies must have one entry per item")
        self.pair_values = None
        if pair_values is not None:
            if max_copies is not None and (self.copies > 1).any():
                raise ValueError("pair_values requires 0-1 items (max_copies of at most 1)")
            pairs = real_array(pair_values, "pair_values", ndim=2)
            if pairs.shape != (n, n):
                raise ValueError("pair_values must be an items-by-items matrix")
            # Value of packing i and j together, counted once per unordered pair.
            self.pair_values = np.triu(pairs, 1) + np.tril(pairs, -1).T

    def _value(self, quantities):
        selected = [(i, int(q)) for i, q in enumerate(quantities) if q]
        value = sum((Fraction(float(self.values[i])) * q for i, q in selected), Fraction())
        if self.pair_values is not None:
            value += sum(
                Fraction(float(self.pair_values[i, j])) * q * r
                for k, (i, q) in enumerate(selected) for j, r in selected[k + 1:]
                if self.pair_values[i, j]
            )
        return value

    def _source_objective(self, values):
        return self._value(self._quantities(values))

    def _greedy(self):
        """Return feasible quantities packing items by decreasing value per relative weight."""

        relative = (self.weights / np.where(self.capacity > 0, self.capacity, 1)).sum(axis=1)
        order = np.argsort(-self.values / np.where(relative > 0, relative, 1e-12), kind="stable")
        remaining = [Fraction(value) for value in self.capacity.tolist()]
        quantities = np.zeros(len(self.values), dtype=np.int64)
        for item in order:
            if self.values[item] <= 0:
                continue
            coefficients = [Fraction(value) for value in self.weights[item].tolist()]
            copies = min(int(self.copies[item]), min((capacity // weight for capacity, weight in
                                                      zip(remaining, coefficients) if weight),
                                                     default=int(self.copies[item])))
            remaining = [capacity - copies * weight for capacity, weight in zip(remaining, coefficients)]
            quantities[item] = copies
        return quantities

    def _build(self, formulation, penalty):
        n = len(self.values)
        model = Model("knapsack")
        if formulation == "MILP":
            x = [Binary(f"x[{i}]") if self.copies[i] == 1 else Integer(f"x[{i}]", 0, int(self.copies[i]))
                 for i in range(n)]
            for d, capacity in enumerate(self.capacity):
                model.add_constraint(dot(self.weights[:, d].tolist(), x) <= float(capacity), label=f"capacity[{d}]")
            objective = [dot(self.values.tolist(), x)]
            if self.pair_values is not None:
                for i, j in zip(*np.nonzero(self.pair_values)):
                    # y equals x_i x_j where the objective pushes against it.
                    y = Binary(f"y[{i},{j}]")
                    p = float(self.pair_values[i, j])
                    if p > 0:
                        model.add_constraint(y <= x[i])
                        model.add_constraint(y <= x[j])
                    else:
                        model.add_constraint(y >= x[i] + x[j] - 1)
                    objective.append(p * y)
            model.maximize(quicksum(objective))
            return model

        # Each item's quantity is a sum of bits whose subset sums are exactly 0..max_copies.
        weights = integer_array(self.weights, "weights (integers for the QUBO formulation)")
        bits = [
            (i, k, bit)
            for i, copies in enumerate(self.copies)
            for k, bit in enumerate(slack_weights(int(copies)))
            if penalty is not None or all(
                int(weight) * bit <= capacity for weight, capacity in zip(weights[i], self.capacity.tolist())
            )
        ]
        names = [f"x[{i}]" if self.copies[i] == 1 else f"x[{i},{k}]" for i, k, _ in bits]
        variables = [Binary(name) for name in names]
        item_of = np.asarray([i for i, _, _ in bits], dtype=np.intp)
        multiplier = [bit for _, _, bit in bits]
        ceilings = [0] * n
        for i, _, bit in bits:
            ceilings[i] += bit
        pair_idx = None
        if self.pair_values is not None:
            active = np.asarray(ceilings) > 0
            pair_idx = np.nonzero(self.pair_values * active[:, None] * active[None, :])
        default_penalty = penalty is None
        if default_penalty:
            # Bound the gain over a feasible packing without counting impossible bits or
            # subtracting two separately rounded totals.
            greedy = self._greedy().tolist()
            gap = [value * (max_q - q if value > 0 else -q)
                   for value, max_q, q in zip(self.values.tolist(), ceilings, greedy)]
            if pair_idx is not None:
                for i, j in zip(*pair_idx):
                    value = float(self.pair_values[i, j])
                    gap.append(value * ((value > 0) - greedy[i] * greedy[j]))
            penalty = dyadic_penalty(math.fsum(gap))
        linear = self.values[item_of] * multiplier
        pairs = None
        if pair_idx is not None:
            # Pair values only involve 0-1 items, whose single bit is the item variable.
            slot = np.searchsorted(item_of, np.arange(n))
            i, j = pair_idx
            pairs = (slot[i], slot[j], self.pair_values[i, j])
        loads = [[int(weights[i, d]) * bit for i, bit in zip(item_of, multiplier)]
                 for d in range(len(self.capacity))]
        scale = penalty * sum(2 * min(max(1, math.floor(capacity)), 4096) ** 2
                              for row, capacity in zip(loads, self.capacity) if sum(row) > capacity)
        profits = linear if pairs is None else np.concatenate((linear, pairs[2]))
        product_penalties = []
        if _needs_separate_profit(profits, scale):
            terms = [(variable, value) for variable, value in zip(variables, linear.tolist()) if value]
            if pairs is not None and len(pairs[2]):
                product_weight = dyadic_penalty(max(map(abs, pairs[2])))
                if default_penalty:
                    penalty = product_weight = max(penalty, product_weight)
                for a, b, value in zip(*pairs):
                    pair = Binary(f"profit[{a},{b}]")
                    left, right = variables[a], variables[b]
                    product_penalties.append(product_weight * (left * right - 2 * (left + right) * pair + 3 * pair))
                    terms.append((pair, float(value)))
            objective = anchored_linear_terms(terms, name="value", maximize=True)
        else:
            objective = binary_energy(variables, (np.arange(len(names)), linear), pairs)
        load_penalties = [binary_budget_penalty(
            variables, row, capacity, penalty, name=f"capacity,{d}",
        ) for d, (row, capacity) in enumerate(zip(loads, self.capacity))]
        model.maximize(objective - quicksum(load_penalties) - quicksum(product_penalties))
        return model

    def _quantities(self, values):
        quantities = np.zeros(len(self.values), dtype=np.int64)
        for i, copies in enumerate(self.copies):
            if f"x[{i}]" in values:
                quantities[i] = round(values[f"x[{i}]"])
            else:
                quantities[i] = sum(w * round(values[f"x[{i},{k}]"]) for k, w in enumerate(slack_weights(int(copies))))
        return quantities

    def _decode(self, values, result):
        quantities = self._quantities(values)
        loads, overloaded = _weighted_loads(self.weights, quantities, self.capacity)
        violations = tuple(
            f"Load {loads[d]:.17g} exceeds capacity {self.capacity[d]:.17g} (dimension {d})"
            for d in overloaded
        )
        return KnapsackSolution(float(self._value(quantities)), violations, result, quantities.tolist(), loads)


class MultipleKnapsack(Template):
    """Pack each item into at most one of several knapsacks to maximize the packed value.

    ``capacities`` holds one capacity per knapsack, or one capacity vector per knapsack when
    items have weight vectors.
    """

    formulations = ("MILP", "QUBO")

    def __init__(self, values, weights, capacities):
        self.values = real_array(values, "values", ndim=1)
        n = len(self.values)
        weights = real_array(weights, "weights", nonnegative=True)
        self.weights = weights[:, None] if weights.ndim == 1 else weights
        capacities = real_array(capacities, "capacities", nonnegative=True)
        self.capacities = capacities[:, None] if capacities.ndim == 1 else capacities
        if (self.weights.ndim != 2 or self.capacities.ndim != 2 or self.weights.shape[0] != n
                or self.capacities.shape[1] != self.weights.shape[1]):
            raise ValueError("weights and capacities must have matching dimensions")

    def _greedy_value(self):
        loads = np.zeros_like(self.capacities)
        assigned = [[] for _ in self.capacities]
        value = []
        for item in np.argsort(-self.values, kind="stable"):
            if self.values[item] <= 0:
                break
            fits = np.flatnonzero(np.all(loads + self.weights[item] <= self.capacities, axis=1))
            if len(fits):
                loads[fits[0]] += self.weights[item]
                assigned[fits[0]].append(item)
                value.append(self.values[item])
        for k, items in enumerate(assigned):
            for d, capacity in enumerate(self.capacities[k]):
                terms = self.weights[items, d]
                if budget_exceeded(terms, float(capacity), math.fsum(terms)):
                    return 0.0
        return math.fsum(value)

    def _build(self, formulation, penalty):
        n, m = len(self.values), len(self.capacities)
        x = [Binary(f"x[{i},{k}]") for i in range(n) for k in range(m)]
        model = Model("multiple_knapsack")
        if formulation == "MILP":
            for i in range(n):
                model.add_constraint(quicksum(x[i * m:(i + 1) * m]) <= 1, label=f"item[{i}]")
            for k in range(m):
                for d in range(self.weights.shape[1]):
                    load = dot(self.weights[:, d].tolist(), x[k::m])
                    model.add_constraint(load <= float(self.capacities[k, d]), label=f"capacity[{k},{d}]")
            model.maximize(dot(np.repeat(self.values, m).tolist(), x))
            return model

        weights = integer_array(self.weights, "weights (integers for the QUBO formulation)")
        if penalty is None:
            # An infeasible selection may count an item in every knapsack.
            gap = m * math.fsum(np.maximum(self.values, 0)) - self._greedy_value()
            penalty = dyadic_penalty(max(0, gap))
        load_penalties = [binary_budget_penalty(
            x[k::m], weights[:, d], capacity, penalty, name=f"capacity,{k},{d}",
        ) for k, row in enumerate(self.capacities) for d, capacity in enumerate(row)]
        first, second = np.triu_indices(m, k=1)
        offsets = np.arange(n)[:, None] * m
        once = binary_energy(x, None, ((offsets + first).ravel(), (offsets + second).ravel(),
                                      np.full(n * len(first), -penalty)))
        profits = np.repeat(self.values, m)
        totals = [sum(map(int, weights[:, d])) for d in range(self.weights.shape[1])]
        scale = penalty * max((sum(2 * min(max(1, math.floor(c)), 4096) ** 2
                                   for total, c in zip(totals, capacity) if total > c)
                               for capacity in self.capacities), default=0)
        objective = (anchored_linear_terms([(v, float(value)) for v, value in zip(x, profits) if value],
                                           name="value", maximize=True)
                     if _needs_separate_profit(profits, scale)
                     else binary_energy(x, (np.arange(n * m), profits)))
        model.maximize(objective + once - quicksum(load_penalties))
        return model

    def _decode(self, values, result):
        n, m = len(self.values), len(self.capacities)
        assignment, violations = {}, []
        assigned = [[] for _ in range(m)]
        packed = []
        for i in range(n):
            chosen = [k for k in range(m) if values[f"x[{i},{k}]"] > 0.5]
            if len(chosen) > 1:
                violations.append(f"Item {i} is packed into {len(chosen)} knapsacks")
            for k in chosen:
                assigned[k].append(i)
                packed.append(self.values[i])
            if chosen:
                assignment[i] = chosen[0]
        loads = []
        for k, capacity in enumerate(self.capacities):
            load, overloaded = _weighted_loads(self.weights[assigned[k]], np.ones(len(assigned[k]), dtype=np.int64), capacity)
            loads.append(load)
            for d in overloaded:
                violations.append(f"Knapsack {k} load {load[d]:.17g} exceeds capacity {capacity[d]:.17g}")
        return MultipleKnapsackSolution(math.fsum(packed), tuple(violations), result, assignment, loads)
