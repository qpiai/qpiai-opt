"""Cut and partitioning templates: Max-Cut, graph partitioning and number partitioning."""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from ..._numeric import finite_fsum
from ...opt_modeller import Binary, Continuous, Model, quicksum
from .._base import (
    Solution,
    Template,
    anchored_linear_terms,
    binary_budget_penalty,
    binary_energy,
    binary_sum_rows,
    budget_exceeded,
    count_penalty,
    dyadic_penalty,
    finite_real,
    flag,
    graph_edges,
    positive_integer,
    real_array,
    slack_weights,
    squared_penalty,
    strictly_above,
)


@dataclass(frozen=True)
class CutSolution(Solution):
    """``partition`` holds the nodes on side 0 and on side 1."""

    partition: tuple[list, list]
    cut_edges: list


class MaxCut(Template):
    """Maximum cut of a weighted graph.

    Edge weights may be negative (signed Max-Cut). ``fixed`` maps nodes to a required
    side (0 or 1) and ``size`` requires exactly that many nodes on side 1, for example
    ``size=len(nodes) // 2`` for maximum bisection.
    """

    formulations = ("QUBO", "ISING", "MILP")

    def __init__(self, graph, *, fixed=None, size=None):
        self.nodes, edges = graph_edges(graph, parallel=True)
        position = {node: index for index, node in enumerate(self.nodes)}
        self.fixed = {}
        for node, side in (fixed or {}).items():
            if node not in position:
                raise ValueError(f"Fixed node {node!r} is not in the graph")
            if side not in (0, 1):
                raise ValueError(f"Side of fixed node {node!r} must be 0 or 1")
            self.fixed[position[node]] = int(side)
        self.free = [index for index in range(len(self.nodes)) if index not in self.fixed]
        self.size = None
        if size is not None:
            size = positive_integer(size, "size", minimum=0)
            fixed_ones = sum(self.fixed.values())
            if not fixed_ones <= size <= fixed_ones + len(self.free):
                raise ValueError(
                    f"size={size} cannot be met: {fixed_ones} fixed nodes are on side 1 and "
                    f"{len(self.free)} nodes are free"
                )
            self.size = size
        self.edges = edges

    def _cut_terms(self, target):
        """Split the cut weight into a constant, linear terms of edges with one fixed end and
        the edges ``(slot_u, slot_v, w)`` between free nodes."""

        slot = {node: index for index, node in enumerate(self.free)}
        constant = Fraction()
        linear = [Fraction() for _ in self.free]
        edges = {}
        for u, v, w in self.edges:
            weight = Fraction(w)
            if u in slot and v in slot:
                pair = tuple(sorted((slot[u], slot[v])))
                edges[pair] = edges.get(pair, 0) + weight
            elif u in slot or v in slot:
                free, side = (u, self.fixed[v]) if u in slot else (v, self.fixed[u])
                if side:
                    constant += weight
                linear[slot[free]] += weight if not side else -weight
            elif self.fixed[u] != self.fixed[v]:
                constant += weight
        if target is not None and linear:
            # A fixed-cardinality cut has sum(x) == target. Remove the common linear
            # baseline while it is still exact so small differences survive export.
            baseline = sorted(linear)[len(linear) // 2]
            constant += target * baseline
            linear = [coefficient - baseline for coefficient in linear]
        free_edges = [(u, v, w) for (u, v), w in edges.items() if w]
        return constant, linear, free_edges

    def _build(self, formulation, penalty):
        x = [Binary(f"x[{node}]") for node in self.free]
        model = Model("max_cut")
        target = None if self.size is None else self.size - sum(self.fixed.values())
        constant, linear, free_edges = self._cut_terms(target)
        if formulation == "QUBO":
            # w (x_u + x_v - 2 x_u x_v) is the cut weight of an edge between free nodes.
            incident = [abs(value) for value in linear]
            for u, v, w in free_edges:
                linear[u] += w
                linear[v] += w
                incident[u] += abs(w)
                incident[v] += abs(w)
            left = np.array([u for u, _, _ in free_edges], dtype=np.intp)
            right = np.array([v for _, v, _ in free_edges], dtype=np.intp)
            coupling = [-2 * w for _, _, w in free_edges]
            rounded = list(map(float, linear))
            cut = binary_energy(x, (np.arange(len(x)), rounded),
                                (left, right, list(map(float, coupling))), float(constant))
            residual = [(variable, float(exact - Fraction(value)))
                        for variable, exact, value in zip(x, linear, rounded) if exact != value]
            if residual:
                cut += anchored_linear_terms(residual, name="cut_precision", maximize=True)
            if target is not None:
                if penalty is None:
                    # Moving one node toward the size target lowers the penalty by at least
                    # the weight and changes the cut by at most the node's weighted degree.
                    penalty = strictly_above(float(max(incident, default=0)))
                cut = cut + squared_penalty(x, [range(len(x))], [np.ones(len(x))], [target], -penalty)
            model.maximize(cut)
            return model

        objective = [float(constant), *(float(w) * variable for variable, w in zip(x, linear) if w)]
        for u, v, weight in free_edges:
            w = float(weight)
            if w != 0.0:
                # y equals x_u XOR x_v; only the side bounded by the objective is needed.
                y = Binary(f"y[{self.free[u]},{self.free[v]}]")
                a, b = x[u], x[v]
                if w > 0:
                    model.add_constraint(y <= a + b)
                    model.add_constraint(y <= 2 - a - b)
                else:
                    model.add_constraint(y >= a - b)
                    model.add_constraint(y >= b - a)
                objective.append(w * y)
        if target is not None:
            model.add_constraint(quicksum(x) == target, label="size")
        model.maximize(quicksum(objective))
        return model

    def _sides(self, values):
        side = [self.fixed.get(index) for index in range(len(self.nodes))]
        for node in self.free:
            side[node] = int(values[f"x[{node}]"] > 0.5)
        return side

    def _source_objective(self, values):
        side = self._sides(values)
        return sum((Fraction(w) for u, v, w in self.edges if side[u] != side[v]), Fraction())

    def _decode(self, values, result):
        side = self._sides(values)
        cut_edges = list(dict.fromkeys((self.nodes[min(u, v)], self.nodes[max(u, v)])
                                       for u, v, _ in self.edges if side[u] != side[v]))
        cut = finite_fsum([w for u, v, w in self.edges if side[u] != side[v]])
        violations = []
        if self.size is not None and sum(side) != self.size:
            violations.append(f"Side 1 has {sum(side)} nodes instead of {self.size}")
        partition = (
            [node for node, s in zip(self.nodes, side) if s == 0],
            [node for node, s in zip(self.nodes, side) if s == 1],
        )
        return CutSolution(cut, tuple(violations), result, partition, cut_edges)


@dataclass(frozen=True)
class PartitionSolution(Solution):
    """``parts[p]`` lists the members of part ``p``; ``assignment`` maps members to parts."""

    parts: list[list]
    assignment: dict


class GraphPartitioning(Template):
    """Minimum edge-cut partitioning of a graph into ``parts`` balanced parts.

    ``node_weights`` maps nodes to a weight or to a vector of weights (multi-constraint
    balance). Every part may hold at most ``(1 + imbalance) * ceil(W / parts)`` of each
    weight dimension with total ``W`` when that dimension is integral, and
    ``(1 + imbalance) * W / parts`` otherwise. Edge weights must be non-negative.
    """

    formulations = ("MILP", "QUBO", "ISING")

    def __init__(self, graph, parts=2, *, node_weights=None, imbalance=0.0):
        self.nodes, self.edges = graph_edges(graph)
        if any(w < 0 for _, _, w in self.edges):
            raise ValueError("Edge weights of graph partitioning must be non-negative")
        self.parts = positive_integer(parts, "parts", minimum=2)
        imbalance = finite_real(imbalance, "imbalance", nonnegative=True)
        if node_weights is None:
            weights = np.ones((len(self.nodes), 1))
        else:
            if not hasattr(node_weights, "items"):
                raise ValueError("node_weights must be a mapping from node to weight")
            known = set(self.nodes)
            self.nodes += [node for node in node_weights if node not in known]
            missing = [node for node in self.nodes if node not in node_weights]
            if missing:
                raise ValueError(f"node_weights has no weight for node {missing[0]!r}")
            rows = [node_weights[node] for node in self.nodes]
            weights = real_array([([weight] if np.ndim(weight) == 0 else weight) for weight in rows],
                                 "node_weights", ndim=2, nonnegative=True) if rows else np.empty((0, 1))
        self.weights = weights
        self.integral = np.all(weights == np.round(weights), axis=0)
        self.totals = [sum(map(int, row)) if integral else math.fsum(row)
                       for integral, row in zip(self.integral, weights.T)]
        multiplier = 1 + Fraction(imbalance)
        capacities = [multiplier * ((total + self.parts - 1) // self.parts if integral
                                     else Fraction(total) / self.parts)
                      for total, integral in zip(self.totals, self.integral)]
        self.capacities = np.asarray([float(capacity) for capacity in capacities])
        self.integer_caps = [math.floor(capacity) if integral else None
                             for capacity, integral in zip(capacities, self.integral)]

    def _assignment_terms(self):
        """Return the cut energy of one-hot part variables: sum_e w_e (1 - sum_p x_up x_vp)."""

        k = self.parts
        u = np.array([e[0] for e in self.edges], dtype=np.int64)
        v = np.array([e[1] for e in self.edges], dtype=np.int64)
        w = np.array([e[2] for e in self.edges])
        offsets = np.arange(k)
        first = (u[:, None] * k + offsets).ravel()
        second = (v[:, None] * k + offsets).ravel()
        return float(w.sum()), (first, second, -np.repeat(w, k))

    def _bisection(self, model, capacities, penalty):
        """Two parts need one binary per node, x[v,1] = 1 placing v in part 1, with the cut
        sum_e w_e (x_u + x_v - 2 x_u x_v) and, per weight dimension, part 1 holding between
        W - capacity and capacity (so part 0 also fits), met with a slack of that width."""

        n = len(self.nodes)
        u = np.array([e[0] for e in self.edges], dtype=np.int64)
        v = np.array([e[1] for e in self.edges], dtype=np.int64)
        w = np.array([e[2] for e in self.edges], dtype=np.float64)
        variables = [Binary(f"x[{node},1]") for node in range(n)]
        groups, coefficients, targets = [], [], []
        for dimension, capacity in enumerate(capacities):
            total = self.totals[dimension]
            if capacity >= total:
                continue
            rows = self._balance_rows(variables, list(range(n)), dimension, capacity, 2 * capacity - total,
                                      name=f"balance,1,{dimension}")
            for combined, new in zip((groups, coefficients, targets), rows):
                combined.extend(new)
        if penalty is None:
            # Every cut lies between 0 and the total edge weight; violations cost the weight.
            penalty = dyadic_penalty(math.fsum(w))
        cut = binary_energy(variables, (np.concatenate((u, v)), np.concatenate((w, w))), (u, v, -2.0 * w))
        model.minimize(cut + squared_penalty(variables, groups, coefficients, targets, penalty))
        return model

    def _balance_rows(self, variables, members, dimension, capacity, slack, *, name):
        terms = [(index, int(weight)) for index, weight in zip(members, self.weights[:, dimension]) if weight]
        for bit, weight in enumerate(slack_weights(slack)):
            terms.append((len(variables), weight))
            variables.append(Binary(f"s[{name},{bit}]"))
        if capacity < (1 << 12) and self.totals[dimension] < (1 << 12):
            return [[index for index, _ in terms]], [[weight for _, weight in terms]], [capacity]
        return binary_sum_rows(variables, terms, capacity, name=name)

    def _build(self, formulation, penalty):
        n, k = len(self.nodes), self.parts
        x = [Binary(f"x[{node},{part}]") for node in range(n) for part in range(k)]
        model = Model("graph_partitioning")
        if formulation == "QUBO":
            if not np.all(self.weights == np.round(self.weights)):
                raise ValueError(
                    "The QUBO formulation needs integer node weights; use formulation='MILP'"
                )
            if k == 2:
                return self._bisection(model, self.integer_caps, penalty)
            total, pairs = self._assignment_terms()
            if penalty is None:
                # Any partition cuts at most the total edge weight, while the cut energy of any
                # assignment is at least -(parts - 1) times it; violations cost the weight.
                penalty = dyadic_penalty(k * total)
            one_hot = squared_penalty(
                x, [range(node * k, node * k + k) for node in range(n)],
                [np.ones(k)] * n, [1.0] * n, penalty,
            )
            balance = quicksum(binary_budget_penalty(
                x[part::k], self.weights[:, d], capacity, penalty, name=f"balance,{part},{d}",
            ) for part in range(k) for d, capacity in enumerate(self.integer_caps))
            model.minimize(binary_energy(x, None, pairs, total) + one_hot + balance)
            return model

        for node in range(n):
            model.add_constraint(quicksum(x[node * k:(node + 1) * k]) == 1, label=f"assign[{node}]")
        for part in range(k):
            for dimension, capacity in enumerate(self.capacities):
                integer_cap = self.integer_caps[dimension]
                if integer_cap is not None and self.totals[dimension] >= (1 << 20):
                    if integer_cap >= self.totals[dimension] or (k == 2 and part == 0):
                        continue
                    variables = list(x[part::k])
                    slack = integer_cap if k > 2 else 2 * integer_cap - self.totals[dimension]
                    groups, coefficients, targets = self._balance_rows(
                        variables, list(range(n)), dimension, integer_cap, slack, name=f"balance,{part},{dimension}",
                    )
                    for row, (indices, weights, target) in enumerate(zip(groups, coefficients, targets)):
                        model.add_constraint(quicksum(w * variables[i] for i, w in zip(indices, weights)) == target,
                                             label=f"balance[{part},{dimension},{row}]")
                    continue
                load = quicksum(
                    float(self.weights[node, dimension]) * x[node * k + part] for node in range(n)
                    if self.weights[node, dimension]
                )
                model.add_constraint(load <= (float(capacity) if integer_cap is None else integer_cap),
                                     label=f"balance[{part},{dimension}]")
        if n:
            # Parts are interchangeable, so the first node can be placed in part 0.
            model.add_constraint(x[0] == 1, label="symmetry")
        cut = []
        for index, (u, v, w) in enumerate(self.edges):
            if w > 0:
                y = Continuous(f"y[{index}]", 0.0, 1.0)
                for part in range(k):
                    model.add_constraint(y >= x[u * k + part] - x[v * k + part])
                cut.append(w * y)
        model.minimize(quicksum(cut))
        return model

    def _decode(self, values, result):
        n, k = len(self.nodes), self.parts
        part_of, violations = [], []
        for node in range(n):
            # The two-part penalty forms store only x[v,1].
            if k == 2 and f"x[{node},0]" not in values:
                chosen = [int(values[f"x[{node},1]"] > 0.5)]
            else:
                chosen = [p for p in range(k) if values[f"x[{node},{p}]"] > 0.5]
            if len(chosen) != 1:
                violations.append(f"Node {self.nodes[node]!r} is in {len(chosen)} parts")
            part_of.append(chosen[0] if chosen else None)
        for part in range(k):
            members = [node for node, chosen in enumerate(part_of) if chosen == part]
            for d, capacity in enumerate(self.capacities):
                weights = self.weights[members, d]
                load = math.fsum(weights)
                integer_cap = self.integer_caps[d]
                if integer_cap is not None:
                    load, capacity = sum(map(int, weights)), integer_cap
                    exceeds = load > capacity
                else:
                    exceeds = budget_exceeded(weights, float(capacity), load)
                if exceeds:
                    violations.append(f"Part {part} weight {load} exceeds the limit {capacity} (dimension {d})")
        cut = math.fsum(w for u, v, w in self.edges if part_of[u] != part_of[v])
        parts = [[self.nodes[node] for node in range(n) if part_of[node] == p] for p in range(k)]
        assignment = {self.nodes[node]: part for node, part in enumerate(part_of) if part is not None}
        return PartitionSolution(cut, tuple(violations), result, parts, assignment)


@dataclass(frozen=True)
class NumberPartitionSolution(PartitionSolution):
    """``parts`` and ``assignment`` refer to positions in the number list."""

    part_sums: list[float]
    difference: float


class NumberPartitioning(Template):
    """Partition numbers into ``parts`` subsets with sums as equal as possible.

    The objective is the sum of squared deviations of the part sums from their mean; for two
    parts it is half the squared difference of the sums. ``balanced=True`` additionally
    requires part sizes to differ by at most one.
    """

    formulations = ("QUBO", "ISING")
    _default = "MILP"  # its exact linearization solves best; the penalty form is kept for annealers

    def __init__(self, numbers, parts=2, *, balanced=False):
        self.numbers = real_array(numbers, "numbers", ndim=1)
        self.parts = positive_integer(parts, "parts", minimum=2)
        self.balanced = flag(balanced, "balanced")
        n, k = len(self.numbers), self.parts
        self.sizes = (n // k, -(-n // k))

    def _objective(self, part_of):
        sums = [Fraction()] * self.parts
        for value, part in zip(self.numbers, part_of):
            sums[part] += Fraction(float(value))
        mean = sum(sums) / self.parts
        objective = sum((value - mean) ** 2 for value in sums)
        return objective, sums

    def _greedy(self, *, balanced):
        """Return a feasible partition: largest numbers first, each into the lightest open part."""

        sums, counts = np.zeros(self.parts), np.zeros(self.parts, dtype=np.int64)
        part_of = np.zeros(len(self.numbers), dtype=np.int64)
        low, high = self.sizes
        larger = len(self.numbers) - self.parts * low  # how many parts hold high > low numbers
        for item in np.argsort(-self.numbers, kind="stable"):
            if balanced:
                # A part grows past low only while fewer than `larger` parts have, so every
                # part still reaches its size.
                limit = high if np.count_nonzero(counts > low) < larger else low
                open_parts = np.flatnonzero(counts < limit)
            else:
                open_parts = np.arange(self.parts)
            part = open_parts[np.argmin(sums[open_parts])]
            part_of[item] = part
            sums[part] += self.numbers[item]
            counts[part] += 1
        return part_of

    def _build(self, formulation, penalty):
        n, k, a = len(self.numbers), self.parts, self.numbers
        equal_sizes = self.balanced and n % k == 0
        certified_equal_sizes = False
        if n and n % k == 0:
            center = float(np.partition(a, n // 2)[n // 2])
            # When the data are nearly equal, uncentred products can round away the
            # differences. Prove equal cardinalities before using the centred objective.
            if not self.balanced and center and np.all(np.sign(a) == math.copysign(1, center)):
                spread = float(np.max(np.abs(a - center)))
                if spread <= math.ldexp(abs(center), -24):
                    radius = sum(abs(Fraction(float(value)) - Fraction(center)) for value in a)
                    lower = abs(Fraction(center)) - radius
                    if lower > 0 and lower * lower > k * radius * radius:
                        # Every equal-size partition has objective <= k * radius**2.
                        # Any other partition has a single deviation of at least lower.
                        equal_sizes = certified_equal_sizes = True
            if equal_sizes:
                a = a - center
                if not np.isfinite(a).all():
                    raise ValueError("Centred numbers exceed the float range")
        mean = float(sum((Fraction(float(value)) for value in a), start=Fraction()) / k)
        sizes = (n // k, n // k) if equal_sizes else self.sizes
        witness = None
        if penalty is None or certified_equal_sizes:
            witness = float(self._objective(self._greedy(balanced=self.balanced or certified_equal_sizes))[0])
        if penalty is None:
            # The squared-deviation energy is non-negative, so any penalty above the energy of
            # a feasible partition keeps every optimum feasible.
            penalty = dyadic_penalty(witness)
        size_penalty = max(penalty, dyadic_penalty(witness)) if certified_equal_sizes else penalty
        model = Model("number_partitioning")
        if k == 2:
            x = [Binary(f"x[{i}]") for i in range(n)]
            energy = squared_penalty(x, [range(n)], [a], [mean], 2.0)
            if self.balanced or equal_sizes:
                energy = energy + count_penalty(x, [range(n)], *sizes, size_penalty)
        else:
            x = [Binary(f"x[{i},{p}]") for i in range(n) for p in range(k)]
            columns = [range(p, n * k, k) for p in range(k)]
            energy = squared_penalty(x, columns, [a] * k, [mean] * k) + squared_penalty(
                x, [range(i * k, i * k + k) for i in range(n)], [np.ones(k)] * n, [1.0] * n, penalty
            )
            if self.balanced or equal_sizes:
                energy = energy + count_penalty(x, columns, *sizes, size_penalty)
        model.minimize(energy)
        return model

    def _partition(self, values):
        n, k = len(self.numbers), self.parts
        violations = []
        if k == 2:
            part_of = np.array([int(values[f"x[{i}]"] > 0.5) for i in range(n)], dtype=np.int64)
        else:
            part_of = np.zeros(n, dtype=np.int64)
            for i in range(n):
                chosen = [p for p in range(k) if values[f"x[{i},{p}]"] > 0.5]
                if len(chosen) != 1:
                    violations.append(f"Number {i} is in {len(chosen)} parts")
                part_of[i] = chosen[0] if chosen else 0
        counts = np.bincount(part_of, minlength=k)
        if self.balanced and (counts.min() < self.sizes[0] or counts.max() > self.sizes[1]):
            violations.append(f"Part sizes {counts.tolist()} are not balanced")
        return part_of, violations

    def _source_objective(self, values):
        part_of, _ = self._partition(values)
        return self._objective(part_of)[0]

    def _decode(self, values, result):
        part_of, violations = self._partition(values)
        objective, sums = self._objective(part_of)
        parts = [np.flatnonzero(part_of == p).tolist() for p in range(self.parts)]
        return NumberPartitionSolution(
            float(objective), tuple(violations), result, parts, dict(enumerate(part_of.tolist())),
            [float(value) for value in sums], float(max(sums) - min(sums)),
        )
