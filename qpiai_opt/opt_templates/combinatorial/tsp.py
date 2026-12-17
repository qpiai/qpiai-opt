"""Travelling salesman: symmetric, asymmetric, open, generalized and precedence-constrained."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ...opt_modeller import Binary, Continuous, Model, dot, quicksum
from .._base import (
    Solution,
    Template,
    binary_energy,
    flag,
    float_array,
    positive_integer,
    squared_penalty,
    strictly_above,
)


@dataclass(frozen=True)
class TourSolution(Solution):
    """``tour`` lists the visited nodes in order; a closed tour returns to its first node."""

    tour: list


class TravelingSalesman(Template):
    """Shortest tour (or path) visiting every node, or one node of every cluster.

    ``distances[i][j]`` is the cost of travelling from ``i`` to ``j``; it may be asymmetric
    and ``inf`` forbids the move. ``cycle=False`` asks for an open path, optionally from
    ``start`` and to ``end``. ``clusters`` lists disjoint node groups of which exactly one
    node each is visited (generalized TSP). ``precedence`` lists ``(a, b)`` pairs: ``a`` is
    visited before ``b`` counting from ``start`` (node 0 for a tour without ``start``).
    """

    formulations = ("MILP", "QUBO")

    def __init__(self, distances, *, cycle=True, start=None, end=None, clusters=None, precedence=None):
        try:
            matrix = float_array(distances, "distances")
        except (TypeError, ValueError) as exc:
            raise ValueError("distances must be a square matrix of real numbers") from exc
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or np.isnan(matrix).any() or np.isneginf(matrix).any():
            raise ValueError("distances must be a square matrix of real numbers or inf")
        n = matrix.shape[0]
        cycle = flag(cycle, "cycle")
        self.allowed = np.isfinite(matrix) & ~np.eye(n, dtype=bool)
        self.distances = np.where(self.allowed, matrix, 0.0)
        self.cycle = cycle
        for name, node in (("start", start), ("end", end)):
            if node is not None and (isinstance(node, bool) or not isinstance(node, (int, np.integer)) or not 0 <= node < n):
                raise ValueError(f"{name} must be a node index in 0..{n - 1}")
        if cycle and end is not None:
            raise ValueError("end applies only to open paths (cycle=False)")
        self.start, self.end = start, end
        if clusters is None:
            self.clusters = [[v] for v in range(n)]
        else:
            self.clusters = [sorted({positive_integer(v, "Each cluster node", minimum=0) for v in c}) for c in clusters]
            members = [v for c in self.clusters for v in c]
            if sorted(members) != list(range(n)) or any(not c for c in self.clusters):
                raise ValueError("clusters must partition the nodes into non-empty groups")
        self.cluster_of = np.empty(n, dtype=np.int64)
        for index, cluster in enumerate(self.clusters):
            self.cluster_of[cluster] = index
        node = lambda v: positive_integer(v, "Each precedence node", minimum=0)  # noqa: E731
        # A repeated pair restates the same requirement.
        self.precedence = list(dict.fromkeys((node(a), node(b)) for a, b in (precedence or [])))
        if self.precedence and clusters is not None:
            raise ValueError("precedence is defined between nodes and cannot be combined with clusters")
        if any(not (0 <= a < n and 0 <= b < n) or a == b for a, b in self.precedence):
            raise ValueError("precedence pairs must name two different nodes")
        if self.cycle and self.precedence and self.start is None:
            self.start = 0
        self.positions = len(self.clusters)

    # Shared domain logic ------------------------------------------------------------------

    def _length(self, order):
        legs = list(zip(order, order[1:] + order[:1] if self.cycle and len(order) > 1 else order[1:]))
        return math.fsum(self.distances[a, b] for a, b in legs), legs

    def _violations(self, order):
        violations = []
        clusters = [int(self.cluster_of[v]) for v in order]
        single = len(self.clusters) == len(self.cluster_of)
        name = (lambda c: f"Node {self.clusters[c][0]}") if single else (lambda c: f"Cluster {c}")
        violations += [f"{name(c)} is not visited" for c in sorted(set(range(self.positions)) - set(clusters))]
        violations += [f"{name(c)} is visited more than once" for c in sorted({c for c in clusters if clusters.count(c) > 1})]
        violations += [f"Move {a} -> {b} is not allowed" for a, b in self._length(order)[1] if not self.allowed[a, b]]
        if order and self.start is not None and order[0] != self.start:
            violations.append(f"The {'tour' if self.cycle else 'path'} does not start at node {self.start}")
        if order and self.end is not None and order[-1] != self.end:
            violations.append(f"The path does not end at node {self.end}")
        rank = {v: i for i, v in enumerate(order)}
        violations += [f"Node {a} is not visited before node {b}" for a, b in self.precedence
                       if a in rank and b in rank and rank[a] > rank[b]]
        return violations

    def _greedy_length(self):
        """Return the length of a feasible nearest-neighbour tour, or ``None`` if it gets stuck."""

        first = [self.start] if self.start is not None else self.clusters[0] if self.cycle else range(len(self.cluster_of))
        for origin in first:
            order, visited = [origin], {self.cluster_of[origin]}
            while len(order) < self.positions:
                done = set(order)
                candidates = [
                    v for v in range(len(self.cluster_of))
                    if self.cluster_of[v] not in visited and self.allowed[order[-1], v]
                    and all(a in done for a, b in self.precedence if b == v)
                    and (v != self.end or len(order) == self.positions - 1)
                ]
                if not candidates:
                    break
                order.append(min(candidates, key=lambda v: self.distances[order[-1], v]))
                visited.add(self.cluster_of[order[-1]])
            if len(order) == self.positions and not self._violations(order):
                return self._length(order)[0]
        return None

    # Formulations -------------------------------------------------------------------------

    def _build(self, formulation, penalty):
        if self.positions == 0:
            model = Model("traveling_salesman")
            model.minimize(quicksum([]))
            return model
        return self._qubo(penalty) if formulation == "QUBO" else self._milp()

    def _qubo(self, penalty):
        n, positions = len(self.cluster_of), self.positions
        # The start (or, for a tour, the first cluster, which fixes the rotation) occupies
        # exactly position 0, and a required end exactly the last position.
        anchored = {self.start} if self.start is not None else set(self.clusters[0]) if self.cycle else set()
        keys = [(v, p) for p in range(positions) for v in range(n)
                if (not anchored or (p == 0) == (v in anchored))
                and (self.end is None or (p == positions - 1) == (v == self.end))]
        slot = {key: index for index, key in enumerate(keys)}
        x = [Binary(f"x[{v},{p}]") for v, p in keys]
        by_position = [[slot[v, p] for v in range(n) if (v, p) in slot] for p in range(positions)]
        by_cluster = [[slot[v, p] for v in cluster for p in range(positions) if (v, p) in slot] for cluster in self.clusters]

        steps = list(range(positions - 1)) + ([positions - 1] if self.cycle and positions > 1 else [])
        first_index, second_index, cost, forbidden = [], [], [], []
        for p in steps:
            q = (p + 1) % positions
            for u in range(n):
                if (u, p) not in slot:
                    continue
                for v in range(n):
                    if (v, q) in slot and u != v:
                        pair = (slot[u, p], slot[v, q])
                        if self.allowed[u, v]:
                            if self.distances[u, v]:
                                first_index.append(pair[0]), second_index.append(pair[1])
                                cost.append(self.distances[u, v])
                        else:
                            forbidden.append(pair)
        cost = np.asarray(cost)
        if penalty is None:
            # A feasible greedy tour (or every leg at its longest) bounds the optimum; legs
            # cannot cost less than the sum of negative distances; violations cost the weight.
            legs = len(steps)
            upper = self._greedy_length()
            if upper is None:
                upper = legs * float(self.distances[self.allowed].max(initial=0.0))
            penalty = strictly_above(upper, math.fsum(np.minimum(cost, 0)))
        order_pairs = []
        for a, b in self.precedence:
            # b at position p and a at a later position q violates the precedence.
            order_pairs += [(slot[b, p], slot[a, q]) for p in range(positions) for q in range(p + 1, positions)
                            if (b, p) in slot and (a, q) in slot]
        bad = np.array(forbidden + order_pairs, dtype=np.int64).reshape(-1, 2)
        energy = binary_energy(x, None, (np.array(first_index, dtype=np.int64), np.array(second_index, dtype=np.int64), cost))
        energy = energy + binary_energy(x, None, (bad[:, 0], bad[:, 1], np.full(len(bad), penalty)))
        energy = energy + squared_penalty(x, by_position, [np.ones(len(g)) for g in by_position], [1.0] * positions, penalty)
        energy = energy + squared_penalty(x, by_cluster, [np.ones(len(g)) for g in by_cluster], [1.0] * positions, penalty)
        model = Model("traveling_salesman")
        model.minimize(energy)
        return model

    def _milp(self):
        n = len(self.cluster_of)
        model = Model("traveling_salesman")
        # Open paths close through a dummy node n with free legs to and from it.
        root = n if not self.cycle else (self.start if self.start is not None else self.clusters[0][0])
        arcs = [(i, j) for i, j in zip(*np.nonzero(self.allowed))]
        if self.cycle and self.positions == 1:
            # A tour with one stop makes no move; a loop of length 0 closes it at that node.
            arcs += [(v, v) for v in range(n)]
        if not self.cycle:
            arcs += [(n, v) for v in range(n) if self.start in (None, v)]
            arcs += [(v, n) for v in range(n) if self.end in (None, v)]
        y = {arc: Binary(f"y[{arc[0]},{arc[1]}]") for arc in arcs}
        out_arcs = {v: [] for v in range(n + 1)}
        in_arcs = {v: [] for v in range(n + 1)}
        for i, j in arcs:
            out_arcs[i].append(y[i, j])
            in_arcs[j].append(y[i, j])
        single = len(self.clusters) == n
        visit = [1 if single else Binary(f"v[{v}]") for v in range(n)]
        for v in range(n):
            model.add_constraint(quicksum(out_arcs[v]) == visit[v], label=f"leave[{v}]")
            model.add_constraint(quicksum(in_arcs[v]) == visit[v], label=f"enter[{v}]")
        if not single:
            for c, cluster in enumerate(self.clusters):
                model.add_constraint(quicksum(visit[v] for v in cluster) == 1, label=f"cluster[{c}]")
        if not self.cycle:
            model.add_constraint(quicksum(out_arcs[n]) == 1, label="leave_dummy")
            model.add_constraint(quicksum(in_arcs[n]) == 1, label="enter_dummy")
        elif self.start is not None and not single:
            model.add_constraint(visit[self.start] == 1, label="start")
        # Lifted Miller-Tucker-Zemlin order of clusters outside the root's cluster.
        root_cluster = None if root == n else self.cluster_of[root]
        size = self.positions + (0 if self.cycle else 1)
        order = {v: Continuous(f"u[{v}]", 1.0, size - 1.0) for v in range(n) if self.cluster_of[v] != root_cluster}
        for i, j in arcs:
            if i in order and j in order and self.cluster_of[i] != self.cluster_of[j]:
                reverse = y.get((j, i))
                # Desrochers-Laporte lifting, valid for the single-node-per-cluster case.
                lifted = (size - 3) * reverse if reverse is not None and single and size >= 3 else 0
                model.add_constraint(order[i] - order[j] + (size - 1) * y[i, j] + lifted <= size - 2)
        for a, b in self.precedence:
            if b == root:
                raise ValueError(f"Node {b} starts the route and cannot follow node {a}")
            if a != root:
                model.add_constraint(order[a] + 1 <= order[b], label=f"precedence[{a},{b}]")
        model.minimize(dot([float(self.distances[i, j]) if i < n and j < n else 0.0 for i, j in arcs], list(y.values())))
        return model

    def _decode(self, values, result):
        n = len(self.cluster_of)
        if any(name.startswith("x[") for name in values):
            order = []
            for p in range(self.positions):
                chosen = [v for v in range(n) if values.get(f"x[{v},{p}]", 0) > 0.5]
                order += chosen[:1]
            extra = sum(1 for name, value in values.items() if name.startswith("x[") and value > 0.5) - len(order)
            violations = self._violations(order)
            if extra:
                violations.append(f"{extra} position assignments conflict")
        else:
            successor = {}
            for name, value in values.items():
                if name.startswith("y[") and value > 0.5:
                    i, j = (int(part) for part in name[2:-1].split(","))
                    successor[i] = j
            root = n if not self.cycle else (self.start if self.start is not None else next(iter(successor), 0))
            order, node = [], successor.get(root)
            if self.cycle and root in successor:
                order.append(root)
            while node is not None and node != root and node not in order and len(order) <= n:
                order.append(node)
                node = successor.get(node)
            order = [v for v in order if v != n]
            violations = self._violations(order)
        return TourSolution(self._length(order)[0], tuple(violations), result, order)
