"""Matching templates: graph matching (bipartite or general) and hypergraph matching."""

from __future__ import annotations

import itertools
import math
import numbers
from dataclasses import dataclass

import numpy as np

from ..._numeric import fsum_by_key
from ...opt_modeller import Binary, Model, dot, quicksum
from .._base import (
    Solution,
    Template,
    binary_energy,
    finite_real,
    flag,
    graph_edges,
    polynomial,
    real_array,
    squared_penalty,
    strictly_above,
)


@dataclass(frozen=True)
class MatchingSolution(Solution):
    """``matching`` lists the selected edges (or hyperedges)."""

    matching: list


class Matching(Template):
    """Maximum-weight matching of a graph; bipartite graphs need no special input.

    Edge weights default to 1 (maximum cardinality matching). ``perfect=True`` requires
    every node to be matched; ``maximize=False`` minimizes the weight instead.
    """

    formulations = ("MILP", "QUBO")

    def __init__(self, graph, *, perfect=False, maximize=True):
        self.nodes, edges, self.keys = graph_edges(graph, with_keys=True)
        self.edges = [(u, v) for u, v, _ in edges]
        self.weights = np.array([w for _, _, w in edges])
        self.perfect, self.maximize = flag(perfect, "perfect"), flag(maximize, "maximize")
        self.incident = [[] for _ in self.nodes]
        for index, (u, v) in enumerate(self.edges):
            self.incident[u].append(index)
            self.incident[v].append(index)

    def _build(self, formulation, penalty):
        x = [Binary(f"x[{e}]") for e in range(len(self.edges))]
        model = Model("matching")
        sign = 1.0 if self.maximize else -1.0
        if formulation == "MILP":
            for node, edges in enumerate(self.incident):
                degree = quicksum(x[e] for e in edges)
                model.add_constraint(degree == 1 if self.perfect else degree <= 1, label=f"node[{node}]")
            (model.maximize if self.maximize else model.minimize)(dot(self.weights.tolist(), x))
            return model
        if self.perfect:
            if penalty is None:
                # Any two edge selections differ in weight by at most the sum of |weights|.
                penalty = strictly_above(math.fsum(np.abs(self.weights)))
            groups = self.incident
            constraint = squared_penalty(x, groups, [np.ones(len(g)) for g in groups], [1.0] * len(groups), penalty)
        else:
            if penalty is None:
                # Dropping one of two edges sharing a node loses at most the largest gain.
                penalty = strictly_above(max(float((sign * self.weights).max(initial=0.0)), 0.0))
            pairs = np.array([p for edges in self.incident for p in itertools.combinations(edges, 2)],
                             dtype=np.int64).reshape(-1, 2)
            constraint = binary_energy(x, None, (pairs[:, 0], pairs[:, 1], np.full(len(pairs), penalty)))
        objective = binary_energy(x, (np.arange(len(x)), self.weights))
        if self.maximize:
            model.maximize(objective - constraint)
        else:
            model.minimize(objective + constraint)
        return model

    def _decode(self, values, result):
        chosen = [e for e in range(len(self.edges)) if values[f"x[{e}]"] > 0.5]
        degree = np.zeros(len(self.nodes), dtype=np.int64)
        for e in chosen:
            degree[list(self.edges[e])] += 1
        violations = [f"Node {self.nodes[v]!r} is matched {degree[v]} times" for v in np.flatnonzero(degree > 1)]
        if self.perfect:
            violations += [f"Node {self.nodes[v]!r} is unmatched" for v in np.flatnonzero(degree == 0)]
        matching = [self.keys[e] for e in chosen]
        return MatchingSolution(math.fsum(self.weights[chosen]), tuple(violations), result, matching)


class HypergraphMatching(Template):
    """Maximum-weight set of vertex-disjoint hyperedges.

    ``hyperedges`` lists vertex tuples, for example ``(sensor_1_detection, sensor_2_detection,
    sensor_3_detection)`` triples in multidimensional matching. ``affinities`` maps tuples of
    hyperedge indices to a value earned when all of them are selected (higher-order
    affinity); it makes the HUBO formulation genuinely higher order.
    """

    formulations = ("MILP", "HUBO")

    def __init__(self, hyperedges, weights=None, *, affinities=None):
        self.hyperedges = [tuple(dict.fromkeys(edge)) for edge in hyperedges]
        if any(not edge for edge in self.hyperedges):
            raise ValueError("Hyperedges must not be empty")
        self.weights = np.ones(len(self.hyperedges)) if weights is None else real_array(weights, "weights", ndim=1)
        if len(self.weights) != len(self.hyperedges):
            raise ValueError("weights must have one value per hyperedge")
        terms = []
        for group, value in (affinities or {}).items():
            group = tuple(group)
            if not all(isinstance(e, numbers.Integral) and not isinstance(e, bool)
                       and 0 <= e < len(self.hyperedges) for e in group):
                raise ValueError(f"Affinity group {group!r} must name at least two hyperedge indices")
            group = tuple(sorted(set(map(int, group))))
            if len(group) < 2:
                raise ValueError(f"Affinity group {group!r} must name at least two hyperedge indices")
            terms.append((group, finite_real(value, "Each affinity")))
        self.affinities = fsum_by_key(terms)
        vertices = {}
        self.incident = []
        for index, edge in enumerate(self.hyperedges):
            for vertex in edge:
                if vertex not in vertices:
                    vertices[vertex] = len(self.incident)
                    self.incident.append([])
                self.incident[vertices[vertex]].append(index)
        self.vertices = list(vertices)

    def _value(self, chosen):
        chosen = set(chosen)
        return math.fsum([*self.weights[sorted(chosen)], *(v for g, v in self.affinities.items() if chosen.issuperset(g))])

    def _build(self, formulation, penalty):
        x = [Binary(f"x[{e}]") for e in range(len(self.hyperedges))]
        model = Model("hypergraph_matching")
        if formulation == "MILP":
            for vertex, edges in enumerate(self.incident):
                if len(edges) > 1:
                    model.add_constraint(quicksum(x[e] for e in edges) <= 1, label=f"vertex[{vertex}]")
            objective = [dot(self.weights.tolist(), x)]
            for index, (group, value) in enumerate(self.affinities.items()):
                # y equals the product of the group's selections where the objective pushes on it.
                y = Binary(f"y[{index}]")
                if value > 0:
                    for e in group:
                        model.add_constraint(y <= x[e])
                else:
                    model.add_constraint(y >= quicksum(x[e] for e in group) - (len(group) - 1))
                objective.append(value * y)
            model.maximize(quicksum(objective))
            return model
        if penalty is None:
            # Dropping a hyperedge loses at most its weight plus its positive affinities.
            gain = np.maximum(self.weights, 0)
            for group, value in self.affinities.items():
                gain[list(group)] += max(value, 0.0)
            penalty = strictly_above(float(gain.max(initial=0.0)))
        conflicts = {pair for edges in self.incident for pair in itertools.combinations(edges, 2)}
        terms = [(w, (x[e],)) for e, w in enumerate(self.weights.tolist())]
        terms += [(value, tuple(x[e] for e in group)) for group, value in self.affinities.items()]
        terms += [(-penalty, (x[a], x[b])) for a, b in sorted(conflicts)]
        model.maximize(polynomial(terms))
        return model

    def _decode(self, values, result):
        chosen = [e for e in range(len(self.hyperedges)) if values[f"x[{e}]"] > 0.5]
        selected = set(chosen)
        use = np.array([sum(1 for e in edges if e in selected) for edges in self.incident], dtype=np.int64)
        violations = tuple(f"Vertex {self.vertices[v]!r} is in {use[v]} selected hyperedges" for v in np.flatnonzero(use > 1))
        return MatchingSolution(self._value(chosen), violations, result, [self.hyperedges[e] for e in chosen])
