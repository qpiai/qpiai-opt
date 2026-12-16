"""Vertex selection templates: maximum independent set, minimum vertex cover, maximum clique."""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from ...opt_modeller import Binary, Model, dot, quicksum
from ...opt_modeller.expressions import _float_contributions
from .._base import (
    Solution,
    Template,
    anchored_linear_terms,
    binary_energy,
    graph_edges,
    node_values,
    strictly_above,
)


@dataclass(frozen=True)
class VertexSetSolution(Solution):
    vertices: list


class MaximumIndependentSet(Template):
    """Maximum (weighted) independent set: no two selected nodes are adjacent.

    ``weights`` maps nodes to weights (default 1); nodes only listed there are isolated.
    """

    formulations = ("MILP", "QUBO", "ISING")
    _conflict = "are both selected"

    def __init__(self, graph, weights=None):
        nodes, edges = graph_edges(graph)
        self.nodes, self.weights = node_values(nodes, weights, "weights")
        self.edges = [(u, v) for u, v, _ in edges]

    def _conflicts(self):
        """Node pairs that may not both be selected."""

        return self.edges

    def _build(self, formulation, penalty):
        x = [Binary(f"x[{node}]") for node in range(len(self.nodes))]
        pairs = np.array(self._conflicts(), dtype=np.int64).reshape(-1, 2)
        model = Model(type(self).__name__)
        if formulation == "QUBO":
            if penalty is None:
                # Dropping a node from a conflicting pair loses at most its weight.
                penalty = strictly_above(max(float(self.weights.max(initial=0.0)), 0.0))
            positions = np.arange(len(x))
            model.maximize(
                binary_energy(
                    x, (positions, self.weights),
                    (pairs[:, 0], pairs[:, 1], np.full(len(pairs), -penalty)),
                )
            )
            return model
        for u, v in pairs.tolist():
            model.add_constraint(x[u] + x[v] <= 1)
        model.maximize(dot(self.weights.tolist(), x))
        return model

    def _selected(self, values):
        return [node for node in range(len(self.nodes)) if values[f"x[{node}]"] > 0.5]

    def _decode(self, values, result):
        selected = self._selected(values)
        chosen = set(selected)
        violations = tuple(
            f"Nodes {self.nodes[u]!r} and {self.nodes[v]!r} {self._conflict}"
            for u, v in self._conflicts() if u in chosen and v in chosen
        )
        objective = math.fsum(self.weights[selected])
        return VertexSetSolution(objective, violations, result, [self.nodes[i] for i in selected])


class MaximumClique(MaximumIndependentSet):
    """Maximum (weighted) clique: every two selected nodes are adjacent."""

    _conflict = "are selected but not adjacent"

    def _conflicts(self):
        adjacent = {(min(u, v), max(u, v)) for u, v in self.edges}
        n = len(self.nodes)
        return [(u, v) for u in range(n) for v in range(u + 1, n) if (u, v) not in adjacent]


class MinimumVertexCover(MaximumIndependentSet):
    """Minimum (weighted) vertex cover: every edge has a selected endpoint."""

    def _build(self, formulation, penalty):
        x = [Binary(f"x[{node}]") for node in range(len(self.nodes))]
        pairs = np.array(self.edges, dtype=np.int64).reshape(-1, 2)
        model = Model("MinimumVertexCover")
        if formulation == "QUBO":
            if penalty is None:
                # Adding the cheaper endpoint of an uncovered edge removes its penalty
                # and cannot uncover any other edge.
                cheaper = np.minimum(self.weights[pairs[:, 0]], self.weights[pairs[:, 1]])
                penalty = strictly_above(float(cheaper.max(initial=0.0)))
            # Each edge adds penalty * (1 - x_u)(1 - x_v).
            degree = np.bincount(pairs.ravel(), minlength=len(x))
            exact_penalty = Fraction(penalty)
            constant, *constant_residual = _float_contributions(
                exact_penalty * len(pairs), "Vertex-cover penalty offset",
            )
            linear_penalty = -penalty * degree
            diagonal = self.weights + linear_penalty
            weights_larger = np.abs(self.weights) >= np.abs(linear_penalty)
            large = np.where(weights_larger, self.weights, linear_penalty)
            small = np.where(weights_larger, linear_penalty, self.weights)
            residual = small - (diagonal - large)
            energy = binary_energy(
                x, (np.arange(len(x)), diagonal),
                (pairs[:, 0], pairs[:, 1], np.full(len(pairs), penalty)),
                constant,
            )
            if constant_residual:
                energy += quicksum(constant_residual)
            numerator = exact_penalty.numerator
            significand = numerator // (numerator & -numerator)
            # FastTwoSum recovers only the addition error. A large or fine-grid
            # penalty may already have rounded when multiplied by the degree.
            if (significand * int(degree.max(initial=0))).bit_length() > 53:
                product_residual = {
                    int(d): -exact_penalty * int(d) - Fraction(-penalty * int(d))
                    for d in np.unique(degree)
                }
                by_limb = []
                for i, d in enumerate(degree):
                    exact = Fraction(float(residual[i])) + product_residual[d]
                    if exact:
                        for limb, value in enumerate(_float_contributions(exact, "Vertex-cover coefficient residual")):
                            if limb == len(by_limb):
                                by_limb.append([])
                            by_limb[limb].append((x[i], value))
                for limb, terms in enumerate(by_limb):
                    energy += anchored_linear_terms(terms, name=f"cover_precision_{limb}")
            elif np.any(residual):
                terms = [(x[i], float(residual[i])) for i in np.flatnonzero(residual)]
                energy += anchored_linear_terms(terms, name="cover_precision")
            model.minimize(energy)
            return model
        for u, v in pairs.tolist():
            model.add_constraint(x[u] + x[v] >= 1)
        model.minimize(dot(self.weights.tolist(), x))
        return model

    def _decode(self, values, result):
        selected = self._selected(values)
        chosen = set(selected)
        violations = tuple(
            f"Edge ({self.nodes[u]!r}, {self.nodes[v]!r}) is not covered"
            for u, v in self.edges if u not in chosen and v not in chosen
        )
        objective = math.fsum(self.weights[selected])
        return VertexSetSolution(objective, violations, result, [self.nodes[i] for i in selected])
