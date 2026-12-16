"""Graph colouring: minimum colouring, fixed number of colours, list colouring and precolouring."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ...opt_modeller import Binary, Model, quicksum
from .._base import (
    Solution,
    Template,
    binary_energy,
    graph_edges,
    positive_integer,
    squared_penalty,
    strictly_above,
)


@dataclass(frozen=True)
class ColoringSolution(Solution):
    """``coloring`` maps nodes to colours ``0, 1, ...``; ``objective`` counts colours used."""

    coloring: dict
    colors_used: int


class GraphColoring(Template):
    """Proper vertex colouring: adjacent nodes receive different colours.

    With ``colors=None`` the number of colours used is minimized; with ``colors=k`` any
    proper colouring with colours ``0..k-1`` is sought. ``allowed`` maps nodes to their
    admissible colours (list colouring) and ``fixed`` maps nodes to a required colour
    (precolouring).
    """

    formulations = ("MILP", "QUBO")

    def __init__(self, graph, colors=None, *, allowed=None, fixed=None):
        self.nodes, edges = graph_edges(graph)
        self.edges = [(u, v) for u, v, _ in edges]
        restrictions = (
            ({node: list(choices) for node, choices in (allowed or {}).items()}, "allowed"),
            ({node: [color] for node, color in (fixed or {}).items()}, "fixed"),
        )
        known = set(self.nodes)
        extra = [node for mapping, _ in restrictions for node in mapping]
        self.nodes += [node for node in dict.fromkeys(extra) if node not in known]
        position = {node: index for index, node in enumerate(self.nodes)}
        self.minimize_colors = colors is None
        if self.minimize_colors:
            # Colour classes of unrestricted nodes alone can take any free labels, so an optimum
            # fits in the listed labels plus a greedy colouring of the unrestricted subgraph.
            labels = {int(c) for mapping, _ in restrictions for choices in mapping.values() for c in choices
                      if isinstance(c, (int, np.integer)) and not isinstance(c, (bool, np.bool_)) and c >= 0}
            restricted = {position[node] for node in extra}
            extras = self._greedy_colors(restricted)
            fresh = [label for label in range(extras + len(labels)) if label not in labels][:extras]
            self.palette = sorted(labels.union(fresh))
        else:
            self.palette = range(positive_integer(colors, "colors"))
        self.colors = len(self.palette)

        self.choices = [self.palette for _ in self.nodes]
        for mapping, name in restrictions:
            for node, choices in mapping.items():
                if any(not isinstance(c, (int, np.integer)) or isinstance(c, (bool, np.bool_)) or c not in self.palette
                       for c in choices):
                    raise ValueError(f"{name} colours of node {node!r} must be nonnegative admissible integers")
                index = position[node]
                offered = self.choices[index]
                self.choices[index] = sorted({int(c) for c in choices if c in offered})
                if not self.choices[index]:
                    raise ValueError(f"Node {node!r} has no admissible colour")
        self.keys = [(node, color) for node in range(len(self.nodes)) for color in self.choices[node]]

    def _greedy_colors(self, excluded=()):
        """Return the number of colours of a largest-degree-first greedy colouring of the
        subgraph without the ``excluded`` node positions."""

        neighbours = {node: set() for node in range(len(self.nodes)) if node not in excluded}
        for u, v in self.edges:
            if u in neighbours and v in neighbours:
                neighbours[u].add(v)
                neighbours[v].add(u)
        color = {}
        for node in sorted(neighbours, key=lambda i: -len(neighbours[i])):
            used = {color[other] for other in neighbours[node] if other in color}
            color[node] = next(c for c in range(len(used) + 1) if c not in used)
        return max(color.values(), default=-1) + 1

    def _build(self, formulation, penalty):
        slot = {key: index for index, key in enumerate(self.keys)}
        color_slot = {color: index for index, color in enumerate(self.palette)} if self.minimize_colors else {}
        x = [Binary(f"x[{node},{color}]") for node, color in self.keys]
        groups = [[slot[node, c] for c in self.choices[node]] for node in range(len(self.nodes))]
        conflicts = np.array(
            [(slot[u, c], slot[v, c], color_slot.get(c, 0)) for u, v in self.edges for c in self.choices[u] if (v, c) in slot],
            dtype=np.int64,
        ).reshape(-1, 3)
        model = Model("graph_coloring")
        if formulation == "QUBO":
            if penalty is None:
                # No colouring uses more than the available colours, and every violation costs
                # at least the penalty weight.
                penalty = strictly_above(float(self.colors) if self.minimize_colors else 0.0)
            variables = list(x)
            energy = squared_penalty(x, groups, [np.ones(len(g)) for g in groups], [1.0] * len(groups), penalty)
            energy = energy + binary_energy(
                x, None, (conflicts[:, 0], conflicts[:, 1], np.full(len(conflicts), penalty))
            )
            if self.minimize_colors:
                # y[c] counts colour c as used; x[v,c] = 1 with y[c] = 0 costs the penalty.
                y = [Binary(f"y[{c}]") for c in self.palette]
                variables += y
                members = np.array([slot[key] for key in self.keys], dtype=np.int64)
                colors = np.array([color_slot[color] for _, color in self.keys], dtype=np.int64) + len(x)
                energy = energy + binary_energy(
                    variables,
                    (np.concatenate((members, np.arange(len(x), len(variables)))),
                     np.concatenate((np.full(len(members), penalty), np.ones(len(y))))),
                    (members, colors, np.full(len(members), -penalty)),
                )
            model.minimize(energy)
            return model

        for node, group in enumerate(groups):
            model.add_constraint(quicksum(x[i] for i in group) == 1, label=f"color[{node}]")
        if not self.minimize_colors:
            for i, j, _ in conflicts.tolist():
                model.add_constraint(x[i] + x[j] <= 1)
            model.minimize(quicksum([]))
            return model
        y = [Binary(f"y[{c}]") for c in self.palette]
        for i, j, color in conflicts.tolist():
            model.add_constraint(x[i] + x[j] <= y[color])
        linked = set(conflicts[:, :2].ravel().tolist())
        for index, (_, color) in enumerate(self.keys):
            if index not in linked:
                model.add_constraint(x[index] <= y[color_slot[color]])
        if all(len(choices) == self.colors for choices in self.choices):
            # Without colour restrictions colours are interchangeable: use the lowest ones.
            for c in range(self.colors - 1):
                model.add_constraint(y[c] >= y[c + 1])
        model.minimize(quicksum(y))
        return model

    def _decode(self, values, result):
        coloring, violations = {}, []
        for node in range(len(self.nodes)):
            chosen = [c for c in self.choices[node] if values[f"x[{node},{c}]"] > 0.5]
            if len(chosen) != 1:
                violations.append(f"Node {self.nodes[node]!r} has {len(chosen)} colours")
            if chosen:
                coloring[self.nodes[node]] = chosen[0]
        for u, v in self.edges:
            cu, cv = coloring.get(self.nodes[u]), coloring.get(self.nodes[v])
            if cu is not None and cu == cv:
                violations.append(f"Adjacent nodes {self.nodes[u]!r} and {self.nodes[v]!r} share colour {cu}")
        used = len(set(coloring.values()))
        return ColoringSolution(float(used), tuple(violations), result, coloring, used)
