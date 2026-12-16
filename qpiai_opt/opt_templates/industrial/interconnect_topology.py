"""Interconnect topology: route several nets as Steiner trees through a capacitated routing graph."""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from ...opt_modeller import Binary, Continuous, Model, quicksum
from .._base import Solution, Template, edge_table, finite_real, float_array, positive_integer
from ..combinatorial.network_design import _arc_keys

DIRECTIONS = ("horizontal", "vertical", "both")


@dataclass(frozen=True)
class InterconnectSolution(Solution):
    """``routes`` maps each net to the edges of its tree; ``wirelength`` is their total
    cost excluding vias, ``vias`` counts via edges and ``overflow`` maps edges to the
    tracks used beyond their capacity. ``objective`` is the routing cost plus the overflow
    cost. Edge keys are ``(u, v)``, or ``(u, v, k)`` when the graph has parallel edges."""

    routes: dict
    wirelength: float
    vias: int
    overflow: dict


class _Graph:
    """A graph given by its nodes and its ``(u, v, attributes)`` edges."""

    def __init__(self, nodes, edges):
        self.nodes, self._edges = nodes, edges

    def edges(self, data=True):
        return self._edges


class InterconnectTopologyOptimization(Template):
    """Route nets through a routing graph at least cost (global routing with Steiner trees).

    ``graph`` is a NetworkX-style graph or an edge list ``(u, v, attributes)``: ``weight`` is
    an edge's cost (wire length, delay; default 1), ``capacity`` the tracks it offers
    (unlimited by default) and a true ``via`` marks a via between layers. ``nets`` maps each
    net to its pins (graph nodes); every net becomes a tree connecting its pins. A net uses
    ``net_widths`` tracks (default 1) on each edge it crosses. Capacities are hard limits
    unless ``overflow_cost`` prices each track beyond capacity. :meth:`from_grid` builds a
    layered grid with preferred routing directions, vias and blockages.
    """

    formulations = ("MILP",)

    def __init__(self, graph, nets, *, net_widths=None, overflow_cost=None):
        self.nodes, self.endpoints, attributes = edge_table(graph, {"weight": 1.0, "capacity": math.inf, "via": 0.0})
        self.keys = _arc_keys(self.nodes, self.endpoints, directed=False)
        self.costs, self.capacities, self.vias = attributes["weight"], attributes["capacity"], attributes["via"] != 0
        if not np.isfinite(self.costs).all() or (self.costs < 0).any() or (self.capacities < 0).any():
            raise ValueError("Edge weights must be finite and non-negative, capacities non-negative")
        position = {node: i for i, node in enumerate(self.nodes)}
        items = list(nets.items()) if hasattr(nets, "items") else list(enumerate(nets))
        self.net_labels = [label for label, _ in items]
        self.pins = []
        for label, pins in items:
            pins = list(pins)
            missing = [pin for pin in pins if pin not in position]
            if missing:
                raise ValueError(f"Pin {missing[0]!r} of net {label!r} is not a node of the routing graph")
            self.pins.append(list(dict.fromkeys(position[pin] for pin in pins)))
        widths = {} if net_widths is None else net_widths
        if not hasattr(widths, "items"):
            if np.ndim(widths) != 1 or len(widths) != len(self.net_labels):
                raise ValueError("net_widths needs one width per net, as a list in net order or a mapping")
            widths = dict(zip(self.net_labels, widths))
        unknown = [label for label in widths if label not in set(self.net_labels)]
        if unknown:
            raise ValueError(f"net_widths names unknown net {unknown[0]!r}")
        self.widths = np.array([finite_real(widths.get(label, 1.0), f"width of net {label!r}", nonnegative=True)
                                for label in self.net_labels])
        self.overflow_cost = None if overflow_cost is None else finite_real(overflow_cost, "overflow_cost", nonnegative=True)
        n = len(self.nodes)
        labels = connected_components(csr_matrix((np.ones(len(self.endpoints)), (self.endpoints[:, 0], self.endpoints[:, 1])),
                                                 shape=(n, n)), directed=False)[1] if n else []
        for label, pins in zip(self.net_labels, self.pins):
            if len({labels[p] for p in pins}) > 1:
                raise ValueError(f"The pins of net {label!r} are not connected in the routing graph")
        self.routed = [k for k, pins in enumerate(self.pins) if len(pins) > 1]

    @classmethod
    def from_grid(cls, columns, rows, nets, *, layers=1, directions=None, capacities=1, via_cost=1.0,
                  via_capacity=None, wire_cost=1.0, blocked=(), net_widths=None, overflow_cost=None):
        """Build the routing graph of a ``columns`` x ``rows`` grid of global-routing cells on
        ``layers`` metal layers.

        Nodes are ``(x, y, layer)``; a pin ``(x, y)`` lies on layer 0. ``directions`` gives
        each layer's routing direction (``"horizontal"``, ``"vertical"`` or ``"both"``); by
        default one layer routes both ways and several alternate, starting horizontal.
        ``capacities`` gives the tracks per grid edge, one value or one per layer;
        ``via_capacity`` limits vias per cell (unlimited by default). Moving one cell costs
        ``wire_cost`` and changing layer ``via_cost``. ``blocked`` lists cells ``(x, y)``
        (all layers) or ``(x, y, layer)`` that no wire may enter.
        """

        columns, rows, layers = (positive_integer(v, name) for v, name in ((columns, "columns"), (rows, "rows"),
                                                                             (layers, "layers")))
        if directions is None:
            directions = ["both"] if layers == 1 else [("horizontal", "vertical")[layer_index % 2] for layer_index in range(layers)]
        directions = list(directions)
        if len(directions) != layers or any(d not in DIRECTIONS for d in directions):
            raise ValueError(f"directions needs one of {', '.join(map(repr, DIRECTIONS))} per layer")
        tracks = float_array(capacities, "capacities")
        if tracks.shape not in ((), (layers,)):
            raise ValueError("capacities must be one value or one per layer")
        tracks = np.broadcast_to(tracks, (layers,))

        def cell(value, what):
            value = tuple(value)
            if len(value) not in (2, 3) or not all(
                isinstance(c, numbers.Real) and not isinstance(c, bool) and math.isfinite(c) and c == int(c) and 0 <= c < limit
                for c, limit in zip(value, (columns, rows, layers))
            ):
                raise ValueError(f"{what} {value!r} must be (x, y) or (x, y, layer) on the {columns} x {rows} grid "
                                 f"of {layers} layer(s)")
            return tuple(int(c) for c in value)

        closed = set()
        for blocked_cell in blocked:
            blocked_cell = cell(blocked_cell, "Blocked cell")
            closed |= {blocked_cell} if len(blocked_cell) == 3 else {(*blocked_cell, layer_index) for layer_index in range(layers)}
        edges = []
        for layer_index in range(layers):
            for x in range(columns):
                for y in range(rows):
                    if (x, y, layer_index) in closed:
                        continue
                    if directions[layer_index] in ("horizontal", "both") and x + 1 < columns and (x + 1, y, layer_index) not in closed:
                        edges.append(((x, y, layer_index), (x + 1, y, layer_index), {"weight": wire_cost, "capacity": tracks[layer_index]}))
                    if directions[layer_index] in ("vertical", "both") and y + 1 < rows and (x, y + 1, layer_index) not in closed:
                        edges.append(((x, y, layer_index), (x, y + 1, layer_index), {"weight": wire_cost, "capacity": tracks[layer_index]}))
                    if layer_index + 1 < layers and (x, y, layer_index + 1) not in closed:
                        attributes = {"weight": via_cost, "via": 1.0}
                        if via_capacity is not None:
                            attributes["capacity"] = via_capacity
                        edges.append(((x, y, layer_index), (x, y, layer_index + 1), attributes))

        def node(pin):
            pin = cell(pin, "Pin")
            pin = pin if len(pin) == 3 else (*pin, 0)
            if pin in closed:
                raise ValueError(f"Pin {pin!r} lies in a blocked cell")
            return pin

        items = nets.items() if hasattr(nets, "items") else enumerate(nets)
        nets = {label: [node(pin) for pin in pins] for label, pins in items}
        pins = [pin for members in nets.values() for pin in members]
        nodes = list(dict.fromkeys([*(end for edge in edges for end in edge[:2]), *pins]))
        return cls(_Graph(nodes, edges), nets, net_widths=net_widths, overflow_cost=overflow_cost)

    def _build(self, formulation, penalty):
        model = Model("interconnect_topology")
        n = len(self.nodes)
        arcs = [(e, u, v) for e, (a, b) in enumerate(self.endpoints.tolist()) for u, v in ((a, b), (b, a))]
        heads = [[] for _ in range(n)]
        tails = [[] for _ in range(n)]
        for index, (_, u, v) in enumerate(arcs):
            tails[u].append(index)
            heads[v].append(index)
        usage = [[] for _ in self.endpoints]
        cost = []
        for k in self.routed:
            pins = self.pins[k]
            root, others = pins[0], set(pins[1:])
            x = [Binary(f"x[{k},{e},{u},{v}]") for e, u, v in arcs]
            for e in range(len(self.endpoints)):
                both = x[2 * e] + x[2 * e + 1]
                model.add_constraint(both <= 1)
                usage[e].append(float(self.widths[k]) * both)
                if self.costs[e]:
                    cost.append(float(self.costs[e]) * both)
            for v in range(n):
                # Arborescence: one arc into each pin but the root, at most one elsewhere.
                into = quicksum(x[a] for a in heads[v])
                if v == root:
                    if heads[v]:
                        model.add_constraint(into == 0)
                elif v in others:
                    model.add_constraint(into == 1, label=f"pin[{k},{v}]")
                elif heads[v]:
                    model.add_constraint(into <= 1)
            for t in pins[1:]:
                # One unit from the root to pin t over chosen arcs (multicommodity flow).
                flow = [Continuous(f"f[{k},{t},{a}]", 0.0, 1.0) for a in range(len(arcs))]
                for a, f in enumerate(flow):
                    model.add_constraint(f <= x[a])
                for v in range(n):
                    if heads[v] or tails[v]:
                        net = quicksum(flow[a] for a in tails[v]) - quicksum(flow[a] for a in heads[v])
                        model.add_constraint(net == (1 if v == root else -1 if v == t else 0))
        routed_widths = self.widths[self.routed].tolist()
        max_load = math.fsum(routed_widths)
        rounded_down = math.fsum([*routed_widths, -max_load]) > 0
        for e, terms in enumerate(usage):
            if not terms or not np.isfinite(self.capacities[e]):
                continue
            if max_load < self.capacities[e] or (max_load == self.capacities[e] and not rounded_down):
                continue  # no routing can exceed it
            capacity = float(self.capacities[e])
            if self.overflow_cost is not None:
                extra = Continuous(f"o[{e}]", 0.0)
                cost.append(self.overflow_cost * extra)
                capacity = capacity + extra
            model.add_constraint(quicksum(terms) <= capacity, label=f"capacity[{e}]")
        model.minimize(quicksum(cost))
        return model

    def _pin_tree(self, chosen, pins, labels):
        """Return the edges of ``chosen`` that join ``pins``.

        The solver may also select edges of cost 0 that serve no pin: those outside the
        components of the pins and the branches that end at no pin are dropped.
        """

        components = {labels[p] for p in pins}
        kept = {e for e in chosen if labels[self.endpoints[e, 0]] in components}
        incident = {}
        for e in kept:
            for v in self.endpoints[e].tolist():
                incident.setdefault(v, set()).add(e)
        terminals = set(pins)
        leaves = [v for v, edges in incident.items() if len(edges) == 1 and v not in terminals]
        while leaves:
            v = leaves.pop()
            if len(incident[v]) != 1:
                continue
            e = incident[v].pop()
            kept.discard(e)
            for w in self.endpoints[e].tolist():
                incident[w].discard(e)
                if len(incident[w]) == 1 and w not in terminals:
                    leaves.append(w)
        return sorted(kept)

    def _decode(self, values, result):
        n = len(self.nodes)
        violations, routes = [], {}
        widths = [[] for _ in self.endpoints]
        used_cost, wirelength, vias = 0.0, 0.0, 0
        routed = set(self.routed)
        for k, (label, pins) in enumerate(zip(self.net_labels, self.pins)):
            chosen = []
            if k in routed:
                chosen = [e for e, (u, v) in enumerate(self.endpoints.tolist())
                          if values[f"x[{k},{e},{u},{v}]"] + values[f"x[{k},{e},{v},{u}]"] > 0.5]
                ends = self.endpoints[chosen]
                labels = connected_components(csr_matrix((np.ones(len(ends)), (ends[:, 0], ends[:, 1])), shape=(n, n)),
                                              directed=False)[1]
                if len({labels[p] for p in pins}) > 1:
                    violations.append(f"Net {label!r} does not connect all its pins")
                chosen = self._pin_tree(chosen, pins, labels)
            for e in chosen:
                widths[e].append(self.widths[k])
            used_cost += math.fsum(self.costs[chosen])
            wirelength += math.fsum(self.costs[chosen][~self.vias[chosen]])
            vias += int(self.vias[chosen].sum())
            routes[label] = [self.keys[e] for e in chosen]
        overflow = {}
        for e in np.flatnonzero(np.isfinite(self.capacities)):
            excess = math.fsum([*widths[e], -self.capacities[e]])
            if excess > 0:
                overflow[self.keys[e]] = excess
        if self.overflow_cost is None:
            violations += [f"Edge {edge!r} exceeds its capacity by {excess:.17g} tracks"
                           for edge, excess in overflow.items()]
        objective = used_cost + (self.overflow_cost or 0.0) * math.fsum(overflow.values())
        return InterconnectSolution(objective, tuple(violations), result, routes, wirelength, vias, overflow)
