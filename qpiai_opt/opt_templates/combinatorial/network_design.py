"""Network optimization: spanning and Steiner trees, flows and network design."""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, maximum_flow

from ..._numeric import DEFAULT_FEASIBILITY_TOLERANCE
from ...opt_modeller import Binary, Continuous, Integer, Model, quicksum
from ...opt_modeller.utils.exceptions import NumericalStabilityError
from .._base import Solution, Template, edge_table, finite_real, graph_edges
from .._base import balance_scale as _balance_scale

_TOLERANCE = 1e-6


@dataclass(frozen=True)
class TreeSolution(Solution):
    """``edges`` lists the selected edges; ``objective`` is their total weight."""

    edges: list


@dataclass(frozen=True)
class SteinerSolution(TreeSolution):
    steiner_nodes: list


@dataclass(frozen=True)
class FlowSolution(Solution):
    """``flows`` maps arcs ``(u, v)`` to their flow; with commodities it maps each commodity
    index to such a mapping."""

    flows: dict


@dataclass(frozen=True)
class NetworkDesignSolution(FlowSolution):
    """``edges`` lists the built edges; ``flows`` holds each demand's routing."""

    edges: list


def _components(n, endpoints):
    graph = csr_matrix((np.ones(len(endpoints)), (endpoints[:, 0], endpoints[:, 1])), shape=(n, n))
    return connected_components(graph, directed=False)[1]


def _net_outflow(n, endpoints, flow):
    terms = [[] for _ in range(n)]
    for (tail, head), amount in zip(endpoints, flow):
        terms[tail].append(amount)
        terms[head].append(-amount)
    return np.array([math.fsum(row) for row in terms])


def _arc_incidence(n, arcs):
    tails, heads = [[] for _ in range(n)], [[] for _ in range(n)]
    for i, (_, a, b) in enumerate(arcs):
        tails[a].append(i)
        heads[b].append(i)
    return tails, heads


class MinimumSpanningTree(Template):
    """Minimum-weight spanning tree of a graph; a disconnected graph gets a minimum spanning
    forest (one tree per connected component), as in NetworkX. Parallel edges are allowed."""

    formulations = ("MILP",)

    def __init__(self, graph):
        self.nodes, edges, self.keys = graph_edges(graph, with_keys=True)
        self.endpoints = np.array([(u, v) for u, v, _ in edges], dtype=np.int64).reshape(-1, 2)
        self.weights = np.array([w for _, _, w in edges])
        self.components = _components(len(self.nodes), self.endpoints) if self.nodes else np.empty(0, dtype=np.int64)
        self.trees = len(set(self.components.tolist()))

    def _build(self, formulation, penalty):
        n = len(self.nodes)
        model = Model("minimum_spanning_tree")
        x = [Binary(f"x[{e}]") for e in range(len(self.endpoints))]
        model.add_constraint(quicksum(x) == n - self.trees, label="tree_size")
        # The first node of each component sends one unit to every other node of it over
        # selected edges only.
        roots = {label: node for node, label in reversed(list(enumerate(self.components.tolist())))}
        size = np.bincount(self.components, minlength=self.trees) if n else np.empty(0)
        out, into = [[] for _ in range(n)], [[] for _ in range(n)]
        for e, (u, v) in enumerate(self.endpoints.tolist()):
            bound = float(size[self.components[u]] - 1)
            for a, b in ((u, v), (v, u)):
                flow = Continuous(f"f[{e},{a},{b}]", 0.0, bound)
                model.add_constraint(flow <= bound * x[e])
                out[a].append(flow)
                into[b].append(flow)
        for node in range(n):
            label = self.components[node]
            model.add_constraint(
                quicksum(out[node]) - quicksum(into[node]) ==
                (float(size[label] - 1) if roots[label] == node else -1.0),
                label=f"connect[{node}]",
            )
        model.minimize(quicksum(float(w) * xe for w, xe in zip(self.weights, x)))
        return model

    def _decode(self, values, result):
        chosen = [e for e in range(len(self.endpoints)) if values[f"x[{e}]"] > 0.5]
        n = len(self.nodes)
        violations = []
        if len(chosen) != n - self.trees or (n and len(set(_components(n, self.endpoints[chosen]).tolist())) != self.trees):
            violations.append("The selected edges do not form a spanning tree" if self.trees == 1
                              else "The selected edges do not form a spanning forest")
        edges = [self.keys[e] for e in chosen]
        return TreeSolution(math.fsum(self.weights[chosen]), tuple(violations), result, edges)


class SteinerTree(Template):
    """Minimum-weight tree connecting the ``terminals`` of a graph with non-negative weights
    (parallel edges allowed)."""

    formulations = ("MILP",)

    def __init__(self, graph, terminals):
        self.nodes, edges, self.keys = graph_edges(graph, with_keys=True)
        self.endpoints = np.array([(u, v) for u, v, _ in edges], dtype=np.int64).reshape(-1, 2)
        self.weights = np.array([w for _, _, w in edges])
        if (self.weights < 0).any():
            raise ValueError("Steiner tree edge weights must be non-negative")
        position = {node: index for index, node in enumerate(self.nodes)}
        terminals = list(terminals)
        missing = [t for t in terminals if t not in position]
        if missing:
            raise ValueError(f"Terminal {missing[0]!r} is not in the graph")
        self.terminals = list(dict.fromkeys(position[t] for t in terminals))
        if not self.terminals:
            raise ValueError("At least one terminal is required")
        labels = _components(len(self.nodes), self.endpoints) if len(self.nodes) else []
        if len({labels[t] for t in self.terminals}) > 1:
            raise ValueError("The terminals are not connected in the graph")

    def _build(self, formulation, penalty):
        model = Model("steiner_tree")
        root, others = self.terminals[0], self.terminals[1:]
        arcs = {}  # (edge, tail, head) -> orientation variable
        used = []
        for e, (u, v) in enumerate(self.endpoints.tolist()):
            arcs[e, u, v] = Binary(f"x[{e},{u},{v}]")
            arcs[e, v, u] = Binary(f"x[{e},{v},{u}]")
            model.add_constraint(arcs[e, u, v] + arcs[e, v, u] <= 1)
            used.append(float(self.weights[e]) * (arcs[e, u, v] + arcs[e, v, u]))
        # The root sends one unit to every other terminal through chosen arcs (strong
        # multicommodity flow formulation).
        tails, heads = _arc_incidence(len(self.nodes), arcs)
        for t in others:
            flow = [Continuous(f"f[{t},{e},{a},{b}]", 0.0, 1.0) for e, a, b in arcs]
            for f, x in zip(flow, arcs.values()):
                model.add_constraint(f <= x)
            for node, (outgoing, incoming) in enumerate(zip(tails, heads)):
                out = quicksum(flow[a] for a in outgoing)
                into = quicksum(flow[a] for a in incoming)
                model.add_constraint(out - into == (1 if node == root else -1 if node == t else 0))
        model.minimize(quicksum(used))
        return model

    def _decode(self, values, result):
        chosen = [e for e, (u, v) in enumerate(self.endpoints.tolist())
                  if values[f"x[{e},{u},{v}]"] + values[f"x[{e},{v},{u}]"] > 0.5]
        labels = _components(len(self.nodes), self.endpoints[chosen]) if len(self.nodes) else []
        if len({labels[t] for t in self.terminals}) <= 1:
            violations, chosen = (), self._tree(chosen)
        else:
            violations = ("The terminals are not all connected",)
        touched = sorted(set(self.endpoints[chosen].ravel().tolist()) - set(self.terminals))
        edges = [self.keys[e] for e in chosen]
        return SteinerSolution(math.fsum(self.weights[chosen]), violations, result, edges,
                               [self.nodes[i] for i in touched])

    def _tree(self, chosen):
        """Return the tree that connects the terminals within the ``chosen`` edges: a
        minimum spanning forest of them without branches ending at other nodes. With
        non-negative weights it costs no more than ``chosen``, which may also hold free cycles."""

        root = list(range(len(self.nodes)))

        def find(node):
            while root[node] != node:
                root[node] = node = root[root[node]]
            return node

        incident = {}
        for e in sorted(chosen, key=lambda e: self.weights[e]):
            u, v = self.endpoints[e].tolist()
            if find(u) != find(v):
                root[find(u)] = find(v)
                incident.setdefault(u, set()).add(e)
                incident.setdefault(v, set()).add(e)
        terminals = set(self.terminals)
        leaves = [node for node, edges in incident.items() if len(edges) == 1 and node not in terminals]
        while leaves:
            node = leaves.pop()
            if len(incident[node]) != 1:
                continue
            (e,) = incident[node]
            for end in self.endpoints[e].tolist():
                incident[end].discard(e)
                if end != node and len(incident[end]) == 1 and end not in terminals:
                    leaves.append(end)
        return sorted(set().union(*incident.values()))


class RectilinearSteinerTree(SteinerTree):
    """Shortest rectilinear tree connecting planar ``points``, solved on their Hanan grid
    (which contains an optimal tree). Edges and Steiner nodes are ``(x, y)`` points."""

    def __init__(self, points):
        points = [tuple(float(c) for c in point) for point in points]
        if any(len(point) != 2 or not all(map(math.isfinite, point)) for point in points):
            raise ValueError("points must be finite (x, y) pairs")
        xs, ys = sorted({p[0] for p in points}), sorted({p[1] for p in points})
        edges = [((x0, y), (x1, y), x1 - x0) for y in ys for x0, x1 in zip(xs, xs[1:])]
        edges += [((x, y0), (x, y1), y1 - y0) for x in xs for y0, y1 in zip(ys, ys[1:])]
        if len(set(points)) == 1:
            self.nodes, self.endpoints, self.weights = [points[0]], np.empty((0, 2), dtype=np.int64), np.empty(0)
            self.terminals = [0]
            return
        super().__init__(edges, points)


class MinimumCostFlow(Template):
    """Cheapest flow meeting node supplies over a directed network.

    Arcs carry ``weight`` (cost per unit) and optional ``capacity``, following the NetworkX
    convention; ``supplies`` maps nodes to supply (positive) or demand (negative) and must
    balance. Parallel arcs are allowed; the solution then keys flows by ``(u, v, k)``, ``k``
    numbering the arcs from ``u`` to ``v``. The LP formulation has integral optima for
    integral data; MILP enforces integral flows. The LP can use smaller flow units
    internally for tiny quantities. Decoded flows are in the supplied units.
    """

    formulations = ("LP", "MILP")

    def __init__(self, graph, supplies):
        self.nodes, self.endpoints, attributes = edge_table(graph, {"weight": 0.0, "capacity": math.inf}, directed=True)
        self.costs, self.capacities = attributes["weight"], attributes["capacity"]
        if np.isinf(self.costs).any() or (self.capacities < 0).any():
            raise ValueError("Arc weights must be finite and capacities non-negative")
        self.keys = _arc_keys(self.nodes, self.endpoints, directed=True)
        known = set(self.nodes)
        self.nodes += [node for node in supplies if node not in known]
        position = {node: index for index, node in enumerate(self.nodes)}
        self.supplies = np.zeros(len(self.nodes))
        for node, supply in supplies.items():
            self.supplies[position[node]] = finite_real(supply, f"supply of node {node!r}")
        # Exactly summed; the allowance covers only the rounding of decimal inputs (0.1 + 0.2 - 0.3),
        # not a real imbalance.
        if abs(math.fsum(self.supplies)) > 2.0 ** -50 * np.abs(self.supplies).sum():
            raise ValueError("Supplies and demands must balance (sum to zero)")
        self.units, self.arc_units = self._flow_units()

    def _flow_units(self):
        # A power-of-two unit preserves the balance exactly without large matrix
        # coefficients. Scale disconnected networks independently.
        units = np.ones(len(self.nodes))
        if np.any((self.supplies != 0) & (np.abs(self.supplies) < 2.0 ** -40)):
            components = _components(len(self.nodes), self.endpoints)
            least = np.full(components.max() + 1, np.inf)
            amounts = np.abs(self.supplies).reshape(-1, len(self.nodes)).min(
                axis=0, where=self.supplies.reshape(-1, len(self.nodes)) != 0, initial=np.inf,
            )
            np.minimum.at(least, components, amounts)
            tiny = least < 2.0 ** -40
            least[tiny] = np.ldexp(1.0, np.frexp(least[tiny])[1] - 1)
            least[~tiny] = 1.0
            units = least[components]
        return units, units[self.endpoints[:, 0]]

    def _flow_variables(self, formulation, prefix=""):
        def make(name, bound):
            upper = None if math.isinf(bound) else float(bound)
            if formulation == "MILP":
                return Integer(name, 0, None if upper is None else math.floor(upper))
            return Continuous(name, 0.0, math.inf if upper is None else upper)

        limits = self.capacities if formulation == "MILP" else self._normalized(self.capacities, self.arc_units)
        return [make(f"f[{prefix}{e}]", c) for e, c in enumerate(limits)]

    @staticmethod
    def _normalized(values, units):
        with np.errstate(over="ignore", under="ignore"):
            scaled = values / units
        if np.any(np.isfinite(values) & ~np.isfinite(scaled)):
            raise NumericalStabilityError("The network's flow quantities cannot share a representable unit")
        return scaled

    def _flow_costs(self, formulation):
        if formulation == "MILP":
            return self.costs
        costs = self.costs * self.arc_units
        if np.any((costs == 0) & (self.costs != 0)):
            raise NumericalStabilityError("An arc cost underflows in the units required for flow conservation")
        return costs

    def _build(self, formulation, penalty):
        model = Model("minimum_cost_flow")
        flow = self._flow_variables(formulation)
        self._add_balances(model, flow, self.supplies, formulation)
        model.minimize(quicksum(float(c) * f for c, f in zip(self._flow_costs(formulation), flow) if c))
        return model

    def _add_balances(self, model, flow, supplies, formulation, prefix=""):
        terms = [[] for _ in self.nodes]
        for variable, (tail, head) in zip(flow, self.endpoints.tolist()):
            terms[tail].append(variable)
            terms[head].append(-variable)
        amounts = supplies if formulation == "MILP" else self._normalized(supplies, self.units)
        for node, (supply, terms_at_node) in enumerate(zip(amounts.tolist(), terms)):
            outflow = quicksum(terms_at_node)
            label = f"balance[{prefix}{node}]"
            if formulation == "MILP" and not supply.is_integer():
                # Integral outflow cannot equal a fractional supply. Preserve that infeasibility
                # even when the supply is within the solver's tolerance of an integer.
                model.add_constraint(outflow <= math.floor(supply), label=label + "_upper")
                model.add_constraint(outflow >= math.ceil(supply), label=label + "_lower")
            else:
                scale = _balance_scale(supply) if formulation != "MILP" else 1.0
                if supply and abs(scale * supply) <= DEFAULT_FEASIBILITY_TOLERANCE:
                    raise NumericalStabilityError("A required flow is below the solver's balance tolerance")
                model.add_constraint(scale * outflow == scale * supply, label=label)

    def _decode(self, values, result):
        flow = np.array([values[f"f[{e}]"] for e in range(len(self.endpoints))])
        integral = result.problem_class == "MILP"
        if not integral:
            flow *= self.arc_units
        violations = _flow_violations(self.nodes, self.endpoints, flow, self.supplies, self.capacities, integral=integral)
        flows = {key: float(f) for key, f in zip(self.keys, flow) if f > 0}
        return FlowSolution(math.fsum(self.costs * flow), tuple(violations), result, flows)


class MulticommodityFlow(MinimumCostFlow):
    """Cheapest routing of several commodities sharing arc capacities.

    ``commodities`` lists ``(source, sink, demand)`` triples; a commodity whose source is
    its sink needs no flow.
    """

    def __init__(self, graph, commodities):
        self.commodities = [(s, t, finite_real(d, "demand", nonnegative=True)) for s, t, d in commodities]
        super().__init__(graph, {})
        known = set(self.nodes)
        self.nodes += [node for node in dict.fromkeys(v for s, t, _ in self.commodities for v in (s, t)) if node not in known]
        position = {node: index for index, node in enumerate(self.nodes)}
        self.supplies = np.zeros((len(self.commodities), len(self.nodes)))
        for k, (s, t, d) in enumerate(self.commodities):
            self.supplies[k, position[s]] += d
            self.supplies[k, position[t]] -= d
        self.units, self.arc_units = self._flow_units()

    def _build(self, formulation, penalty):
        model = Model("multicommodity_flow")
        flows = [self._flow_variables(formulation, f"{k},") for k in range(len(self.commodities))]
        for k, flow in enumerate(flows):
            self._add_balances(model, flow, self.supplies[k], formulation, f"{k},")
        limits = self.capacities if formulation == "MILP" else self._normalized(self.capacities, self.arc_units)
        for e, capacity in enumerate(limits):
            if np.isfinite(capacity) and len(flows) > 1:
                limit = math.floor(capacity) if formulation == "MILP" else float(capacity)
                scale = _balance_scale(limit) if formulation == "LP" else 1.0
                model.add_constraint(scale * quicksum(flow[e] for flow in flows) <= scale * limit,
                                     label=f"capacity[{e}]")
        costs = self._flow_costs(formulation)
        model.minimize(quicksum(float(c) * flow[e] for flow in flows for e, c in enumerate(costs) if c))
        return model

    def _decode(self, values, result):
        k_count = len(self.commodities)
        flow = np.array([[values[f"f[{k},{e}]"] for e in range(len(self.endpoints))] for k in range(k_count)])
        flow = flow.reshape(k_count, len(self.endpoints))
        integral = result.problem_class == "MILP"
        if not integral:
            flow *= self.arc_units
        violations = []
        for k in range(k_count):
            violations += _flow_violations(self.nodes, self.endpoints, flow[k], self.supplies[k], None,
                                           f"commodity {k}: ", integral=integral)
        total = [sum(map(int, arc)) for arc in flow.T] if integral else flow.sum(axis=0)
        overloaded = (e for e, (load, cap) in enumerate(zip(total, self.capacities.tolist()))
                      if load > (cap if integral else cap * (1 + _TOLERANCE)))
        violations += [f"Arc {e} carries {total[e]:g} above its capacity {self.capacities[e]:g}"
                       for e in overloaded]
        flows = {k: {key: float(f) for key, f in zip(self.keys, flow[k]) if f > 0} for k in range(k_count)}
        return FlowSolution(math.fsum((self.costs * flow).ravel()), tuple(violations), result, flows)


class NetworkDesign(Template):
    """Choose edges to build so that demands can be routed and connectivity holds.

    Edges carry ``fixed_cost`` (paid when built), ``weight`` (cost per unit of flow) and
    ``capacity``; edges are undirected unless the graph is directed. ``demands`` lists
    ``(source, sink, amount)`` flows sharing edge capacities (capacitated network design);
    ``connectivity`` lists ``(u, v, k)`` requirements of ``k`` edge-disjoint paths between
    ``u`` and ``v`` in the built network (survivable network design). Parallel edges are
    allowed; the solution then names edges and arcs ``(u, v, k)``, ``k`` numbering the edges
    between ``u`` and ``v``.
    """

    formulations = ("MILP",)

    def __init__(self, graph, *, demands=None, connectivity=None):
        self.nodes, self.endpoints, attributes = edge_table(
            graph, {"fixed_cost": 0.0, "weight": 0.0, "capacity": math.inf})
        self.directed = bool(getattr(graph, "is_directed", lambda: False)())
        self.fixed, self.costs, self.capacities = attributes["fixed_cost"], attributes["weight"], attributes["capacity"]
        if np.isinf(self.fixed).any() or np.isinf(self.costs).any() or (self.capacities < 0).any():
            raise ValueError("Edge costs must be finite and capacities non-negative")
        self.keys = _arc_keys(self.nodes, self.endpoints, directed=self.directed)
        position = {node: index for index, node in enumerate(self.nodes)}

        def pairs(items, name, integral):
            out = []
            for item in items or []:
                u, v, amount = item
                if u not in position or v not in position:
                    raise ValueError(f"{name} {item!r} must join two nodes of the graph")
                amount = finite_real(amount, name, nonnegative=True)
                if integral and amount != int(amount):
                    raise ValueError(f"{name} {item!r} must require a whole number of paths")
                out.append((position[u], position[v], amount))
            return out

        self.demands = pairs(demands, "Demand", False)
        self.connectivity = pairs(connectivity, "Connectivity requirement", True)
        least = min((d for u, v, d in self.demands if u != v and d), default=1.0)
        self.demand_unit = math.ldexp(1.0, math.frexp(least)[1] - 1) if least < 2.0 ** -40 else 1.0

    def _arcs(self):
        """Directed arcs ``(edge, tail, head)``; undirected edges give both directions."""

        arcs = []
        for e, (u, v) in enumerate(self.endpoints.tolist()):
            arcs.append((e, u, v))
            if not self.directed:
                arcs.append((e, v, u))
        return arcs

    def _arc_key(self, e, tail):
        """Name edge ``e`` traversed from ``tail``."""

        key = self.keys[e]
        if self.nodes[self.endpoints[e, 0]] == self.nodes[tail]:
            return key
        return (key[1], key[0], *key[2:])

    def _build(self, formulation, penalty):
        model = Model("network_design")
        n = len(self.nodes)
        build = [Binary(f"y[{e}]") for e in range(len(self.endpoints))]
        arcs = self._arcs()
        tails, heads = _arc_incidence(n, arcs)
        on_edges = [[] for _ in build]
        for i, (edge, _, _) in enumerate(arcs):
            on_edges[edge].append(i)
        total_demand = math.fsum(d for u, v, d in self.demands if u != v)
        signed = bool(np.any(self.costs < 0))
        unbounded_capacity = ~np.isfinite(self.capacities)
        unbounded_cycle = set()
        flow_limit = total_demand
        if signed and total_demand and unbounded_capacity.any():
            negative = np.flatnonzero(unbounded_capacity & (self.costs < 0))
            if len(negative) and not self.directed:
                unbounded_cycle.add(int(negative[0]))
            elif len(negative):
                unlimited = [(e, u, v, Fraction(float(self.costs[e]))) for e, u, v in arcs if unbounded_capacity[e]]
                distance = [Fraction()] * n
                predecessor = {}
                for _ in range(n):
                    changed = None
                    for e, u, v, weight in unlimited:
                        candidate = distance[u] + weight
                        if candidate < distance[v]:
                            distance[v] = candidate
                            predecessor[v] = (u, e)
                            changed = v
                    if changed is None:
                        break
                else:
                    node = changed
                    for _ in range(n):
                        node, _ = predecessor[node]
                    start = node
                    while True:
                        node, edge = predecessor[node]
                        unbounded_cycle.add(edge)
                        if node == start:
                            break
            if unbounded_cycle:
                # Building every edge preserves feasibility and exposes the
                # unlimited negative cycle in a continuous flow problem.
                build = [Continuous(f"y[{edge}]", 1.0, 1.0) for edge in range(len(build))]
            flow_limit = math.fsum([total_demand, *self.capacities[~unbounded_capacity]])
        unit = self.demand_unit
        cost = [float(f) * y for f, y in zip(self.fixed, build) if f]
        load = [[] for _ in build]

        def route(prefix, source, sink, amount, per_edge_bound, *, capacitated=False):
            if source == sink:
                amount = 0.0  # a node reaches itself without flow
            flow_unit = unit if capacitated else 1.0
            if capacitated and signed and amount:
                flow = [Continuous(f"f[{prefix},{i}]", 0.0,
                                   float(self.capacities[edge] if not unbounded_capacity[edge] or edge in unbounded_cycle
                                         else flow_limit) / flow_unit)
                        for i, (edge, _, _) in enumerate(arcs)]
            else:
                flow = [Continuous(f"f[{prefix},{i}]", 0.0,
                                   float(min(amount, self.capacities[edge]) if capacitated else amount) / flow_unit)
                        for i, (edge, _, _) in enumerate(arcs)]
            amount /= flow_unit
            per_edge_bound /= flow_unit
            if not math.isfinite(amount) or not math.isfinite(per_edge_bound):
                raise NumericalStabilityError("The network's demands cannot share a representable flow unit")
            scale = _balance_scale(amount)
            for node, (outgoing, incoming) in enumerate(zip(tails, heads)):
                out = quicksum(flow[a] for a in outgoing)
                into = quicksum(flow[a] for a in incoming)
                model.add_constraint(scale * (out - into) == scale * (amount if node == source else -amount if node == sink else 0.0))
            if not (capacitated and signed):
                edge_scale = _balance_scale(per_edge_bound)
                for e, indices in enumerate(on_edges):
                    on_edge = quicksum(flow[i] for i in indices)
                    model.add_constraint(edge_scale * on_edge <= (edge_scale * per_edge_bound) * build[e])
            return flow

        for k, (s, t, d) in enumerate(self.demands):
            # With nonnegative costs there is an optimum without circulation.
            flow = route(f"d{k}", s, t, d, d, capacitated=True)
            for f, (e, _, _) in zip(flow, arcs):
                load[e].append(f)
                if self.costs[e]:
                    coefficient = float(self.costs[e]) * unit
                    if not coefficient:
                        raise NumericalStabilityError("An edge cost underflows in the units required for flow conservation")
                    cost.append(coefficient * f)
        for q, (u, v, k) in enumerate(self.connectivity):
            # k units with at most one per built edge exist iff k edge-disjoint paths do.
            route(f"c{q}", u, v, k, 1.0)
        for e, capacity in enumerate(self.capacities):
            if load[e] and e not in unbounded_cycle and (signed or capacity < total_demand):
                normalized = float(capacity if math.isfinite(capacity) else flow_limit) / unit
                if not math.isfinite(normalized):
                    raise NumericalStabilityError("Edge capacities cannot share the required flow unit")
                scale = _balance_scale(normalized)
                model.add_constraint(scale * quicksum(load[e]) <= (scale * normalized) * build[e], label=f"capacity[{e}]")
        model.minimize(quicksum(cost))
        return model

    def _decode(self, values, result):
        n = len(self.nodes)
        built = np.array([values[f"y[{e}]"] > 0.5 for e in range(len(self.endpoints))], dtype=bool)
        arcs = self._arcs()
        tails = np.array([[a, b] for _, a, b in arcs], dtype=np.int64).reshape(-1, 2)
        edges = np.array([e for e, _, _ in arcs], dtype=np.int64)
        violations, flows, load = [], {}, np.zeros(len(built))
        variable_cost = []
        for k, (s, t, d) in enumerate(self.demands):
            flow = self.demand_unit * np.array([values[f"f[d{k},{i}]"] for i in range(len(arcs))])
            supply = np.zeros(n)
            supply[s] += d
            supply[t] -= d
            violations += _flow_violations(self.nodes, tails, flow, supply, None, f"demand {k}: ")
            np.add.at(load, edges, flow)
            variable_cost += (self.costs[edges] * flow).tolist()
            flows[k] = {self._arc_key(e, a): float(f) for (e, a, _), f in zip(arcs, flow) if f > 0}
        for e in np.flatnonzero(load > 0):
            if not built[e]:
                if load[e] > _TOLERANCE * self.demand_unit:
                    violations.append(f"Edge {e} carries flow but is not built")
            elif load[e] > self.capacities[e] * (1 + _TOLERANCE):
                violations.append(f"Edge {e} carries {load[e]:g} above its capacity {self.capacities[e]:g}")
        chosen = self.endpoints[built]
        for u, v, k in self.connectivity:
            if u == v:
                continue
            rows = np.concatenate((chosen[:, 0], chosen[:, 1] if not self.directed else np.empty(0, dtype=np.int64)))
            cols = np.concatenate((chosen[:, 1], chosen[:, 0] if not self.directed else np.empty(0, dtype=np.int64)))
            capacity = csr_matrix((np.ones(len(rows), dtype=np.int32), (rows, cols)), shape=(n, n))
            paths = maximum_flow(capacity, u, v).flow_value if len(rows) else 0
            if paths < k:
                violations.append(f"Nodes {self.nodes[u]!r} and {self.nodes[v]!r} have {paths} edge-disjoint paths, not {int(k)}")
        objective = math.fsum([*self.fixed[built], *variable_cost])
        edges = [self.keys[e] for e in np.flatnonzero(built)]
        return NetworkDesignSolution(objective, tuple(violations), result, flows, edges)


def _arc_keys(nodes, endpoints, *, directed):
    """Name each edge ``(u, v)``, or ``(u, v, k)`` for all edges when some are parallel."""

    pairs = [(u, v) if directed else (min(u, v), max(u, v)) for u, v in endpoints.tolist()]
    if len(set(pairs)) == len(pairs):
        return [(nodes[u], nodes[v]) for u, v in endpoints.tolist()]
    seen = {}
    keys = []
    for pair, (u, v) in zip(pairs, endpoints.tolist()):
        keys.append((nodes[u], nodes[v], seen.get(pair, 0)))
        seen[pair] = seen.get(pair, 0) + 1
    return keys


def _flow_violations(nodes, endpoints, flow, supplies, capacities, prefix="", *, integral=False):
    if integral:
        rounded = np.rint(flow)
        fractional = np.abs(flow - rounded) > _TOLERANCE
        violations = [f"{prefix}arc {e} has a nonintegral flow {flow[e]:g}"
                      for e in np.flatnonzero(fractional)]
        flow[~fractional] = rounded[~fractional]
        if not fractional.any():
            out = [0] * len(nodes)
            for (tail, head), value in zip(endpoints.tolist(), map(int, flow)):
                out[tail] += value
                out[head] -= value
        else:
            out = _net_outflow(len(nodes), endpoints, flow).tolist()
        unbalanced = (i for i, (actual, required) in enumerate(zip(out, supplies.tolist())) if actual != required)
    else:
        violations = []
        out = _net_outflow(len(nodes), endpoints, flow)
        incident = np.bincount(endpoints[:, 0], weights=np.abs(flow), minlength=len(nodes))
        incident += np.bincount(endpoints[:, 1], weights=np.abs(flow), minlength=len(nodes))
        scale = np.where(supplies != 0, np.abs(supplies), incident)
        unbalanced = np.flatnonzero(np.abs(out - supplies) > _TOLERANCE * scale)
    violations += [f"{prefix}flow at node {nodes[i]!r} is unbalanced by {out[i] - supplies[i]:g}" for i in unbalanced]
    violations += [f"{prefix}arc {e} has negative flow {flow[e]:g}"
                   for e in np.flatnonzero(flow < (0 if integral else -_TOLERANCE))]
    if capacities is not None:
        violations += [f"Arc {nodes[endpoints[e, 0]]!r} -> {nodes[endpoints[e, 1]]!r} carries {flow[e]:g} above its capacity"
                       for e in np.flatnonzero(flow > (capacities if integral else capacities * (1 + _TOLERANCE)))]
    return violations
