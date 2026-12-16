"""Strategic supply-chain network design: which facilities to open, at what capacity, and
how products flow from sources through the network to customers."""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_array
from scipy.sparse.csgraph import connected_components

from ...opt_modeller import Binary, Continuous, Model, quicksum
from ...opt_modeller.utils.exceptions import NumericalStabilityError
from .._base import (
    Solution,
    Template,
    balance_scale,
    exceeds,
    finite_real,
    flag,
    positive_integer,
    real_array,
)

_TOLERANCE = 1e-6
_FACILITY_FIELDS = ("fixed_cost", "capacity", "sizes", "handling_cost", "min_throughput", "usage", "existing")
_LANE_FIELDS = ("cost", "capacity", "fixed_cost")


@dataclass(frozen=True)
class SupplyChainSolution(Solution):
    """``facilities`` maps each open facility to its capacity, ``flows`` maps ``(origin,
    destination, product)`` to the quantity shipped and ``lanes`` lists the lanes opened at a
    fixed cost; ``unmet`` maps ``(customer, product)`` to the demand left unserved.
    ``objective`` is the total cost."""

    facilities: dict
    flows: dict
    lanes: list
    unmet: dict


class SupplyChainNetworkDesign(Template):
    """Design a multi-echelon, multi-product supply network at least total cost.

    ``lanes`` lists the transport links ``(origin, destination)`` or ``(origin, destination,
    attributes)`` with ``cost`` per unit shipped (a number, or a mapping from product to
    cost; default 0), ``capacity`` in units of all products together (default unlimited) and
    ``fixed_cost`` for using the lane (default 0; a positive value makes the lane a decision).
    ``demands`` maps each customer to its demand: a number (one product) or a mapping from
    product to quantity. ``supplies`` maps source nodes (suppliers, or plants that are also
    facilities) to the quantity they can provide: a mapping from product to quantity, or a
    number shared by all products. ``supply_costs`` gives the unit cost of supply per node (a
    number or a mapping from product to cost).

    ``facilities`` maps candidate sites (plants, warehouses, distribution centres) to their
    data: ``fixed_cost`` and ``capacity`` (throughput in units, default unlimited), or
    ``sizes``, a list of ``(capacity, fixed_cost)`` options of which at most one is built;
    ``handling_cost`` per unit of throughput; ``min_throughput`` when open; ``usage`` mapping
    products to the capacity one unit takes (default 1); and ``existing=True`` for a site that
    stays open. A closed facility neither handles flow nor provides its supply. Flow is
    conserved at every node other than sources and customers. ``min_open`` and ``max_open``
    bound the number of open facilities, ``single_sourcing`` makes every customer receive all
    its products from one incoming lane or one local supplier, and ``unmet_cost`` allows unserved demand at that
    cost per unit (otherwise all demand is met).
    """

    formulations = ("MILP",)

    def __init__(self, lanes, demands, *, supplies=None, supply_costs=None, facilities=None, min_open=None,
                 max_open=None, single_sourcing=False, unmet_cost=None):
        if not hasattr(demands, "items") or not demands:
            raise ValueError("demands must map each customer to its demand")
        multi = [hasattr(value, "items") for value in demands.values()]
        if any(multi) and not all(multi):
            raise ValueError("Give every customer's demand as a number (one product) or every one as a product mapping")
        self.multiproduct = all(multi)
        products = list(dict.fromkeys(k for v in demands.values() for k in v)) if self.multiproduct else [None]
        for source, value in (supplies or {}).items():
            if hasattr(value, "items"):
                if not self.multiproduct:
                    raise ValueError(f"Supply of {source!r} is per product, but demands are single numbers")
                products += [k for k in value if k not in products]
        self.products = products
        product = {k: i for i, k in enumerate(products)}
        P = len(products)

        # Lanes and nodes.
        items = [tuple(lane) for lane in lanes]
        if any(len(lane) not in (2, 3) or (len(lane) == 3 and not hasattr(lane[2], "get")) for lane in items):
            raise ValueError("Each lane must be (origin, destination) or (origin, destination, attributes)")
        facilities = facilities or {}
        if not hasattr(facilities, "items"):
            raise ValueError("facilities must map each site to its data")
        self.nodes = list(dict.fromkeys([*(n for lane in items for n in lane[:2]), *demands, *(supplies or {}), *facilities]))
        node = {n: i for i, n in enumerate(self.nodes)}
        N = len(self.nodes)
        self.lanes = [(node[lane[0]], node[lane[1]]) for lane in items]
        if any(a == b for a, b in self.lanes):
            raise ValueError("A lane must join two different nodes")
        L = len(self.lanes)
        self.lane_cost = np.zeros((L, P))
        self.lane_capacity = np.full(L, math.inf)
        self.lane_fixed = np.zeros(L)
        for lane_index, lane in enumerate(items):
            attributes = lane[2] if len(lane) == 3 else {}
            unknown = [key for key in attributes if key not in _LANE_FIELDS]
            if unknown:
                raise ValueError(f"Lane {lane[:2]!r} has unknown attribute {unknown[0]!r}; attributes are {', '.join(_LANE_FIELDS)}")
            self.lane_cost[lane_index] = _per_product(attributes.get("cost", 0.0), product, f"cost of lane {lane[:2]!r}")
            capacity = attributes.get("capacity", math.inf)
            if capacity != math.inf:
                capacity = finite_real(capacity, f"capacity of lane {lane[:2]!r}", nonnegative=True)
            self.lane_capacity[lane_index] = capacity
            self.lane_fixed[lane_index] = finite_real(attributes.get("fixed_cost", 0.0), f"fixed cost of lane {lane[:2]!r}", nonnegative=True)

        self.demand = np.zeros((N, P))
        for customer, value in demands.items():
            if self.multiproduct:
                for k, q in value.items():
                    self.demand[node[customer], product[k]] = finite_real(q, f"demand of {customer!r}", nonnegative=True)
            else:
                self.demand[node[customer], 0] = finite_real(value, f"demand of {customer!r}", nonnegative=True)
        # supply[i, k] per product, or shared[i] for one quantity across products.
        self.supply = np.zeros((N, P))
        self.shared = np.full(N, math.nan)
        for source, value in (supplies or {}).items():
            if hasattr(value, "items"):
                for k, q in value.items():
                    self.supply[node[source], product[k]] = finite_real(q, f"supply of {source!r}", nonnegative=True)
            else:
                q = finite_real(value, f"supply of {source!r}", nonnegative=True)
                self.supply[node[source]] = q
                if P > 1:
                    self.shared[node[source]] = q
        self.supply_cost = np.zeros((N, P))
        for source, value in (supply_costs or {}).items():
            if source not in (supplies or {}):
                raise ValueError(f"supply_costs names {source!r}, which has no supply")
            self.supply_cost[node[source]] = _per_product(value, product, f"supply cost of {source!r}")
        if (self.lane_cost < 0).any() or (self.supply_cost < 0).any():
            raise ValueError("Transport and supply costs must be non-negative")

        # Facilities: their capacity options as (capacity, fixed cost) rows.
        self.sites = [node[site] for site in facilities]
        self.options, self.handling, self.min_throughput, self.usage, self.existing = [], [], [], [], []
        for site, data in facilities.items():
            data = data or {}
            unknown = [key for key in data if key not in _FACILITY_FIELDS]
            if unknown:
                raise ValueError(f"Facility {site!r} has unknown field {unknown[0]!r}; fields are {', '.join(_FACILITY_FIELDS)}")
            if self.demand[node[site]].any():
                raise ValueError(f"Facility {site!r} has demand; model local demand as a customer with a lane from it")
            if "sizes" in data:
                if "capacity" in data or "fixed_cost" in data:
                    raise ValueError(f"Facility {site!r}: give sizes, or capacity and fixed_cost, not both")
                sizes = [tuple(size) for size in data["sizes"]]
                if not sizes or any(len(size) != 2 for size in sizes):
                    raise ValueError(f"sizes of facility {site!r} must be a non-empty list of (capacity, fixed_cost)")
            else:
                sizes = [(data.get("capacity", math.inf), data.get("fixed_cost", 0.0))]
            options = []
            for capacity, cost in sizes:
                if capacity != math.inf:
                    capacity = finite_real(capacity, f"capacity of facility {site!r}", nonnegative=True)
                options.append((capacity, finite_real(cost, f"fixed cost of facility {site!r}")))
            self.options.append(options)
            self.handling.append(finite_real(data.get("handling_cost", 0.0), f"handling cost of {site!r}", nonnegative=True))
            self.min_throughput.append(finite_real(data.get("min_throughput", 0.0), f"min_throughput of {site!r}", nonnegative=True))
            usage = data.get("usage", 1.0)
            self.usage.append(_per_product(usage, product, f"usage of facility {site!r}", default=1.0))
            if (self.usage[-1] < 0).any():
                raise ValueError(f"usage of facility {site!r} must be non-negative")
            self.existing.append(flag(data.get("existing", False), "existing"))
        self.facility = {i: f for f, i in enumerate(self.sites)}
        F = len(self.sites)
        self.min_open = 0 if min_open is None else positive_integer(min_open, "min_open", minimum=0)
        self.max_open = F if max_open is None else positive_integer(max_open, "max_open", minimum=0)
        if self.min_open > self.max_open or self.max_open < sum(self.existing):
            raise ValueError("min_open, max_open and the existing facilities contradict each other")
        self.single_sourcing = flag(single_sourcing, "single_sourcing")
        self.unmet_cost = None if unmet_cost is None else finite_real(unmet_cost, "unmet_cost", nonnegative=True)
        # With non-negative costs flow need not circulate, so no lane or node handles more
        # than the total demand: the bound used where no capacity is given (stock is never
        # shipped in circles, for example to reach a minimum throughput).
        self.bound = float(self.demand.sum())
        self.flow_unit = (math.ldexp(1.0, math.frexp(self.bound)[1] - 1)
                          if 0.0 < self.bound < 2.0 ** -20 else 1.0)
        self.product_balance_amounts = self.demand.min(axis=0, where=self.demand > 0, initial=math.inf)
        self.customers = np.flatnonzero(self.demand.sum(axis=1) > 0)
        self.cycle_lanes = []
        if any(self.min_throughput) and self.lanes:
            origins, destinations = zip(*self.lanes)
            graph = csr_array((np.ones(len(self.lanes)), (origins, destinations)), shape=(N, N))
            _, component = connected_components(graph, directed=True, connection="strong")
            self.cycle_lanes = [lane for lane, (a, b) in enumerate(self.lanes) if component[a] == component[b]]

    def _build(self, formulation, penalty):
        N, P, L = len(self.nodes), len(self.products), len(self.lanes)
        model = Model("supply_chain_network")
        unit = self.flow_unit
        bound = self.bound / unit

        def limit(amount):
            value = float(amount)
            scaled = value / unit
            if math.isfinite(value) and not math.isfinite(scaled):
                raise NumericalStabilityError("Supply-chain quantities cannot share a representable flow unit")
            return scaled

        def unit_cost(amount):
            value = float(amount)
            scaled = value * unit
            if scaled / unit != value:
                raise NumericalStabilityError("A supply-chain cost loses precision in the required flow unit")
            return scaled

        flow = [[Continuous(f"f[{lane},{k}]", 0.0, limit(self.lane_capacity[lane])) for k in range(P)]
                for lane in range(L)]
        draw = {(i, k): Continuous(f"g[{i},{k}]", 0.0, limit(self.supply[i, k]))
                for i in range(N) for k in range(P) if self.supply[i, k] > 0}
        unmet = {(i, k): Continuous(f"u[{i},{k}]", 0.0, limit(self.demand[i, k]))
                 for i in range(N) for k in range(P) if self.unmet_cost is not None and self.demand[i, k] > 0}
        size = {(f, o): Binary(f"y[{f},{o}]") for f in range(len(self.sites)) for o in range(len(self.options[f]))}
        opened = [quicksum(size[f, o] for o in range(len(self.options[f]))) for f in range(len(self.sites))]
        cost = []
        into = [[] for _ in range(N)]
        out = [[] for _ in range(N)]
        for lane_index, (a, b) in enumerate(self.lanes):
            out[a].append(lane_index)
            into[b].append(lane_index)
            cost += [unit_cost(self.lane_cost[lane_index, k]) * flow[lane_index][k]
                     for k in range(P) if self.lane_cost[lane_index, k]]
            total = quicksum(flow[lane_index])
            if self.lane_fixed[lane_index] > 0:
                z = Binary(f"z[{lane_index}]")
                cost.append(float(self.lane_fixed[lane_index]) * z)
                capacity = min(limit(self.lane_capacity[lane_index]), bound)
                scale = balance_scale(capacity)
                model.add_constraint(scale * total <= (scale * capacity) * z, label=f"lane[{lane_index}]")
            elif np.isfinite(self.lane_capacity[lane_index]):
                capacity = limit(self.lane_capacity[lane_index])
                scale = balance_scale(capacity)
                model.add_constraint(scale * total <= scale * capacity, label=f"lane[{lane_index}]")
        for i in range(N):
            for k in range(P):
                supplied = draw.get((i, k), 0)
                served = unmet.get((i, k), 0)
                demand = limit(self.demand[i, k])
                scale = balance_scale(demand or limit(self.product_balance_amounts[k]))
                incoming = quicksum(flow[lane_index][k] for lane_index in into[i]) + supplied + served
                outgoing = quicksum(flow[lane_index][k] for lane_index in out[i])
                model.add_constraint(scale * (incoming - outgoing) == scale * demand,
                                     label=f"balance[{i},{k}]")
                if (i, k) in draw:
                    cost.append(unit_cost(self.supply_cost[i, k]) * draw[i, k])
                if (i, k) in unmet:
                    cost.append(unit_cost(self.unmet_cost) * unmet[i, k])
            if not np.isnan(self.shared[i]):
                capacity = limit(self.shared[i])
                scale = balance_scale(capacity)
                model.add_constraint(scale * quicksum(draw[i, k] for k in range(P) if (i, k) in draw)
                                     <= scale * capacity, label=f"supply[{i}]")
        for f, i in enumerate(self.sites):
            model.add_constraint(opened[f] <= 1, label=f"size[{f}]")
            if self.existing[f]:
                model.add_constraint(opened[f] == 1, label=f"existing[{f}]")
            cost += [float(c) * size[f, o] for o, (_, c) in enumerate(self.options[f]) if c]
            # Throughput: everything arriving or sourced at the site, weighted by usage.
            handled = [quicksum(flow[lane_index][k] for lane_index in into[i]) + draw.get((i, k), 0) for k in range(P)]
            load = quicksum(float(self.usage[f][k]) * handled[k] for k in range(P) if self.usage[f][k])
            capacities = [limit(min(c, self.bound * self.usage[f].max(initial=0.0)))
                          for c, _ in self.options[f]]
            scale = balance_scale(min((c for c in capacities if c > 0), default=0.0))
            model.add_constraint(scale * load <= quicksum((scale * c) * size[f, o] for o, c in enumerate(capacities)),
                                 label=f"capacity[{f}]")
            # A closed site neither receives, sources nor ships anything.
            for k in range(P):
                if self.usage[f][k] == 0:
                    scale = balance_scale(bound)
                    model.add_constraint(scale * handled[k] <= (scale * bound) * opened[f], label=f"closed[{f},{k}]")
            if self.min_throughput[f] > 0:
                minimum = limit(self.min_throughput[f])
                scale = balance_scale(minimum)
                model.add_constraint(scale * load >= (scale * minimum) * opened[f], label=f"min_throughput[{f}]")
            if self.handling[f]:
                handling = unit_cost(self.handling[f])
                cost += [handling * handled[k] for k in range(P)]
        if self.min_open:
            model.add_constraint(quicksum(opened) >= self.min_open, label="min_open")
        if self.max_open < len(self.sites):
            model.add_constraint(quicksum(opened) <= self.max_open, label="max_open")
        if self.single_sourcing:
            for i in self.customers:
                chosen = {lane_index: Binary(f"s[{lane_index}]") for lane_index in into[i]}
                local = Binary(f"s_local[{i}]") if any((i, k) in draw for k in range(P)) else 0
                sources = quicksum(chosen.values()) + local
                model.add_constraint(sources <= 1, label=f"single[{i}]")
                for k in np.flatnonzero(self.demand[i]):
                    demand = limit(self.demand[i, k])
                    scale = balance_scale(demand)
                    shortfall = unmet.get((i, k), 0)
                    model.add_constraint(scale * shortfall + scale * demand * sources >= scale * demand)
                    for lane, selected in chosen.items():
                        model.add_constraint(scale * (flow[lane][k] + shortfall) >= scale * demand * selected)
                    if isinstance(local, Binary):
                        model.add_constraint(scale * (draw.get((i, k), 0) + shortfall) >= scale * demand * local)
        if self.cycle_lanes:
            sites = sorted({node for lane in self.cycle_lanes for node in self.lanes[lane]})
            rank_limit = len(sites)
            for k in range(P):
                order = {i: Continuous(f"rank[{i},{k}]", 0.0, rank_limit - 1) for i in sites}
                for lane in self.cycle_lanes:
                    a, b = self.lanes[lane]
                    used = Binary(f"ship[{lane},{k}]")
                    maximum = min(bound, limit(self.lane_capacity[lane]))
                    scale = balance_scale(maximum)
                    model.add_constraint(scale * flow[lane][k] <= (scale * maximum) * used)
                    model.add_constraint(order[b] >= order[a] + 1 - rank_limit * (1 - used))
        model.minimize(quicksum(cost))
        return model

    def _decode(self, values, result):
        N, P, L = len(self.nodes), len(self.products), len(self.lanes)
        flow = np.array([[max(float(values[f"f[{lane_index},{k}]"]), 0.0) for k in range(P)] for lane_index in range(L)]).reshape(L, P)
        draw = np.array([[max(float(values[f"g[{i},{k}]"]), 0.0) for k in range(P)] for i in range(N)]).reshape(N, P)
        flow *= self.flow_unit
        draw *= self.flow_unit
        sizes = [next((o for o in range(len(self.options[f])) if values[f"y[{f},{o}]"] > 0.5), None)
                 for f in range(len(self.sites))]
        # Indicators the solver left at 0 bound their flows by 0: what remains is round-off.
        for lane in range(L):
            if values.get(f"z[{lane}]", 1) <= 0.5:
                flow[lane] = 0.0
        for lane in self.cycle_lanes:
            for k in range(P):
                if values.get(f"ship[{lane},{k}]", 1) <= 0.5:
                    flow[lane, k] = 0.0
        for f, i in enumerate(self.sites):
            if sizes[f] is None:
                flow[[lane for lane, (_, b) in enumerate(self.lanes) if b == i]] = 0.0
                draw[i] = 0.0
        return self.evaluate(sizes, flow, draw, result)

    def evaluate(self, sizes, flow, draw, result=None):
        """Return the solution for facility size choices ``sizes`` (an option index or
        ``None`` per facility), lane flows ``flow`` (lanes x products) and source draws
        ``draw`` (nodes x products), with its cost and every violated requirement."""

        N, P = len(self.nodes), len(self.products)
        flow = real_array(flow, "flow", ndim=2)
        draw = real_array(draw, "draw", ndim=2)
        if flow.shape != (len(self.lanes), P) or draw.shape != (N, P):
            raise ValueError(f"flow needs {len(self.lanes)} lanes by {P} products and draw {N} nodes by {P} products")
        sizes = list(sizes)
        if len(sizes) != len(self.sites) or any(
            s is not None and (not isinstance(s, numbers.Integral) or isinstance(s, bool) or not 0 <= s < len(self.options[f]))
            for f, s in enumerate(sizes)
        ):
            raise ValueError("sizes needs one option index (or None) per facility")
        violations, cost = [], []
        violations += [f"Lane {self.nodes[a]!r} -> {self.nodes[b]!r} carries a negative amount"
                       for (a, b), row in zip(self.lanes, flow) if (row < 0).any()]
        violations += [f"{self.nodes[i]!r} supplies a negative amount" for i in range(N) if (draw[i] < 0).any()]
        inflow, outflow = np.zeros((N, P)), np.zeros((N, P))
        ends = np.array(self.lanes, dtype=np.int64).reshape(-1, 2)
        np.add.at(inflow, ends[:, 1], flow)
        np.add.at(outflow, ends[:, 0], flow)
        # Each node's balance summed exactly, so its sign is exact.
        terms = [[[draw[i, k], -self.demand[i, k]] for k in range(P)] for i in range(N)]
        for (a, b), row in zip(self.lanes, flow):
            for k in range(P):
                terms[b][k].append(row[k])
                terms[a][k].append(-row[k])
        unmet = np.array([[math.fsum(terms[i][k]) for k in range(P)] for i in range(N)]).reshape(N, P)
        # Quantities are compared at the scale of the goods passing where they are measured, so
        # a small requirement stays visible in a large network.
        through = np.maximum(inflow + draw, outflow + self.demand)
        tol = _TOLERANCE * np.where(self.demand > 0, self.demand, through)
        name = self.nodes.__getitem__
        for i in range(N):
            for k in range(P):
                excess = unmet[i, k]
                short = self.demand[i, k] if self.unmet_cost is not None else 0.0
                if excess > tol[i, k] or excess < -short - tol[i, k]:
                    violations.append(f"Product {self.products[k]!r} is not balanced at {name(i)!r} ({excess:+g})")
            if not np.isnan(self.shared[i]) and exceeds(draw[i].sum(), self.shared[i], _TOLERANCE):
                violations.append(f"{name(i)!r} supplies {draw[i].sum():g}, more than its {self.shared[i]:g}")
        if exceeds(draw, self.supply, _TOLERANCE).any():
            violations.append("A source supplies more than it has")
        unmet = np.clip(-unmet, 0.0, None)
        cost += [float((self.lane_cost * flow).sum()), float((self.supply_cost * draw).sum())]
        used = (flow > 0).any(axis=1)  # however little it carries, a used lane takes its fixed cost
        lanes = [(name(a), name(b)) for lane_index, (a, b) in enumerate(self.lanes) if used[lane_index] and self.lane_fixed[lane_index] > 0]
        cost.append(float(self.lane_fixed[used].sum()))
        violations += [f"Lane {name(a)!r} -> {name(b)!r} carries {flow[lane_index].sum():g} beyond its capacity"
                       for lane_index, (a, b) in enumerate(self.lanes) if exceeds(flow[lane_index].sum(), self.lane_capacity[lane_index], _TOLERANCE)]
        facilities = {}
        for f, i in enumerate(self.sites):
            handled = inflow[i] + draw[i]
            load = float(self.usage[f] @ handled)
            if sizes[f] is None:
                if self.existing[f]:
                    violations.append(f"Existing facility {name(i)!r} is closed")
                if (handled > 0).any():
                    violations.append(f"Closed facility {name(i)!r} handles {handled.sum():g}")
                continue
            capacity, fixed = self.options[f][sizes[f]]
            facilities[name(i)] = capacity
            cost += [fixed, self.handling[f] * float(handled.sum())]
            if exceeds(load, capacity, _TOLERANCE):
                violations.append(f"Facility {name(i)!r} handles {load:g}, beyond its capacity {capacity:g}")
            if exceeds(self.min_throughput[f], load, _TOLERANCE):
                violations.append(f"Facility {name(i)!r} handles {load:g}, below its minimum {self.min_throughput[f]:g}")
        if not self.min_open <= len(facilities) <= self.max_open:
            violations.append(f"{len(facilities)} facilities are open, outside {self.min_open}..{self.max_open}")
        if self.single_sourcing:
            incoming = [[] for _ in range(N)]
            for lane, (_, customer) in enumerate(self.lanes):
                incoming[customer].append(flow[lane])
            for i in self.customers:
                served = self.demand[i] - unmet[i]
                if not any(np.all(source >= served * (1 - _TOLERANCE)) for source in (*incoming[i], draw[i])):
                    violations.append(f"Customer {name(i)!r} cannot be served from a single source")
        if self.cycle_lanes:
            for k in range(P):
                active = [self.lanes[lane] for lane in self.cycle_lanes if flow[lane, k] > 0]
                if active:
                    origins, destinations = zip(*active)
                    graph = csr_array((np.ones(len(active)), (origins, destinations)), shape=(N, N))
                    _, component = connected_components(graph, directed=True, connection="strong")
                    if any(component[a] == component[b] for a, b in active):
                        violations.append(f"Product {self.products[k]!r} circulates on a shipment cycle")
        if self.unmet_cost is not None:
            cost.append(self.unmet_cost * float(unmet.sum()))
        # Parallel lanes between the same nodes report their total shipment.
        shipped = {}
        for lane, (a, b) in enumerate(self.lanes):
            for k in np.flatnonzero(flow[lane] > 0):
                shipped.setdefault((name(a), name(b), self.products[k]), []).append(flow[lane, k])
        flows = {key: math.fsum(parts) for key, parts in shipped.items()}
        if not self.multiproduct:
            flows = {(a, b): q for (a, b, _), q in flows.items()}
        shortfall = {(name(i), self.products[k]) if self.multiproduct else name(i): float(unmet[i, k])
                     for i in range(N) for k in range(P) if unmet[i, k] > tol[i, k]}
        return SupplyChainSolution(math.fsum(cost), tuple(violations), result, facilities, flows, lanes, shortfall)


def _per_product(value, product, name, default=0.0):
    """Return a per-product array from one number or a product mapping."""

    if hasattr(value, "items"):
        unknown = [k for k in value if k not in product]
        if unknown:
            raise ValueError(f"{name} names unknown product {unknown[0]!r}")
        array = np.full(len(product), float(default))
        for k, v in value.items():
            array[product[k]] = finite_real(v, name)
        return array
    return np.full(len(product), finite_real(value, name))
