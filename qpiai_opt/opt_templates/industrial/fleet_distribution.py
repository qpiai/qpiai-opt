"""Freight distribution with a mixed fleet: vehicle types, multi-dimensional capacity, site
access, driver limits and outsourcing."""

from __future__ import annotations

import math
import numbers
from bisect import bisect_right
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from itertools import accumulate

import numpy as np

from ...opt_modeller import Binary, Continuous, Model, dot, quicksum
from ...opt_modeller.model import _binary_count_bound, _compact_decimal_binary_bound
from .._base import (
    Solution,
    Template,
    _add_binary_limit_carries,
    binary_budget_penalty,
    binary_energy,
    budget_exceeded,
    dyadic_penalty,
    finite_real,
    float_array,
    integer_array,
    positive_integer,
    real_array,
    squared_penalty,
)

_ORDER_FIELDS = ("quantity", "time_window", "service_time", "vehicle_types", "unserved_cost")
_TYPE_FIELDS = ("count", "capacity", "fixed_cost", "cost_per_distance", "cost_per_time", "depot", "shift",
                "max_distance", "max_duration")


@dataclass(frozen=True)
class FleetSolution(Solution):
    """``routes`` maps each used vehicle ``(type, index)`` to the order locations it serves in
    sequence; ``unserved`` lists the orders left to outsourcing. ``objective`` is the fixed,
    distance and time cost of the fleet plus the cost of unserved orders."""

    routes: dict
    unserved: list


class FleetDistributionOptimization(Template):
    """Deliver orders from depots with a mixed fleet at least cost.

    ``distances[i][j]`` is the road distance between locations (``inf`` where there is no
    road) and ``travel_times`` the driving time (default: the distances). ``orders`` maps
    each delivery location to its quantity (a number, or a mapping from dimension such as
    weight, volume or pallets to amount) or to its data: ``quantity``, ``time_window``
    ``(earliest, latest)`` for the start of service, ``service_time``, ``vehicle_types`` that
    may access the site, and ``unserved_cost``.

    ``fleet`` maps each vehicle type to its data: ``count`` (default 1), ``capacity`` (a
    number, or a mapping from dimension to limit; dimensions not listed are unlimited),
    ``fixed_cost`` per vehicle used, ``cost_per_distance`` (default 1) and ``cost_per_time``
    (driver time from departure to return), ``depot`` (default 0), ``shift`` ``(start, end)``
    of departure and latest return, ``max_distance`` per route and ``max_duration`` of a
    driver's route. Departures are chosen within the shift to avoid needless waiting.
    ``unserved_cost`` (per order, overridden by an order's own) lets orders go unserved, for
    example to a carrier; otherwise every order is delivered.
    """

    formulations = ("MILP", "QUBO")

    def __init__(self, distances, orders, fleet, *, travel_times=None, unserved_cost=None):
        matrix = float_array(distances, "distances")
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or np.isnan(matrix).any() or (matrix < 0).any():
            raise ValueError("distances must be a square matrix of non-negative numbers or inf")
        n = matrix.shape[0]
        self.allowed = np.isfinite(matrix) & ~np.eye(n, dtype=bool)
        self.distances = np.where(self.allowed, matrix, 0.0)
        times = matrix if travel_times is None else float_array(travel_times, "travel_times")
        if times.shape != (n, n) or np.isnan(times).any() or (np.where(self.allowed, times, 0.0) < 0).any() \
                or not np.isfinite(np.where(self.allowed, times, 0.0)).all():
            raise ValueError("travel_times must be a square matrix, non-negative and finite wherever there is a road")
        self.travel = np.where(self.allowed, times, 0.0)
        if not hasattr(orders, "items") or not hasattr(fleet, "items") or not fleet:
            raise ValueError("orders must map locations to orders and fleet vehicle types to their data")
        for vehicle_type, data in fleet.items():
            if not isinstance(data, Mapping):
                raise TypeError(f"fleet[{vehicle_type!r}] must be a mapping of vehicle fields")

        # Orders.
        self.customers = [_location(v, n, "order location") for v in orders]
        # An order is its quantity, or a mapping of order fields.
        entries = [value if hasattr(value, "items") and any(key in _ORDER_FIELDS for key in value) else {"quantity": value}
                   for value in orders.values()]
        for v, entry in zip(self.customers, entries):
            unknown = [key for key in entry if key not in _ORDER_FIELDS]
            if unknown:
                raise ValueError(f"Order {v} has unknown field {unknown[0]!r}; fields are {', '.join(_ORDER_FIELDS)}")
        quantities = [entry.get("quantity", 0.0) for entry in entries]
        multi = [hasattr(q, "items") for q in quantities]
        capacities = [data.get("capacity", math.inf) for data in fleet.values()]
        if any(multi) or any(hasattr(c, "items") for c in capacities):
            if not all(hasattr(q, "items") or q == 0 for q in quantities) or \
                    not all(hasattr(c, "items") or c == math.inf for c in capacities):
                raise ValueError("Give quantities and capacities either as numbers or as mappings from dimension to amount")
            self.dimensions = list(dict.fromkeys([*(d for q in quantities if hasattr(q, "items") for d in q),
                                                  *(d for c in capacities if hasattr(c, "items") for d in c)]))
            quantities = [q if hasattr(q, "items") else {} for q in quantities]
        else:
            self.dimensions = [None]
        dim = {d: i for i, d in enumerate(self.dimensions)}
        self.quantity = np.zeros((n, len(self.dimensions)))
        for v, q in zip(self.customers, quantities):
            for d, amount in (q.items() if hasattr(q, "items") else ((None, q),)):
                self.quantity[v, dim[d]] = finite_real(amount, f"quantity of order {v}", nonnegative=True)
        self.windows = np.tile([0.0, math.inf], (n, 1))
        self.service = np.zeros(n)
        self.penalty = np.full(n, math.nan)
        default = None if unserved_cost is None else finite_real(unserved_cost, "unserved_cost", nonnegative=True)
        types = list(fleet)
        self.access = {}
        for v, entry in zip(self.customers, entries):
            if "time_window" in entry:
                window = real_array(entry["time_window"], f"time_window of order {v}", ndim=1, allow_infinite=True)
                if window.shape != (2,) or not np.isfinite(window[0]) or window[0] > window[1]:
                    raise ValueError(f"time_window of order {v} must be (earliest, latest) with a finite earliest")
                self.windows[v] = window
            self.service[v] = finite_real(entry.get("service_time", 0.0), f"service_time of order {v}", nonnegative=True)
            cost = entry.get("unserved_cost", default)
            if cost is not None:
                self.penalty[v] = finite_real(cost, f"unserved_cost of order {v}", nonnegative=True)
            if "vehicle_types" in entry:
                allowed = list(entry["vehicle_types"])
                unknown = [t for t in allowed if t not in fleet]
                if unknown:
                    raise ValueError(f"Order {v} names unknown vehicle type {unknown[0]!r}")
                self.access[v] = set(allowed)

        # Vehicles, expanded from their types.
        self.vehicles, self.type_of = [], []
        rows = {key: [] for key in ("capacity", "fixed", "rate", "time_rate", "depot", "start", "end", "max_distance", "max_duration")}
        for name, data in fleet.items():
            data = data or {}
            unknown = [key for key in data if key not in _TYPE_FIELDS]
            if unknown:
                raise ValueError(f"Vehicle type {name!r} has unknown field {unknown[0]!r}; fields are {', '.join(_TYPE_FIELDS)}")
            count = positive_integer(data.get("count", 1), f"count of {name!r}", minimum=0)
            capacity = np.full(len(self.dimensions), math.inf)
            limit = data.get("capacity", math.inf)
            for d, amount in (limit.items() if hasattr(limit, "items") else ((None, limit),)):
                if amount != math.inf:
                    capacity[dim[d]] = finite_real(amount, f"capacity of {name!r}", nonnegative=True)
            depot = _location(data.get("depot", 0), n, f"depot of {name!r}")
            shift = real_array(data.get("shift", (0.0, math.inf)), f"shift of {name!r}", ndim=1, allow_infinite=True)
            if shift.shape != (2,) or not np.isfinite(shift[0]) or shift[0] > shift[1]:
                raise ValueError(f"shift of {name!r} must be (start, end) with a finite start")
            values = dict(capacity=capacity, fixed=finite_real(data.get("fixed_cost", 0.0), f"fixed_cost of {name!r}"),
                          rate=finite_real(data.get("cost_per_distance", 1.0), f"cost_per_distance of {name!r}", nonnegative=True),
                          time_rate=finite_real(data.get("cost_per_time", 0.0), f"cost_per_time of {name!r}", nonnegative=True),
                          depot=depot, start=shift[0], end=shift[1],
                          max_distance=_limit(data.get("max_distance", math.inf), f"max_distance of {name!r}"),
                          max_duration=_limit(data.get("max_duration", math.inf), f"max_duration of {name!r}"))
            for index in range(count):
                self.vehicles.append((name, index))
                self.type_of.append(types.index(name))
                for key, value in values.items():
                    rows[key].append(value)
        self.capacity = np.array(rows["capacity"]).reshape(len(self.vehicles), len(self.dimensions))
        for key in ("fixed", "rate", "time_rate", "start", "end", "max_distance", "max_duration"):
            setattr(self, key, np.array(rows[key], dtype=float))
        self.depot = np.array(rows["depot"], dtype=np.int64)
        depots = set(self.depot.tolist())
        if any(v in depots for v in self.customers) or len(set(self.customers)) != len(self.customers):
            raise ValueError("Orders need distinct locations other than the depots")
        # reach[k]: the orders vehicle k may serve (site access, and each dimension fits).
        self.reach = [[v for v in self.customers if (v not in self.access or types[self.type_of[k]] in self.access[v])
                       and (self.quantity[v] <= self.capacity[k]).all()]
                      for k in range(len(self.vehicles))]
        reachable = {v for r in self.reach for v in r}
        stranded = [v for v in self.customers if v not in reachable and np.isnan(self.penalty[v])]
        if stranded:
            raise ValueError(f"No vehicle type can access or carry order {stranded[0]}, and it cannot go unserved")
        # Earliest times alone never bind: schedules matter with deadlines, limits or time costs.
        self._has_deadlines = bool(np.isfinite(self.windows[self.customers, 1]).any() or np.isfinite(self.end).any())
        self.timed = bool(self._has_deadlines or np.isfinite(self.max_duration).any() or (self.time_rate > 0).any())

    # Evaluation -----------------------------------------------------------------------------

    def _route(self, k, route):
        """Return the cost and violations of vehicle ``k`` serving ``route``."""

        if not route:
            return 0.0, []
        name = f"Vehicle {self.vehicles[k]!r}"
        depot = self.depot[k]
        path = [depot, *route, depot]
        violations = [f"{name} cannot serve order {v}" for v in route if v not in self.reach[k]]
        violations += [f"{name} has no road {a} -> {b}" for a, b in zip(path, path[1:]) if not self.allowed[a, b]]
        for d, capacity in enumerate(self.capacity[k]):
            quantities = self.quantity[route, d]
            load = math.fsum(quantities)
            if budget_exceeded(quantities, float(capacity), load):
                violations.append(f"{name} carries {load:.17g} {self.dimensions[d] or 'units'}, above its capacity {capacity:.17g}")
        legs = [self.distances[a, b] for a, b in zip(path, path[1:])]
        length = math.fsum(legs)
        distance_limit = float(self.max_distance[k])
        if length >= distance_limit:
            excess = math.fsum([*legs, -distance_limit])
            if excess > 0:
                violations.append(f"{name} exceeds its distance limit of {distance_limit:.17g} by {excess:.17g}")
        cost = self.fixed[k] + self.rate[k] * length
        if self.timed:
            # Earliest schedule from the shift start; the departure then moves as late as the
            # windows allow, which removes waiting and so shortens the driver's time.
            origin = Fraction(float(self.start[k]))
            time, waited, slack = Fraction(), Fraction(), math.inf
            shift_end = float(self.end[k])
            if math.isfinite(shift_end):
                shift_end = Fraction(shift_end) - origin
            for a, b in zip(path, path[1:]):
                time += Fraction(float(self.travel[a, b]))
                if b == depot:
                    break
                earliest = Fraction(float(self.windows[b, 0])) - origin
                deadline = float(self.windows[b, 1])
                waited += max(earliest - time, 0)
                time = max(time, earliest)
                if math.isfinite(deadline):
                    latest = Fraction(deadline) - origin
                    if time > latest:
                        violations.append(f"{name} starts at order {b} at {float(time + origin):g}, after its window")
                    slack = min(slack, waited + latest - time)
                time += Fraction(float(self.service[b]))
            if time > shift_end:
                violations.append(f"{name} returns at {float(time + origin):g}, after its shift")
            slack = min(slack, waited + shift_end - time)
            duration = time - min(max(slack, 0), waited)
            duration_limit = float(self.max_duration[k])
            if duration > duration_limit:
                excess = float(duration - Fraction(duration_limit))
                violations.append(f"{name} exceeds its duration limit of {duration_limit:.17g} by {excess:.17g}")
            cost += self.time_rate[k] * float(duration)
        return cost, violations

    def evaluate(self, routes, result=None):
        """Return the solution for ``routes`` (one list of order locations per vehicle, in
        fleet order), with its cost and every violated requirement."""

        n = len(self.distances)
        routes = [list(route) for route in routes]  # read once: they may be iterators
        if len(routes) > len(self.vehicles):
            raise ValueError(f"routes has {len(routes)} routes for {len(self.vehicles)} vehicles")
        for route in routes:
            for v in route:
                if isinstance(v, bool) or not isinstance(v, numbers.Integral) or not 0 <= v < n:
                    raise ValueError(f"Route stop {v!r} is not a location index (0..{n - 1})")
        routes = [[int(v) for v in route] for route in routes]
        cost, violations = [], []
        visits = np.zeros(n, dtype=np.int64)
        for k, route in enumerate(routes):
            value, problems = self._route(k, route)
            cost.append(value)
            violations += problems
            np.add.at(visits, route, 1)
        unserved = []
        for v in self.customers:
            if visits[v] > 1:
                violations.append(f"Order {v} is served {visits[v]} times")
            elif visits[v] == 0:
                unserved.append(v)
                if np.isnan(self.penalty[v]):
                    violations.append(f"Order {v} is not served")
                else:
                    cost.append(self.penalty[v])
        return FleetSolution(math.fsum(cost), tuple(violations), result,
                             {self.vehicles[k]: list(r) for k, r in enumerate(routes) if r}, unserved)

    # Formulations ---------------------------------------------------------------------------

    def _build(self, formulation, penalty):
        if formulation == "QUBO":
            if self.timed or np.isfinite(self.max_distance).any():
                raise ValueError("Time windows, shifts, driver time and route-length limits need formulation='MILP'")
            return self._qubo(penalty)
        return self._milp()

    def _limits(self):
        """Return, per dimension, the largest load any route needs to carry (finite)."""

        return self.quantity[self.customers].sum(axis=0)

    def _milp(self):
        K, customers = len(self.vehicles), self.customers
        model = Model("fleet_distribution")
        arcs = {}
        for k in range(K):
            depot, reach = int(self.depot[k]), self.reach[k]
            for i in [depot, *reach]:
                for j in [*reach, depot]:
                    if i != j and self.allowed[i, j] and not (i == depot and j == depot):
                        arcs[i, j, k] = Binary(f"y[{i},{j},{k}]")
        out, into = {}, {}
        for (i, j, k), y in arcs.items():
            out.setdefault((i, k), []).append(y)
            into.setdefault((j, k), []).append(y)
        served = {(v, k): quicksum(out.get((v, k), [])) for v in customers for k in range(K)}
        dropped = {v: Binary(f"d[{v}]") for v in customers if not np.isnan(self.penalty[v])}
        for v in customers:
            model.add_constraint(quicksum(served[v, k] for k in range(K)) + dropped.get(v, 0) == 1, label=f"order[{v}]")
            for k in range(K):
                if (v, k) in out:
                    model.add_constraint(quicksum(into.get((v, k), [])) == served[v, k], label=f"flow[{v},{k}]")
        used = []
        for k in range(K):
            if (int(self.depot[k]), k) not in out:
                used.append(0)  # the vehicle can reach no order
                continue
            leaves = quicksum(out[int(self.depot[k]), k])
            model.add_constraint(leaves <= 1, label=f"depart[{k}]")
            model.add_constraint(quicksum(into.get((int(self.depot[k]), k), [])) == leaves, label=f"return[{k}]")
            used.append(leaves)
            if k and self.type_of[k] == self.type_of[k - 1] and (int(self.depot[k - 1]), k - 1) in out:
                model.add_constraint(used[k - 1] >= leaves)  # identical vehicles are used in order
        between = {}
        for (i, j, k), y in arcs.items():
            if i != self.depot[k] and j != self.depot[k]:
                between.setdefault((i, j), []).append(y)
        count = len(customers)
        order = {v: Continuous(f"u[{v}]", 1.0, float(max(count, 1))) for v in customers}
        for (i, j), ys in between.items():
            model.add_constraint(order[j] >= order[i] + 1 - count * (1 - quicksum(ys)))
        # Load per dimension accumulates along each route and stays within the vehicle's limit.
        limits = self._limits()
        for d in range(len(self.dimensions)):
            if not limits[d] or np.isinf(self.capacity[:, d]).all():
                continue
            top = float(limits[d])
            load = {v: Continuous(f"l[{v},{d}]", 0.0, top) for v in customers}
            for v in customers:
                q = float(self.quantity[v, d])
                model.add_constraint(load[v] >= q * (1 - dropped.get(v, 0)) if v in dropped else load[v] >= q)
                model.add_constraint(load[v] <= quicksum(float(min(self.capacity[k, d], top)) * served[v, k]
                                                         for k in range(K)), label=f"capacity[{v},{d}]")
            for (i, j), ys in between.items():
                q = float(self.quantity[j, d])
                model.add_constraint(load[j] >= load[i] + q - (top + q) * (1 - quicksum(ys)))
        if np.isfinite(self.max_distance).any() or np.isfinite(self.max_duration).any():
            self._route_limits(model, arcs)
        cost = [float(self.rate[k] * self.distances[i, j]) * y for (i, j, k), y in arcs.items() if self.rate[k] * self.distances[i, j]]
        cost += [float(self.fixed[k]) * used[k] for k in range(K) if self.fixed[k] and not isinstance(used[k], int)]
        cost += [float(self.penalty[v]) * d for v, d in dropped.items() if self.penalty[v]]
        if self._has_deadlines:
            cost += self._time_constraints(model, arcs, between)
        elif self.time_rate.any():
            cost.extend(
                float(self.time_rate[k]) * (float(self.travel[i, j]) * y + float(self.service[i]) * y)
                for (i, j, k), y in arcs.items() if self.time_rate[k]
            )
        model.minimize(quicksum(cost))
        return model

    def _route_limits(self, model, arcs):
        distances, durations = {}, {}
        for (i, j, k), y in arcs.items():
            if np.isfinite(self.max_distance[k]):
                distances.setdefault(k, []).append((y, Fraction(float(self.distances[i, j]))))
            if np.isfinite(self.max_duration[k]):
                # Driving and service must fit even when the route needs no waiting.
                duration = Fraction(float(self.travel[i, j])) + Fraction(float(self.service[i]))
                durations.setdefault(k, []).append((y, duration))
        for k, terms in distances.items():
            _add_route_limit(model, terms, Fraction(float(self.max_distance[k])), f"distance[{k}]")
        for k, terms in durations.items():
            _add_route_limit(model, terms, Fraction(float(self.max_duration[k])), f"drive_and_service[{k}]")

    def _time_constraints(self, model, arcs, between):
        """Service starts within windows; departures and returns within shifts and driver limits."""

        K, customers = len(self.vehicles), self.customers
        origin = min(self.windows[customers, 0].min(initial=math.inf), self.start.min(initial=math.inf))
        if not math.isfinite(origin):
            origin = 0.0
        windows, shift_start, shift_end = self.windows - origin, self.start - origin, self.end - origin
        finite = [*windows[customers, 1][np.isfinite(windows[customers, 1])], *shift_end[np.isfinite(shift_end)]]
        # No useful schedule runs past every deadline, or past an unhurried earliest schedule.
        horizon = float(max([*finite, max(windows[customers, 0].max(initial=0.0), shift_start.max(initial=0.0))
                             + (self.service[customers] + self.travel[customers].max(axis=1)).sum()
                             + self.travel.max()]))
        lowest = 0.0
        big = horizon - lowest + float(self.service.max(initial=0.0)) + float(self.travel.max(initial=0.0))
        start = {v: Continuous(f"t[{v}]", float(windows[v, 0]), float(min(windows[v, 1], horizon))) for v in customers}
        depart = [Continuous(f"a[{k}]", float(shift_start[k]), horizon) for k in range(K)]
        back = [Continuous(f"r[{k}]", float(shift_start[k]), float(min(shift_end[k], horizon))) for k in range(K)]
        cost = []
        for (i, j, k), y in arcs.items():
            depot = int(self.depot[k])
            if i == depot:
                model.add_constraint(start[j] >= depart[k] + float(self.travel[i, j]) - big * (1 - y))
            elif j == depot:
                model.add_constraint(back[k] >= start[i] + float(self.service[i])
                                     + float(self.travel[i, j]) - big * (1 - y))
        for (i, j), ys in between.items():
            model.add_constraint(start[j] >= start[i] + float(self.service[i])
                                 + float(self.travel[i, j]) - big * (1 - quicksum(ys)))
        grid = self._time_grid(origin) if np.isfinite(self.max_duration).any() else None
        for k in range(K):
            model.add_constraint(back[k] >= depart[k])
            if np.isfinite(self.max_duration[k]):
                limit = float(self.max_duration[k])
                if grid:
                    # The shortest schedule of a fixed route is determined by
                    # sums and differences of input times and lies on this grid.
                    cutoff = (Fraction(limit) // grid) * grid
                    if Fraction(float(cutoff)) == cutoff:
                        limit = float(cutoff)
                model.add_constraint(back[k] - depart[k] <= limit, label=f"duration[{k}]")
            if self.time_rate[k]:
                cost.append(float(self.time_rate[k]) * (back[k] - depart[k]))
        return cost

    def _time_grid(self, origin):
        """Return the exact lattice of time differences in the scheduling data."""

        dates = np.concatenate((self.windows[self.customers].ravel(), self.start, self.end))
        anchor = Fraction(float(origin))
        offsets = [Fraction(float(value)) - anchor for value in np.unique(dates[np.isfinite(dates)])]
        intervals = [Fraction(float(value)) for value in np.union1d(self.travel, self.service[self.customers])]
        values = offsets + intervals
        denominator = max(value.denominator for value in values)
        return Fraction(math.gcd(*(int(value * denominator) for value in values)), denominator)

    def _greedy(self):
        """Return the cost of nearest-neighbour routes (unreachable orders unserved), or ``None``."""

        left = set(self.customers)
        routes = []
        for k in range(len(self.vehicles)):
            route, load, here, depot = [], np.zeros(len(self.dimensions)), int(self.depot[k]), int(self.depot[k])
            while True:
                fits = [v for v in left if v in self.reach[k] and self.allowed[here, v]
                        and (load + self.quantity[v] <= self.capacity[k]).all()]
                if not fits:
                    break
                here = min(fits, key=lambda v: self.distances[here, v])
                route.append(here)
                load = load + self.quantity[here]
                left.discard(here)
            while route and not self.allowed[route[-1], depot]:
                left.add(route.pop())
            routes.append(route)
        solution = self.evaluate(routes)
        return None if solution.violations else solution.objective

    def _qubo(self, penalty):
        K, customers = len(self.vehicles), self.customers
        dims = [d for d in range(len(self.dimensions)) if self._limits()[d] and np.isfinite(self.capacity[:, d]).any()]
        quantity = {d: integer_array(self.quantity[:, d], "quantities (integers for the QUBO formulation)") for d in dims}
        # A vehicle never holds more orders than its tightest dimension admits.
        slots = []
        for k in range(K):
            count = len(self.reach[k])
            for d in dims:
                if np.isfinite(self.capacity[k, d]):
                    minimum_loads = list(accumulate(sorted(map(int, quantity[d][self.reach[k]]))))
                    count = min(count, bisect_right(minimum_loads, math.floor(self.capacity[k, d])))
            slots.append(count)
        keys = [(k, v, p) for k in range(K) for p in range(slots[k]) for v in [int(self.depot[k]), *self.reach[k]]]
        slot = {key: i for i, key in enumerate(keys)}
        variables = [Binary(f"x[{k},{v},{p}]") for k, v, p in keys]
        dropped = {v: len(variables) + i for i, v in enumerate(v for v in customers if not np.isnan(self.penalty[v]))}
        variables += [Binary(f"d[{v}]") for v in dropped]

        linear_index, linear_values, first, second, values, bad = [], [], [], [], [], []
        constant = 0.0
        for k in range(K):
            if not slots[k]:
                continue
            depot, last, rate = int(self.depot[k]), slots[k] - 1, self.rate[k]
            places = [depot, *self.reach[k]]
            for v in self.reach[k]:
                for p, leg in ((0, (depot, v)), (last, (v, depot))):
                    linear_index.append(slot[k, v, p])
                    linear_values.append(rate * self.distances[leg] if self.allowed[leg] else math.nan)
            for p in range(last):
                for u in places:
                    for v in places:
                        if u == v:
                            continue
                        pair = (slot[k, u, p], slot[k, v, p + 1])
                        if u == depot:
                            bad.append(pair)  # once back at the depot a vehicle stays there
                        elif not self.allowed[u, v]:
                            bad.append(pair)
                        elif rate * self.distances[u, v]:
                            first.append(pair[0]), second.append(pair[1]), values.append(rate * self.distances[u, v])
            if self.fixed[k]:
                # The fixed cost applies unless the vehicle stays at its depot from the start.
                constant += self.fixed[k]
                linear_index.append(slot[k, depot, 0])
                linear_values.append(-self.fixed[k])
        for v, i in dropped.items():
            linear_index.append(i)
            linear_values.append(self.penalty[v])

        groups, coefficients, targets = [], [], []
        for k in range(K):
            for p in range(slots[k]):
                members = [slot[k, v, p] for v in [int(self.depot[k]), *self.reach[k]]]
                groups.append(members), coefficients.append(np.ones(len(members))), targets.append(1.0)
        for v in customers:
            members = [slot[k, v, p] for k in range(K) for p in range(slots[k]) if (k, v, p) in slot]
            members += [dropped[v]] if v in dropped else []
            groups.append(members), coefficients.append(np.ones(len(members))), targets.append(1.0)
        if penalty is None:
            # A feasible plan bounds the optimum, the energy is at least its negative
            # coefficients, and every violation costs at least the weight.
            upper = self._greedy()
            if upper is None:
                legs = sum(slots) + K
                upper = legs * float((self.rate.max(initial=0.0) * self.distances).max(initial=0.0)) \
                    + math.fsum(np.maximum(self.fixed, 0.0)) + math.fsum(np.nan_to_num(self.penalty[customers]))
            lower = constant + math.fsum(np.minimum(values, 0.0)) + math.fsum(np.minimum(np.nan_to_num(linear_values), 0.0))
            penalty = dyadic_penalty(max(0, upper - lower))
        # A first or last leg without a road costs the penalty.
        linear_values = np.array(linear_values, dtype=float)
        linear_values[np.isnan(linear_values)] = penalty
        bad = np.array(bad, dtype=np.int64).reshape(-1, 2)
        energy = binary_energy(variables, (np.array(linear_index, dtype=np.int64), linear_values),
                               (np.array(first, dtype=np.int64), np.array(second, dtype=np.int64), np.array(values, dtype=float)),
                               constant)
        energy = energy + binary_energy(variables, None, (bad[:, 0], bad[:, 1], np.full(len(bad), penalty)))
        energy = energy + squared_penalty(variables, [np.array(g, dtype=np.int64) for g in groups], coefficients, targets, penalty)
        energy = energy + quicksum(binary_budget_penalty(
            [variables[slot[k, v, p]] for p in range(slots[k]) for v in self.reach[k]],
            [quantity[d][v] for p in range(slots[k]) for v in self.reach[k]],
            self.capacity[k, d], penalty, name=f"capacity,{k},{d}",
        ) for k in range(K) for d in dims if slots[k] and np.isfinite(self.capacity[k, d]))
        model = Model("fleet_distribution")
        model.minimize(energy)
        return model

    def _decode(self, values, result):
        K = len(self.vehicles)
        routes = [[] for _ in range(K)]
        if any(name.startswith("x[") for name in values):
            for name, value in values.items():
                if name.startswith("x[") and value > 0.5:
                    k, v, p = (int(part) for part in name[2:-1].split(","))
                    if v != self.depot[k]:
                        routes[k].append((p, v))
            routes = [[v for _, v in sorted(route)] for route in routes]
        else:
            successor = {}
            for name, value in values.items():
                if name.startswith("y[") and value > 0.5:
                    i, j, k = (int(part) for part in name[2:-1].split(","))
                    successor[i, k] = j
            for k in range(K):
                depot, node = int(self.depot[k]), successor.get((int(self.depot[k]), k))
                while node is not None and node != depot and len(routes[k]) <= len(self.customers):
                    routes[k].append(node)
                    node = successor.get((node, k))
        return self.evaluate(routes, result)


def _add_route_limit(model, terms, limit, label):
    """Enforce a route limit in integer units, even at sub-ULP boundaries."""

    forbidden = [x for x, weight in terms if weight > limit]
    if forbidden:
        model.add_constraint(quicksum(forbidden) == 0, label=f"{label}_excluded")
    permitted = [(x, weight) for x, weight in terms if 0 < weight <= limit]
    if not permitted:
        return
    variables, exact = zip(*permitted)
    unit = max(weight.denominator for weight in exact)
    weights = [int(weight * unit) for weight in exact]
    divisor = math.gcd(*weights)
    weights = [weight // divisor for weight in weights]
    upper = math.floor(limit * unit / divisor)
    total = sum(weights)
    if total <= upper:
        return
    if total >= 2**45:
        weights, upper = _binary_count_bound(weights, upper)
        total = sum(weights)
        if total >= 2**45:
            compact = _compact_decimal_binary_bound(exact, limit)
            if compact is not None:
                weights, upper = compact
                total = sum(weights)
    if total < 2**45:
        model.add_constraint(dot(weights, variables) <= upper, label=label)
    else:
        _add_binary_limit_carries(model, variables, weights, upper, label)


def _location(value, n, name):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or not 0 <= value < n:
        raise ValueError(f"{name} {value!r} must be a location index in 0..{n - 1}")
    return int(value)


def _limit(value, name):
    return math.inf if value == math.inf else finite_real(value, name, nonnegative=True)
