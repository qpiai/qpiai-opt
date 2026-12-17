"""Vehicle routing: capacitated, multi-depot, heterogeneous fleet, time windows,
pickup-and-delivery and electric vehicles."""

from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass
from fractions import Fraction
from itertools import accumulate

import numpy as np

from ...opt_modeller import Binary, Continuous, Model, quicksum
from .._base import (
    Solution,
    Template,
    binary_budget_penalty,
    binary_energy,
    dyadic_penalty,
    finite_real,
    float_array,
    integer_array,
    integer_limit,
    positive_integer,
    real_array,
    squared_penalty,
)

# Relative allowance for rounding in sums of the input data: it never hides a whole
# unit of data below 1e12, where a larger allowance would let real excesses pass.
_TOLERANCE = 1e-12


@dataclass(frozen=True)
class RoutingSolution(Solution):
    """``routes[k]`` lists the nodes vehicle ``k`` visits after leaving its depot and before
    returning to it; ``objective`` is travel cost plus the fixed costs of used vehicles."""

    routes: list[list[int]]


class VehicleRouting(Template):
    """Serve customers with a fleet of vehicles that start and end at their depots.

    ``distances[i][j]`` is the travel cost (``inf`` forbids the move, as does an infinite
    travel time with time windows or an infinite energy); ``demands[i]`` the
    amount delivered to node ``i`` from the depot; ``capacities[k]`` vehicle ``k``'s capacity.
    ``depots`` gives each vehicle's depot node (one node for all, by default node 0) and
    ``vehicle_costs`` a fixed cost per used vehicle.

    Time windows: ``time_windows[i] = (earliest, latest)`` service start, with
    ``service_times`` and ``travel_times`` (default: the distances). A depot's window is
    the vehicles' shift. Pickup and delivery: ``pickups_deliveries`` lists
    ``(pickup, delivery, quantity)`` requests served by one vehicle, pickup first. Electric
    vehicles: ``energy[i][j]`` is the energy a move uses, ``battery_capacity`` the battery
    (one value or one per vehicle), ``stations`` the charging nodes (each visited at most
    once; list a copy of a node for every further visit), where batteries are fully
    recharged at ``charging_rate`` time per unit of energy.
    """

    formulations = ("MILP", "QUBO")

    def __init__(self, distances, demands, capacities, *, depots=0, vehicle_costs=None,
                 time_windows=None, service_times=None, travel_times=None,
                 pickups_deliveries=None, energy=None, battery_capacity=None, stations=None,
                 charging_rate=0.0):
        matrix = float_array(distances, "distances")
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or np.isnan(matrix).any() or np.isneginf(matrix).any():
            raise ValueError("distances must be a square matrix of real numbers or inf")
        n = matrix.shape[0]
        self.allowed = np.isfinite(matrix) & ~np.eye(n, dtype=bool)
        self.distances = np.where(self.allowed, matrix, 0.0)
        self.demands = real_array(demands, "demands", ndim=1, nonnegative=True)
        self.capacities = real_array(capacities, "capacities", ndim=1, nonnegative=True)
        vehicles = len(self.capacities)
        if len(self.demands) != n or vehicles == 0:
            raise ValueError("demands needs one value per node and capacities at least one vehicle")
        depots = [depots] * vehicles if isinstance(depots, (int, np.integer)) else list(depots)
        if len(depots) != vehicles or any(isinstance(d, bool) or not (isinstance(d, (int, np.integer)) and 0 <= d < n)
                                          for d in depots):
            raise ValueError("depots must give a depot node for every vehicle")
        self.depots = [int(d) for d in depots]
        self.vehicle_costs = np.zeros(vehicles) if vehicle_costs is None else real_array(vehicle_costs, "vehicle_costs", ndim=1)
        if len(self.vehicle_costs) != vehicles:
            raise ValueError("vehicle_costs needs one value per vehicle")
        self.stations = sorted({positive_integer(s, "Each station", minimum=0) for s in (stations or [])})
        depot_set = set(self.depots)
        if any(s in depot_set or not 0 <= s < n for s in self.stations):
            raise ValueError("stations must be non-depot nodes")
        if (self.demands[list(depot_set | set(self.stations))] != 0).any():
            raise ValueError("Depots and stations cannot have demand")
        self.customers = [v for v in range(n) if v not in depot_set and v not in set(self.stations)]

        self.timed = time_windows is not None
        self.windows = np.tile([0.0, math.inf], (n, 1)) if time_windows is None else real_array(
            time_windows, "time_windows", ndim=2, allow_infinite=True)
        if self.windows.shape != (n, 2) or (self.windows[:, 0] > self.windows[:, 1]).any() or np.isinf(self.windows[:, 0]).any():
            raise ValueError("time_windows needs a finite earliest and a later latest time per node")
        self.service = np.zeros(n) if service_times is None else real_array(service_times, "service_times", ndim=1, nonnegative=True)
        if self.service.shape != (n,):
            raise ValueError("service_times needs one value per node")
        times = matrix if travel_times is None else float_array(travel_times, "travel_times")
        if (self.timed or travel_times is not None) and (
            times.shape != (n, n) or np.isnan(times).any() or (times[self.allowed] < 0).any()
        ):
            if travel_times is None:
                raise ValueError("With time windows, provide travel_times when distances contains negative travel costs")
            raise ValueError("travel_times must be a non-negative square matrix")
        self.travel = np.where(self.allowed, times, 0.0)

        node = lambda v: positive_integer(v, "Each pickup and delivery node", minimum=0)  # noqa: E731
        self.requests = [(node(p), node(d), finite_real(q, "Each pickup quantity", nonnegative=True))
                         for p, d, q in (pickups_deliveries or [])]
        served = [v for p, d, _ in self.requests for v in (p, d)]
        if any(v not in self.customers for v in served) or len(set(served)) != len(served):
            raise ValueError("pickups_deliveries must pair distinct customers with non-negative quantities")
        self.change = -self.demands.copy()
        self.pickup_change = {}
        for p, d, q in self.requests:
            self.change[p] += q
            self.change[d] -= q
            self.pickup_change.update({p: Fraction(q), d: -Fraction(q)})

        self.electric = energy is not None
        if self.electric:
            energy = real_array(energy, "energy", ndim=2, allow_infinite=True)
            if energy.shape != (n, n) or (energy[self.allowed] < 0).any():
                raise ValueError("energy must be a non-negative square matrix")
            self.energy = np.where(self.allowed, energy, 0.0)
            battery = real_array(battery_capacity, "battery_capacity", nonnegative=True)
            if battery.ndim > 1 or battery.size not in (1, vehicles):
                raise ValueError("battery_capacity needs one value or one per vehicle")
            self.battery = np.broadcast_to(battery, (vehicles,)).astype(float).copy()
        elif battery_capacity is not None or stations:
            raise ValueError("battery_capacity and stations require energy")
        self.charging_rate = finite_real(charging_rate, "charging_rate", nonnegative=True)
        # A move that takes infinite time (when time matters) or energy cannot be made.
        usable = np.isfinite(self.travel) if self.timed else np.ones((n, n), dtype=bool)
        if self.electric:
            usable &= np.isfinite(self.energy)
        self.allowed &= usable
        self.distances = np.where(self.allowed, self.distances, 0.0)
        self.travel = np.where(self.allowed, self.travel, 0.0) if self.timed else self.travel
        if self.electric:
            self.energy = np.where(self.allowed, self.energy, 0.0)

    # Domain evaluation ---------------------------------------------------------------------

    def _evaluate(self, routes):
        """Return the cost and violations of routes, simulating load, time and battery."""

        violations, cost = [], []
        visits = np.zeros(len(self.distances), dtype=np.int64)
        for k, route in enumerate(routes):
            if not route:
                continue
            depot = self.depots[k]
            path = [depot, *route, depot]
            cost.append(self.vehicle_costs[k])
            cost += [self.distances[a, b] for a, b in zip(path, path[1:])]
            violations += [f"Vehicle {k} cannot move {a} -> {b}" for a, b in zip(path, path[1:]) if not self.allowed[a, b]]
            np.add.at(visits, route, 1)
            # The vehicle leaves with the route's deliveries; each stop changes the load.
            demands = [Fraction(float(self.demands[v])) for v in route]
            load = sum(demands)
            peak = load
            for v, demand in zip(route, demands):
                load += self.pickup_change.get(v, 0) - demand
                peak = max(peak, load)
                if load < 0:
                    violations.append(f"Vehicle {k} delivers at node {v} goods it has not picked up")
            capacity = float(self.capacities[k])
            if peak > capacity:
                violations.append(f"Vehicle {k} carries {float(peak):.17g}, above its capacity {capacity:.17g}")
            position = {v: i for i, v in enumerate(route)}
            for p, d, _ in self.requests:
                if (p in position) != (d in position):
                    violations.append(f"Pickup {p} and delivery {d} are served by different vehicles")
                elif p in position and position[p] > position[d]:
                    violations.append(f"Delivery {d} comes before its pickup {p}")
            time = Fraction(float(self.windows[depot, 0])) if self.timed else None
            level = self.battery[k] if self.electric else 0.0
            for a, b in zip(path, path[1:]):
                if self.electric:
                    level -= self.energy[a, b]
                    if level < -_TOLERANCE:
                        violations.append(f"Vehicle {k} runs out of energy before node {b}")
                if time is not None:
                    time += Fraction(float(self.travel[a, b]))
                if b == depot:
                    deadline = float(self.windows[depot, 1])
                    if time is not None and math.isfinite(deadline) and time > Fraction(deadline):
                        violations.append(f"Vehicle {k} returns to depot {depot} at {float(time):g}, after its shift")
                    break
                if time is not None:
                    time = max(time, Fraction(float(self.windows[b, 0])))
                    deadline = float(self.windows[b, 1])
                    if math.isfinite(deadline) and time > Fraction(deadline):
                        violations.append(f"Vehicle {k} starts service at node {b} at {float(time):g}, after its window")
                    time += Fraction(float(self.service[b]))
                if self.electric and b in self.stations:
                    if time is not None:
                        time += Fraction(float(self.charging_rate)) * Fraction(float(max(self.battery[k] - level, 0.0)))
                    level = self.battery[k]
        for v in self.customers:
            if visits[v] != 1:
                violations.append(f"Customer {v} is visited {visits[v]} times")
        return math.fsum(cost), violations

    def _greedy_cost(self):
        """Return the cost of nearest-neighbour routes filled vehicle by vehicle, or ``None``."""

        left = set(self.customers)
        routes = []
        for k in range(len(self.capacities)):
            route, load, here = [], 0.0, self.depots[k]
            while True:
                fits = [v for v in left if self.allowed[here, v] and self.allowed[v, self.depots[k]]
                        and load + self.demands[v] <= self.capacities[k]]
                if not fits:
                    break
                here = min(fits, key=lambda v: self.distances[here, v])
                route.append(here)
                load += self.demands[here]
                left.discard(here)
            routes.append(route)
        cost, violations = self._evaluate(routes)
        return None if violations else cost

    # Formulations ---------------------------------------------------------------------------

    def _build(self, formulation, penalty):
        if formulation == "QUBO":
            if self.timed or self.requests or self.electric:
                raise ValueError(
                    "The QUBO formulation covers capacitated, multi-depot and heterogeneous-fleet "
                    "routing; use formulation='MILP' for time windows, pickup-and-delivery or "
                    "electric vehicles"
                )
            return self._qubo(penalty)
        return self._milp()

    def _milp(self):
        vehicles = len(self.capacities)
        visitable = self.customers + self.stations
        model = Model("vehicle_routing")
        arcs = {}
        for k, depot in enumerate(self.depots):
            for i in [depot, *visitable]:
                for j in [*visitable, depot]:
                    if i != j and self.allowed[i, j] and not (i == depot and j == depot):
                        arcs[i, j, k] = Binary(f"y[{i},{j},{k}]")
        out_of = {}
        into = {}
        for (i, j, k), x in arcs.items():
            out_of.setdefault((i, k), []).append(x)
            into.setdefault((j, k), []).append(x)
        served = {(v, k): quicksum(out_of.get((v, k), [])) for v in visitable for k in range(vehicles)}

        for v in visitable:
            visits = quicksum(served[v, k] for k in range(vehicles))
            model.add_constraint(visits == 1 if v in self.customers else visits <= 1, label=f"visit[{v}]")
            for k in range(vehicles):
                model.add_constraint(quicksum(into.get((v, k), [])) == served[v, k], label=f"flow[{v},{k}]")
        used = []
        for k, depot in enumerate(self.depots):
            leaves = quicksum(out_of.get((depot, k), []))
            model.add_constraint(leaves <= 1, label=f"depart[{k}]")
            model.add_constraint(quicksum(into.get((depot, k), [])) == leaves, label=f"return[{k}]")
            used.append(leaves)

        # Arcs between visitable nodes, summed over vehicles, carry the order constraints.
        between = {}
        for (i, j, k), x in arcs.items():
            if i in visitable and j in visitable:
                between.setdefault((i, j), []).append(x)
        count = len(visitable)
        order = {v: Continuous(f"u[{v}]", 1.0, float(max(count, 1))) for v in visitable}
        for (i, j), xs in between.items():
            model.add_constraint(order[j] >= order[i] + 1 - count * (1 - quicksum(xs)))
        for p, d, _ in self.requests:
            model.add_constraint(order[p] + 1 <= order[d], label=f"pickup_first[{p}]")
            for k in range(vehicles):
                model.add_constraint(served[p, k] == served[d, k], label=f"same_vehicle[{p},{k}]")

        # No load exceeds every delivery and pickup together; a larger capacity never binds.
        bound = sum(Fraction(float(d)) for d in self.demands) + sum(Fraction(q) for *_, q in self.requests)
        rounded = float(bound)
        if rounded < bound:
            rounded = math.nextafter(rounded, math.inf)
        capacities = np.minimum(self.capacities, rounded)
        capacity = {v: quicksum(float(capacities[k]) * served[v, k] for k in range(vehicles)) for v in visitable}
        q_max = float(capacities.max())
        load = {v: Continuous(f"l[{v}]", 0.0, q_max) for v in visitable}
        if not self.requests:
            # Accumulated deliveries along the route stay within the vehicle's capacity.
            for v in visitable:
                model.add_constraint(load[v] >= float(self.demands[v]))
                model.add_constraint(load[v] <= capacity[v], label=f"capacity[{v}]")
            for (i, j), xs in between.items():
                model.add_constraint(load[j] >= load[i] + float(self.demands[j]) - q_max * (1 - quicksum(xs)))
        else:
            # The load on board leaves the depot with the route's deliveries and changes at
            # every stop by pickups minus drop-offs.
            big = q_max + float(np.abs(self.change).max(initial=0.0))
            for v in visitable:
                model.add_constraint(load[v] <= capacity[v], label=f"capacity[{v}]")
            start = []
            for k, depot in enumerate(self.depots):
                initial = Continuous(f"L[{k}]", 0.0, float(capacities[k]))
                model.add_constraint(initial == quicksum(float(self.demands[v]) * served[v, k] for v in visitable))
                start.append(initial)
                for j in visitable:
                    x = arcs.get((depot, j, k))
                    if x is not None:
                        model.add_constraint(load[j] >= initial + float(self.change[j]) - big * (1 - x))
                        model.add_constraint(load[j] <= initial + float(self.change[j]) + big * (1 - x))
            for (i, j), xs in between.items():
                model.add_constraint(load[j] >= load[i] + float(self.change[j]) - big * (1 - quicksum(xs)))
                model.add_constraint(load[j] <= load[i] + float(self.change[j]) + big * (1 - quicksum(xs)))

        battery_at, arrival = {}, {}
        if self.electric:
            b_max = float(self.battery.max())
            arrival = {v: Continuous(f"b[{v}]", 0.0, b_max) for v in visitable}
            full = {s: quicksum(float(self.battery[k]) * served[s, k] for k in range(vehicles)) for s in self.stations}
            battery_at = {v: full.get(v, arrival[v]) for v in visitable}
            big = b_max + float(self.energy.max(initial=0.0))
            for (i, j, k), x in arcs.items():
                departure = float(self.battery[k]) if i == self.depots[k] else battery_at[i]
                use = float(self.energy[i, j])
                if j in visitable:
                    model.add_constraint(arrival[j] <= departure - use + big * (1 - x))
                else:
                    model.add_constraint(departure >= use - big * (1 - x))

        if self.timed:
            # Without time windows no deadline binds (the horizon outlasts every route), and a
            # move whose time is infinite is then allowed, so times are left out.
            self._time_constraints(model, arcs, visitable, arrival, served)

        travel = quicksum(float(self.distances[i, j]) * x for (i, j, _), x in arcs.items() if self.distances[i, j])
        model.minimize(travel + quicksum(float(c) * u for c, u in zip(self.vehicle_costs, used) if c))
        return model

    def _time_constraints(self, model, arcs, visitable, arrival, served):
        """Service start times respect windows, travel, service and recharging times."""

        vehicles = len(self.capacities)
        origin = float(self.windows[:, 0].min())
        windows = self.windows - origin
        finite = np.isfinite(windows[:, 1])
        horizon = float(np.where(finite, windows[:, 1], 0).max(initial=0.0))
        if not finite.all():
            # Without a deadline, no route lasts longer than every node's longest step.
            horizon += float(windows[:, 0].max() + (self.service + self.travel.max(axis=1)).sum())
            if self.electric:
                horizon += self.charging_rate * float(self.battery.max()) * len(self.stations)
        latest = {v: float(min(windows[v, 1], horizon)) for v in visitable}
        start = {v: Continuous(f"t[{v}]", float(windows[v, 0]), latest[v]) for v in visitable}
        charge_bound = self.charging_rate * float(self.battery.max()) if self.electric else 0.0
        for (i, j, k), x in arcs.items():
            depot = self.depots[k]
            if i == depot:
                departure = latest_departure = float(windows[depot, 0])
            else:
                departure = start[i] + float(self.service[i])
                latest_departure = latest[i] + float(self.service[i])
                if self.electric and i in self.stations and self.charging_rate:
                    # Recharging to a full battery takes time proportional to the energy added.
                    full = quicksum(float(self.battery[other]) * served[i, other] for other in range(vehicles))
                    departure = departure + self.charging_rate * (full - arrival[i])
                    latest_departure += charge_bound
            # Each big-M is the largest violation the constraint can have, so an unused arc
            # leaves the times free whatever their sign.
            reach = latest_departure + float(self.travel[i, j])
            if j == depot:
                if np.isfinite(windows[depot, 1]) and i != depot:
                    big = max(reach - float(windows[depot, 1]), 0.0)
                    model.add_constraint(departure + float(self.travel[i, j]) <= float(windows[depot, 1]) + big * (1 - x))
            else:
                big = max(reach - float(windows[j, 0]), 0.0)
                model.add_constraint(start[j] >= departure + float(self.travel[i, j]) - big * (1 - x))

    def _qubo(self, penalty):
        vehicles = len(self.capacities)
        customers = self.customers
        demands = integer_array(self.demands, "demands (integers for the QUBO formulation)")
        capacities = [integer_limit(capacity, demands[customers]) for capacity in self.capacities]
        # A vehicle cannot hold more customers than its capacity admits by smallest demands.
        minimum_loads = list(accumulate(sorted(map(int, demands[customers]))))
        slots = [bisect_right(minimum_loads, capacity) for capacity in capacities]
        keys = [(k, v, p) for k in range(vehicles) for p in range(slots[k]) for v in [self.depots[k], *customers]]
        slot = {key: index for index, key in enumerate(keys)}
        x = [Binary(f"x[{k},{v},{p}]") for k, v, p in keys]
        variables = list(x)

        cost_first, cost_second, cost_values, linear_index, linear_values, bad = [], [], [], [], [], []
        for k, depot in enumerate(self.depots):
            last = slots[k] - 1
            for v in customers:
                for p, leg in ((0, (depot, v)), (last, (v, depot))):
                    if slots[k] and (k, v, p) in slot:
                        if self.allowed[leg]:
                            linear_index.append(slot[k, v, p])
                            linear_values.append(self.distances[leg])
                        else:
                            linear_index.append(slot[k, v, p])
                            linear_values.append(math.nan)
            for p in range(last):
                for u in [depot, *customers]:
                    for v in [depot, *customers]:
                        if u == v and u != depot:
                            continue
                        pair = (slot[k, u, p], slot[k, v, p + 1])
                        if u == depot and v != depot:
                            bad.append(pair)  # once back at the depot a vehicle stays there
                        elif u != depot and not self.allowed[u, v]:
                            bad.append(pair)
                        elif u != v and self.distances[u, v]:
                            cost_first.append(pair[0]), cost_second.append(pair[1])
                            cost_values.append(self.distances[u, v])
            if self.vehicle_costs[k] and slots[k]:
                # A vehicle is used unless it stays at the depot from the first position.
                linear_index.append(slot[k, depot, 0])
                linear_values.append(-self.vehicle_costs[k])
        linear_values = np.asarray(linear_values, dtype=float)
        forbidden_legs = np.isnan(linear_values)
        constant = math.fsum(self.vehicle_costs[k] for k in range(vehicles) if slots[k])

        groups, coefficients, targets = [], [], []
        for k in range(vehicles):
            for p in range(slots[k]):
                members = [slot[k, v, p] for v in [self.depots[k], *customers]]
                groups.append(members), coefficients.append(np.ones(len(members))), targets.append(1.0)
        for v in customers:
            members = [slot[k, v, p] for k in range(vehicles) for p in range(slots[k])]
            groups.append(members), coefficients.append(np.ones(len(members))), targets.append(1.0)
        if penalty is None:
            # Feasible greedy routes (or every leg at its longest) bound the optimum, the
            # energy is at least its negative coefficients, violations cost the weight.
            upper = self._greedy_cost()
            if upper is None:
                legs = sum(slots) + vehicles
                upper = legs * float(self.distances[self.allowed].max(initial=0.0)) + math.fsum(np.maximum(self.vehicle_costs, 0))
            lower = constant + math.fsum(np.minimum(cost_values, 0)) + math.fsum(np.minimum(linear_values[~forbidden_legs], 0))
            penalty = dyadic_penalty(max(0, upper - lower))
        linear_values[forbidden_legs] = penalty
        bad = np.array(bad, dtype=np.int64).reshape(-1, 2)
        energy = binary_energy(variables, (np.array(linear_index, dtype=np.int64), linear_values),
                               (np.array(cost_first, dtype=np.int64), np.array(cost_second, dtype=np.int64),
                                np.asarray(cost_values, dtype=float)), constant)
        energy = energy + binary_energy(variables, None, (bad[:, 0], bad[:, 1], np.full(len(bad), penalty)))
        energy = energy + squared_penalty(variables, groups, coefficients, targets, penalty)
        energy = energy + quicksum(binary_budget_penalty(
            [x[slot[k, v, p]] for p in range(slots[k]) for v in customers],
            [demands[v] for p in range(slots[k]) for v in customers], capacities[k], penalty,
            name=f"capacity,{k}",
        ) for k in range(vehicles))
        model = Model("vehicle_routing")
        model.minimize(energy)
        return model

    def _decode(self, values, result):
        vehicles = len(self.capacities)
        routes = [[] for _ in range(vehicles)]
        if not any(name.startswith("y[") for name in values):
            for name, value in values.items():
                if name.startswith("x[") and value > 0.5:
                    k, v, p = (int(part) for part in name[2:-1].split(","))
                    if v != self.depots[k]:
                        routes[k].append((p, v))
            routes = [[v for _, v in sorted(route)] for route in routes]
        else:
            successor = {}
            for name, value in values.items():
                if name.startswith("y[") and value > 0.5:
                    i, j, k = (int(part) for part in name[2:-1].split(","))
                    successor[i, k] = j
            for k, depot in enumerate(self.depots):
                node = successor.get((depot, k))
                while node is not None and node != depot and len(routes[k]) <= len(self.distances):
                    routes[k].append(node)
                    node = successor.get((node, k))
        cost, violations = self._evaluate(routes)
        return RoutingSolution(cost, tuple(violations), result, routes)
