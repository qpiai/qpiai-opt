"""Security-constrained unit commitment and economic dispatch."""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from ...opt_modeller import Binary, Continuous, Model, quicksum
from .._base import Solution, Template, balance_scale, exceeds, finite_real, real_array

_TOLERANCE = 1e-6
_FIELDS = {
    "min_output": 0.0, "max_output": None, "marginal_cost": 0.0, "no_load_cost": 0.0, "startup_cost": 0.0,
    "shutdown_cost": 0.0, "ramp_up": math.inf, "ramp_down": math.inf, "startup_ramp": math.inf,
    "shutdown_ramp": math.inf, "min_up": 1, "min_down": 1, "initial_status": None, "initial_output": None,
    "bus": None,
}


@dataclass(frozen=True)
class CommitmentSolution(Solution):
    """``commitment``, ``output`` and ``startups`` give each unit's on/off status, power and
    starts per period; ``shed`` is the unserved load per period and ``flows`` the line flows
    per period (with a network). ``objective`` is the total operating cost."""

    commitment: dict
    output: dict
    startups: dict
    shed: list
    flows: dict


class UnitCommitmentOptimization(Template):
    """Schedule generating units over periods at least cost: unit commitment with economic
    dispatch, optionally network- and N-1-security-constrained.

    ``units`` maps each unit to its data: ``max_output`` (required) and ``min_output``;
    ``marginal_cost``, one price or offer blocks ``[(MW, price), ...]`` covering the output
    above the minimum with non-decreasing prices (the minimum output is priced at the first
    block's price); ``no_load_cost`` per period on, ``startup_cost`` and ``shutdown_cost``;
    ramp limits per period ``ramp_up`` and ``ramp_down``, and ``startup_ramp`` and
    ``shutdown_ramp``, the most output in the first period on and in the last period before
    shutting down; ``min_up`` and ``min_down`` periods; ``initial_status``, the periods the
    unit has been on (positive) or off (negative) before the horizon (default off long
    enough to start); ``initial_output``, the output before the horizon of a unit that was on,
    which enables its first period's ramp limit (a unit that was off produced nothing, so its
    limit always applies); and ``bus`` with a network.

    ``demand`` gives the load per period, or maps buses to their load per period.
    ``reserve`` is the spinning reserve required per period (one value or one per period),
    met by the headroom of committed units. ``shedding_cost`` allows unserved load at that
    price per MW (the value of lost load); otherwise all demand is met.

    With ``lines``, entries ``(from_bus, to_bus, reactance, limit)``, flows follow the DC
    power-flow model through the PTDF matrix (slack at ``slack_bus``, default the first bus).
    ``contingencies``, line indices or ``"all"`` for every outage that keeps the network
    connected, adds N-1 security: post-outage flows, computed with LODFs, stay within
    ``emergency_limits`` (default the normal limits).
    """

    formulations = ("MILP",)

    def __init__(self, units, demand, *, reserve=0.0, shedding_cost=None, lines=None, slack_bus=None,
                 contingencies=None, emergency_limits=None):
        if not hasattr(units, "items") or not units:
            raise ValueError("units must map each unit to its data")
        self.names = list(units)
        data = {field: [] for field in _FIELDS}
        for name in self.names:
            entry = units[name]
            unknown = [key for key in entry if key not in _FIELDS]
            if unknown:
                raise ValueError(f"Unit {name!r} has unknown field {unknown[0]!r}; fields are {', '.join(_FIELDS)}")
            if entry.get("max_output") is None:
                raise ValueError(f"Unit {name!r} needs max_output")
            for field, default in _FIELDS.items():
                data[field].append(entry.get(field, default))
        self.pmin = real_array(data["min_output"], "min_output", nonnegative=True)
        self.pmax = real_array(data["max_output"], "max_output", nonnegative=True)
        for field in ("no_load_cost", "startup_cost", "shutdown_cost"):
            setattr(self, field, real_array(data[field], field))
        for field in ("ramp_up", "ramp_down", "startup_ramp", "shutdown_ramp"):
            setattr(self, field, np.minimum(real_array(data[field], field, nonnegative=True, allow_infinite=True), self.pmax))
        for g, name in enumerate(self.names):
            if self.pmin[g] > self.pmax[g]:
                raise ValueError(f"Unit {name!r} has min_output above max_output")
            if self.startup_ramp[g] < self.pmin[g] or self.shutdown_ramp[g] < self.pmin[g]:
                raise ValueError(f"Unit {name!r} cannot start or stop: its startup and shutdown ramps must reach min_output")
        self.min_up = np.array([_periods(v, "min_up") for v in data["min_up"]])
        self.min_down = np.array([_periods(v, "min_down") for v in data["min_down"]])
        self.blocks = [_offer(name, offer, lo, hi) for name, offer, lo, hi in
                       zip(self.names, data["marginal_cost"], self.pmin, self.pmax)]
        self.initial_hours = np.array([-math.inf if v is None else finite_real(v, "initial_status")
                                       for v in data["initial_status"]])
        if (self.initial_hours == 0).any():
            raise ValueError("initial_status counts periods on (positive) or off (negative), so it cannot be 0")
        self.initial_on = self.initial_hours > 0
        self.initial_output = [(None if on else 0.0) if v is None else finite_real(v, "initial_output", nonnegative=True)
                               for v, on in zip(data["initial_output"], self.initial_on)]
        for g, p0 in enumerate(self.initial_output):
            if p0 is not None and (p0 > self.pmax[g] or (self.initial_on[g] and p0 < self.pmin[g]) or
                                   (not self.initial_on[g] and p0 > 0)):
                raise ValueError(f"Unit {self.names[g]!r} has an initial_output its initial status and limits rule out")

        if hasattr(demand, "items"):
            demand_buses = list(demand)
            loads = [real_array(demand[b], f"demand at bus {b!r}", ndim=1, nonnegative=True) for b in demand_buses]
        else:
            demand_buses, loads = [None], [real_array(demand, "demand", ndim=1, nonnegative=True)]
        self.periods = len(loads[0]) if loads else 0
        if self.periods == 0 or any(len(row) != self.periods for row in loads):
            raise ValueError("demand needs the same, positive number of periods at every bus")
        reserve = real_array(reserve, "reserve", nonnegative=True)
        if reserve.ndim > 1 or (reserve.ndim == 1 and reserve.shape != (self.periods,)):
            raise ValueError("reserve must be one value or one per period")
        self.reserve = np.broadcast_to(reserve, (self.periods,))
        self.shedding_cost = None if shedding_cost is None else finite_real(shedding_cost, "shedding_cost", nonnegative=True)
        if lines is None:
            if contingencies is not None:
                raise ValueError("contingencies need lines")
            self.buses, self.unit_bus = [None], np.zeros(len(self.names), dtype=np.int64)
            self.load = np.sum(loads, axis=0, keepdims=True)
            self.lines, self.outages = [], []
        else:
            self._network(lines, demand_buses, loads, data["bus"], slack_bus, contingencies, emergency_limits)

    def _network(self, lines, demand_buses, loads, unit_buses, slack_bus, contingencies, emergency_limits):
        if demand_buses == [None]:
            raise ValueError("With lines, demand must map buses to their load")
        lines = [tuple(line) for line in lines]
        if any(len(line) != 4 for line in lines):
            raise ValueError("Each line must be (from_bus, to_bus, reactance, limit)")
        missing = [name for name, b in zip(self.names, unit_buses) if b is None]
        if missing:
            raise ValueError(f"Unit {missing[0]!r} needs a bus")
        self.buses = list(dict.fromkeys([*demand_buses, *(b for line in lines for b in line[:2]), *unit_buses]))
        position = {b: i for i, b in enumerate(self.buses)}
        self.unit_bus = np.array([position[b] for b in unit_buses], dtype=np.int64)
        n, m = len(self.buses), len(lines)
        self.load = np.zeros((n, self.periods))
        for b, row in zip(demand_buses, loads):
            self.load[position[b]] += row
        ends = np.array([(position[a], position[b]) for a, b, *_ in lines], dtype=np.int64).reshape(-1, 2)
        reactance = real_array([line[2] for line in lines], "reactance", ndim=1)
        self.limits = real_array([line[3] for line in lines], "line limit", ndim=1, nonnegative=True, allow_infinite=True)
        if (reactance <= 0).any() or (ends[:, 0] == ends[:, 1]).any():
            raise ValueError("Lines must join two different buses with positive reactance")
        if slack_bus is not None and slack_bus not in position:
            raise ValueError(f"slack_bus {slack_bus!r} is not a bus")
        slack = position[self.buses[0] if slack_bus is None else slack_bus]
        # DC power flow: f = diag(b) A theta, with B theta = injections and theta_slack = 0.
        incidence = np.zeros((m, n))
        incidence[np.arange(m), ends[:, 0]] = 1.0
        incidence[np.arange(m), ends[:, 1]] = -1.0
        keep = np.arange(n) != slack
        neighbours = [[] for _ in range(n)]
        for index, (a, b) in enumerate(ends):
            neighbours[a].append((b, index))
            neighbours[b].append((a, index))

        def reachable(start, removed=None, target=None):
            seen, pending = {start}, [start]
            while pending and target not in seen:
                node = pending.pop()
                for other, index in neighbours[node]:
                    if index != removed and other not in seen:
                        seen.add(other)
                        pending.append(other)
            return seen

        if len(reachable(slack)) != n:
            raise ValueError("The network is not connected")

        def distribution(active):
            react = reactance[active]
            if len(react) == n - 1:
                # A tree has a unique flow satisfying conservation. Every injection
                # follows the path to the reference bus, independently of reactance.
                factors = np.zeros((m, n))
                pending, visited = [slack], {slack}
                while pending:
                    bus = pending.pop()
                    for other, edge in neighbours[bus]:
                        if not active[edge] or other in visited:
                            continue
                        factors[:, other] = factors[:, bus]
                        factors[edge, other] = 1.0 if ends[edge, 0] == other else -1.0
                        visited.add(other)
                        pending.append(other)
                return factors
            susceptance = react.min(initial=math.inf) / react
            if (susceptance == 0).any():
                raise ValueError("Line reactances span more than the supported numeric range")
            reduced_incidence = incidence[active][:, keep]
            branch = susceptance[:, None] * reduced_incidence
            reduced = reduced_incidence.T @ branch
            factors = np.zeros((m, n))
            try:
                factors[np.ix_(active, keep)] = np.linalg.solve(reduced, branch.T).T
            except np.linalg.LinAlgError as exc:
                raise ValueError("DC power flow is numerically singular for these line reactances") from exc
            if not np.isfinite(factors).all():
                raise ValueError("DC power flow has non-finite distribution factors")
            return factors

        active = np.ones(m, dtype=bool)
        self.ptdf = distribution(active)
        self.lines = lines
        self.outages = []
        if contingencies is not None:
            every = isinstance(contingencies, str) and contingencies == "all"
            for k in (range(m) if every else contingencies):
                if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or not 0 <= k < m:
                    raise ValueError(f"Contingency {k!r} is not a line index in 0..{m - 1}")
                a, b = ends[k]
                if b not in reachable(a, k, b):
                    if every:
                        continue  # a radial line's outage islands its buses: not a securable contingency
                    raise ValueError(f"The outage of line {k} splits the network")
                self.outages.append(int(k))
        self.outages = list(dict.fromkeys(self.outages))  # a repeated outage is the same requirement
        # LODF[l, c]: share of the tripped line's pre-outage flow moving onto line l.
        transfer = self.ptdf @ incidence[self.outages].T
        self.lodf = np.zeros_like(transfer)
        self.outage_ptdf = {}
        for c, k in enumerate(self.outages):
            denominator = 1.0 - transfer[k, c]
            if denominator <= 1e-7 or m == n:
                active[k] = False
                self.outage_ptdf[k] = distribution(active)
                active[k] = True
            else:
                self.lodf[:, c] = transfer[:, c] / denominator
        self.lodf[self.outages, np.arange(len(self.outages))] = -1.0
        self.emergency = self.limits if emergency_limits is None else \
            real_array(emergency_limits, "emergency_limits", ndim=1, nonnegative=True, allow_infinite=True)
        if self.emergency.shape != (m,):
            raise ValueError("emergency_limits needs one value per line")
        self.line_ends, self.reactance, self.slack = ends.tolist(), reactance, slack
        self.angle_scenarios = set()
        injection_buses = np.any(self.load != 0, axis=1)
        injection_buses[self.unit_bus[self.pmax > 0]] = True
        base_factors = self.ptdf[:, injection_buses]
        for c, k in enumerate((None, *self.outages), start=-1):
            if k is None:
                candidate = base_factors[np.isfinite(self.limits)]
            elif k in self.outage_ptdf:
                candidate = self.outage_ptdf[k][np.isfinite(self.emergency)][:, injection_buses]
            else:
                limited = np.isfinite(self.emergency)
                limited[k] = False
                candidate = base_factors[limited] + self.lodf[limited, c, None] * base_factors[k]
            magnitudes = np.abs(candidate)
            scale = np.minimum(1, magnitudes.max(axis=1, initial=0.0))
            if np.any((magnitudes > 0) & (magnitudes <= 1e-9 * scale[:, None])):
                self.angle_scenarios.add(k)

    def _build(self, formulation, penalty):
        G, T = len(self.names), self.periods
        model = Model("unit_commitment")
        u = [[Binary(f"u[{g},{t}]") for t in range(T)] for g in range(G)]
        v = [[Binary(f"v[{g},{t}]") for t in range(T)] for g in range(G)]
        w = [[Binary(f"w[{g},{t}]") for t in range(T)] for g in range(G)]
        p = [[Continuous(f"p[{g},{t}]", 0.0, float(self.pmax[g])) for t in range(T)] for g in range(G)]
        cost = []
        commitment_costs = [[Fraction() for _ in range(T)] for _ in range(G)]
        for g in range(G):
            widths, prices = self.blocks[g]
            base_cost = Fraction(float(self.no_load_cost[g])) + Fraction(float(prices[0])) * Fraction(float(self.pmin[g]))
            startup = Fraction(float(self.startup_cost[g]))
            shutdown = Fraction(float(self.shutdown_cost[g]))
            for t in range(T):
                before = u[g][t - 1] if t else int(self.initial_on[g])
                model.add_constraint(u[g][t] - before == v[g][t] - w[g][t], label=f"status[{g},{t}]")
                model.add_constraint(v[g][t] + w[g][t] <= 1)
                # Output: the minimum when on plus offer blocks, each filled only when on.
                blocks = [Continuous(f"b[{g},{t},{k}]", 0.0, float(width)) for k, width in enumerate(widths)]
                for block, width in zip(blocks, widths):
                    model.add_constraint(block <= float(width) * u[g][t])
                model.add_constraint(p[g][t] == float(self.pmin[g]) * u[g][t] + quicksum(blocks), label=f"output[{g},{t}]")
                cost += [float(price) * block for price, block in zip(prices, blocks) if price]
                # Substitute v = u - before + w only when it reduces cancellation
                # in the commitment price. Both forms use the same status equation.
                if abs(base_cost + startup) < abs(base_cost):
                    commitment_costs[g][t] += base_cost + startup
                    if t:
                        commitment_costs[g][t - 1] -= startup
                    elif self.initial_on[g]:
                        cost.append(-float(startup))
                    cost.append(float(startup + shutdown) * w[g][t])
                else:
                    commitment_costs[g][t] += base_cost
                    cost += [float(startup) * v[g][t], float(shutdown) * w[g][t]]
                self._ramps(model, g, t, u, v, w, p)
            self._min_up_down(model, g, u, v, w)
        cost += [float(value) * u[g][t] for g, row in enumerate(commitment_costs) for t, value in enumerate(row) if value]
        shed = [[Continuous(f"s[{b},{t}]", 0.0, float(self.load[b, t])) if self.shedding_cost is not None
                 and self.load[b, t] > 0 else 0 for t in range(T)] for b in range(len(self.buses))]
        for t in range(T):
            unserved = quicksum(shed[b][t] for b in range(len(self.buses)))
            demand = math.fsum(self.load[:, t])
            scale = balance_scale(demand)
            model.add_constraint(scale * (quicksum(p[g][t] for g in range(G)) + unserved) == scale * demand,
                                 label=f"balance[{t}]")
            if self.reserve[t] > 0:
                headroom = quicksum(float(self.pmax[g]) * u[g][t] - p[g][t] for g in range(G))
                model.add_constraint(headroom >= float(self.reserve[t]), label=f"reserve[{t}]")
            if self.shedding_cost:
                cost.append(self.shedding_cost * unserved)
            if self.lines:
                self._flow_limits(model, t, p, shed)
        model.minimize(quicksum(cost))
        return model

    def _ramps(self, model, g, t, u, v, w, p):
        if t == 0 and self.initial_output[g] is None:
            return
        before = p[g][t - 1] if t else float(self.initial_output[g])
        was_on = u[g][t - 1] if t else int(self.initial_on[g])
        pmax = self.pmax[g]
        if self.ramp_up[g] < pmax or self.startup_ramp[g] < pmax:
            model.add_constraint(p[g][t] - before <= float(self.ramp_up[g]) * was_on + float(self.startup_ramp[g]) * v[g][t],
                                 label=f"ramp_up[{g},{t}]")
        if self.ramp_down[g] < pmax or self.shutdown_ramp[g] < pmax:
            model.add_constraint(before - p[g][t] <= float(self.ramp_down[g]) * u[g][t] + float(self.shutdown_ramp[g]) * w[g][t],
                                 label=f"ramp_down[{g},{t}]")

    def _min_up_down(self, model, g, u, v, w):
        T, hours = self.periods, self.initial_hours[g]
        # Periods still owed by the run in progress when the horizon starts.
        owed_on = math.ceil(min(T, max(0, self.min_up[g] - hours))) if hours > 0 else 0
        owed_off = math.ceil(min(T, max(0, self.min_down[g] + hours))) if -math.inf < hours < 0 else 0
        for t in range(owed_on):
            model.add_constraint(u[g][t] == 1, label=f"initial_up[{g},{t}]")
        for t in range(owed_off):
            model.add_constraint(u[g][t] == 0, label=f"initial_down[{g},{t}]")
        for t in range(T):
            if self.min_up[g] > 1:
                model.add_constraint(quicksum(v[g][k] for k in range(max(0, t - self.min_up[g] + 1), t + 1)) <= u[g][t])
            if self.min_down[g] > 1:
                model.add_constraint(quicksum(w[g][k] for k in range(max(0, t - self.min_down[g] + 1), t + 1)) <= 1 - u[g][t])

    def _flow_limits(self, model, t, p, shed):
        generators = [[] for _ in self.buses]
        for g, bus in enumerate(self.unit_bus):
            if self.pmax[g] > 0:
                generators[bus].append(g)
        active = [b for b, members in enumerate(generators) if members or self.load[b, t]]
        injections = [quicksum(p[g][t] for g in generators[b]) + shed[b][t] - float(self.load[b, t])
                      for b in active]
        reach = [math.fsum([self.load[b, t], *(self.pmax[g] for g in generators[b])]) for b in active]

        def limits(factors, limit, label):
            factors = [float(factors[b]) for b in active]
            largest = max(map(abs, factors), default=0.0)
            if not largest:
                return
            unit = math.ldexp(1.0, math.frexp(largest)[1] - 1) if largest < 1 else 1.0
            normalized = [factor / unit for factor in factors]
            bound = float(limit) / unit
            if bound > math.nextafter(math.fsum(abs(f) * r for f, r in zip(normalized, reach)), math.inf):
                return
            flow = quicksum(f * injection for f, injection in zip(normalized, injections) if f)
            model.add_constraint(flow <= bound, label=label)
            model.add_constraint(flow >= -bound)

        def angle_flows(outage, ratings):
            # Use the original branch equations when eliminating angles would
            # produce cancellation near the solver's matrix threshold.
            scenario = "base" if outage is None else str(outage)
            angles = [0 if b == self.slack else Continuous(f"angle[{scenario},{b},{t}]", -math.inf, math.inf)
                      for b in range(len(self.buses))]
            incidence = [[] for _ in self.buses]
            for e, (tail, head) in enumerate(self.line_ends):
                if e == outage:
                    continue
                limit = float(ratings[e])
                flow = Continuous(f"line[{scenario},{e},{t}]", -limit, limit)
                model.add_constraint(angles[tail] - angles[head] == float(self.reactance[e]) * flow,
                                     label=f"dc_flow[{scenario},{e},{t}]")
                incidence[tail].append(flow)
                incidence[head].append(-flow)
            by_bus = dict(zip(active, injections))
            for b, flows in enumerate(incidence):
                if b != self.slack:
                    model.add_constraint(quicksum(flows) == by_bus.get(b, 0), label=f"dc_balance[{scenario},{b},{t}]")

        if None in self.angle_scenarios:
            angle_flows(None, self.limits)
        else:
            for line_index, limit in enumerate(self.limits):
                if np.isfinite(limit):
                    limits(self.ptdf[line_index], limit, f"flow[{line_index},{t}]")
        for c, k in enumerate(self.outages):
            if k in self.angle_scenarios:
                angle_flows(k, self.emergency)
                continue
            for line_index, limit in enumerate(self.emergency):
                # With no flow moving onto line l the post-outage flow is the base flow, and
                # the row still binds when the emergency limit is below the normal one.
                if line_index != k and np.isfinite(limit) and (k in self.outage_ptdf or self.lodf[line_index, c] != 0 or limit < self.limits[line_index]):
                    factors = (self.outage_ptdf[k][line_index] if k in self.outage_ptdf
                               else self.ptdf[line_index] + self.lodf[line_index, c] * self.ptdf[k])
                    limits(factors, limit, f"security[{line_index},{k},{t}]")

    def _decode(self, values, result):
        G, T, B = len(self.names), self.periods, len(self.buses)
        on = np.array([[values[f"u[{g},{t}]"] > 0.5 for t in range(T)] for g in range(G)], dtype=bool).reshape(G, T)
        out = np.array([[max(float(values[f"p[{g},{t}]"]), 0.0) for t in range(T)] for g in range(G)]).reshape(G, T)
        shed = np.array([[max(float(values[f"s[{b},{t}]"]), 0.0) for t in range(T)] for b in range(B)]).reshape(B, T)
        return self.evaluate(on, out, shed, result)

    def evaluate(self, on, out, shed=None, result=None):
        """Return the solution for commitment ``on`` and output ``out`` (units x periods) and
        unserved load ``shed`` (buses x periods), with its cost and every violated requirement."""

        T, G, B = self.periods, len(self.names), len(self.buses)
        on = real_array(on, "on")
        if on.shape != (G, T) or not np.isin(on, (0, 1)).all():
            raise ValueError(f"on must be a units-by-periods ({G} x {T}) matrix of True/False (or 1/0)")
        on = on == 1
        out = real_array(out, "out")
        shed = np.zeros((B, T)) if shed is None else real_array(shed, "shed")
        if out.shape != (G, T) or shed.shape != (B, T):
            raise ValueError(f"out must be units by periods ({G} x {T}) and shed buses by periods ({B} x {T})")
        # Each unit's output is compared at its own size, each bus's load at its own.
        tol, slack = _TOLERANCE * np.maximum(1.0, self.pmax), _TOLERANCE * np.maximum(1.0, self.load)
        previous = np.concatenate((self.initial_on[:, None], on[:, :-1]), axis=1)
        starts, stops = on & ~previous, ~on & previous
        violations, cost = [], []
        for g, name in enumerate(self.names):
            widths, prices = self.blocks[g]
            for t in range(T):
                if not on[g, t]:
                    if abs(out[g, t]) > tol[g]:
                        violations.append(f"Unit {name!r} produces {out[g, t]:g} while off in period {t}")
                    continue
                if not self.pmin[g] - tol[g] <= out[g, t] <= self.pmax[g] + tol[g]:
                    violations.append(f"Unit {name!r} output {out[g, t]:g} is outside its limits in period {t}")
                above = max(out[g, t] - self.pmin[g], 0.0)
                filled = np.clip(above - np.concatenate(([0.0], np.cumsum(widths)[:-1])), 0.0, widths)
                cost += [self.no_load_cost[g], prices[0] * self.pmin[g], float(prices @ filled)]
            cost += [self.startup_cost[g] * starts[g].sum(), self.shutdown_cost[g] * stops[g].sum()]
            violations += self._dynamic_violations(g, on[g], out[g], starts[g], stops[g], tol[g])
        for t in range(T):
            demand = self.load[:, t].sum()
            if abs(math.fsum([*out[:, t], *shed[:, t], *(-self.load[:, t])])) > _TOLERANCE * demand:
                violations.append(f"Supply {out[:, t].sum():g} does not meet demand {demand:g} in period {t}")
            headroom = float((self.pmax - out[:, t])[on[:, t]].sum())
            if exceeds(self.reserve[t], headroom, _TOLERANCE):
                violations.append(f"Spinning reserve {headroom:g} is below the requirement {self.reserve[t]:g} in period {t}")
        if (shed > self.load + slack).any() or (shed < -slack).any():
            violations.append("Unserved load exceeds the load")
        if self.shedding_cost is not None:
            cost.append(self.shedding_cost * float(shed.sum()))
        elif (shed > slack).any():
            violations.append("Load is shed without a shedding cost")
        flows = {}
        for t in range(T if self.lines else 0):
            injection = np.bincount(self.unit_bus, weights=out[:, t], minlength=len(self.buses)) + shed[:, t] - self.load[:, t]
            flow = self.ptdf @ injection
            flows[t] = flow.tolist()
            violations += [f"Line {line_index} carries {flow[line_index]:g} beyond its limit {self.limits[line_index]:g} in period {t}"
                           for line_index in np.flatnonzero(np.abs(flow) > self.limits + _TOLERANCE * np.maximum(1.0, self.limits))]
            for c, k in enumerate(self.outages):
                post = (self.outage_ptdf[k] @ injection if k in self.outage_ptdf
                        else flow + self.lodf[:, c] * flow[k])
                over = np.abs(post) > self.emergency + _TOLERANCE * np.maximum(1.0, self.emergency)
                over[k] = False
                violations += [f"After the outage of line {k}, line {line_index} carries {post[line_index]:g} beyond {self.emergency[line_index]:g} "
                               f"in period {t}" for line_index in np.flatnonzero(over)]
        return CommitmentSolution(math.fsum(cost), tuple(violations), result,
                                  {name: on[g].astype(int).tolist() for g, name in enumerate(self.names)},
                                  {name: out[g].tolist() for g, name in enumerate(self.names)},
                                  {name: starts[g].astype(int).tolist() for g, name in enumerate(self.names)},
                                  shed.sum(axis=0).tolist(), flows)

    def _dynamic_violations(self, g, on, out, starts, stops, tol):
        name, violations = self.names[g], []
        for t in range(self.periods):
            before = out[t - 1] if t else self.initial_output[g]
            if before is None:
                continue
            was_on = on[t - 1] if t else self.initial_on[g]
            up = self.ramp_up[g] * was_on + self.startup_ramp[g] * starts[t]
            down = self.ramp_down[g] * on[t] + self.shutdown_ramp[g] * stops[t]
            if out[t] - before > up + tol:
                violations.append(f"Unit {name!r} ramps up {out[t] - before:g} beyond its limit in period {t}")
            if before - out[t] > down + tol:
                violations.append(f"Unit {name!r} ramps down {before - out[t]:g} beyond its limit in period {t}")
        # Minimum up and down times of every run that ends within the horizon, counting the
        # periods spent on or off before it.
        state, length = bool(self.initial_on[g]), abs(self.initial_hours[g])
        for t in range(self.periods):
            if on[t] == state:
                length += 1
                continue
            limit = self.min_up[g] if state else self.min_down[g]
            if length < limit:
                violations.append(f"Unit {name!r} {'runs' if state else 'stays off'} {length:g} periods before "
                                  f"period {t}, less than its minimum {limit}")
            state, length = bool(on[t]), 1
        return violations


def _offer(name, offer, lo, hi):
    """Return ``(widths, prices)`` of a unit's output above its minimum."""

    if np.ndim(offer) == 0:
        return np.array([hi - lo]), np.array([finite_real(offer, f"marginal_cost of {name!r}")])
    table = real_array(offer, f"marginal_cost blocks of {name!r}", ndim=2)
    if table.shape[1] != 2 or (table[:, 0] < 0).any() or (np.diff(table[:, 1]) < 0).any():
        raise ValueError(f"marginal_cost blocks of {name!r} must be (MW, price) pairs with non-decreasing prices")
    if abs(table[:, 0].sum() - (hi - lo)) > _TOLERANCE * max(1.0, hi):
        raise ValueError(f"The offer blocks of {name!r} must add up to max_output - min_output = {hi - lo:g} MW")
    return table[:, 0], table[:, 1]


def _periods(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)) \
            or not float(value).is_integer() or value < 1:
        raise ValueError(f"{name} must be a whole number of periods, at least 1")
    return int(value)
