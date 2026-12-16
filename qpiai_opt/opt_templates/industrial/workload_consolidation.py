"""Consolidation of virtual machines, containers and jobs onto physical hosts."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..._numeric import is_finite_real
from ...opt_modeller import Binary, Model, quicksum
from .._base import (
    Solution,
    Template,
    binary_budget_penalty,
    binary_energy,
    budget_exceeded,
    dyadic_penalty,
    finite_real,
    flag,
    integer_array,
    positive_integer,
    slack_weights,
    squared_penalty,
)

_WORKLOAD_FIELDS = ("demand", "host", "migration_cost", "hosts")
_HOST_FIELDS = ("capacity", "active_cost", "unit_costs", "max_utilization", "domain", "always_on")


@dataclass(frozen=True)
class ConsolidationSolution(Solution):
    """``placement`` maps each workload to its host, ``active`` lists the hosts in use,
    ``migrations`` the workloads moved off their current host and ``utilization`` each active
    host's used share of every resource. ``objective`` is the power and migration cost."""

    placement: dict
    active: list
    migrations: list
    utilization: dict


class ComputeWorkloadConsolidation(Template):
    """Place workloads (virtual machines, containers, jobs) on hosts at least power and
    migration cost.

    ``workloads`` maps each workload to its demand (a number, or a mapping from resource such
    as CPU, memory, disk or bandwidth to amount) or to its data: ``demand``, its current
    ``host``, the ``migration_cost`` of moving it (default 0) and the ``hosts`` it may run on.
    ``hosts`` maps each host to its ``capacity`` (a number or resource mapping; resources not
    listed are unlimited) or to its data: ``capacity``, ``active_cost`` of keeping it powered
    (idle power), ``unit_costs`` per unit of resource used (dynamic power; a number or resource mapping),
    ``max_utilization`` (the usable share of capacity, default 1, to keep headroom),
    ``domain`` (fault domain such as a rack or zone) and ``always_on``.

    ``affinity`` lists groups of workloads that share a host, ``anti_affinity`` groups whose
    members run on different hosts and ``spread`` groups whose members run in different
    fault domains. ``max_migrations`` limits how many workloads move.
    """

    formulations = ("MILP", "QUBO")

    def __init__(self, workloads, hosts, *, affinity=None, anti_affinity=None, spread=None, max_migrations=None):
        if not hasattr(workloads, "items") or not hasattr(hosts, "items") or not hosts:
            raise ValueError("workloads and hosts must map names to their data")
        self.workloads, self.hosts = list(workloads), list(hosts)
        host = {h: i for i, h in enumerate(self.hosts)}
        work = [_entry(value, _WORKLOAD_FIELDS, "demand", f"Workload {w!r}") for w, value in workloads.items()]
        data = [_entry(value, _HOST_FIELDS, "capacity", f"Host {h!r}") for h, value in hosts.items()]
        demands = [entry.get("demand", 0.0) for entry in work]
        capacities = [entry.get("capacity", math.inf) for entry in data]
        if any(hasattr(v, "items") for v in [*demands, *capacities]):
            if not all(hasattr(v, "items") or v == 0 for v in demands) or not all(hasattr(v, "items") or v == math.inf for v in capacities):
                raise ValueError("Give demands and capacities either as numbers or as mappings from resource to amount")
            self.resources = list(dict.fromkeys(r for v in [*demands, *capacities] if hasattr(v, "items") for r in v))
        else:
            self.resources = [None]
        resource = {r: i for i, r in enumerate(self.resources)}
        W, H, R = len(self.workloads), len(self.hosts), len(self.resources)

        def vector(value, default, name):
            array = np.full(R, default)
            # A single number applies to every resource.
            for r, amount in (value.items() if hasattr(value, "items") else ((r, value) for r in self.resources)):
                if r not in resource:
                    raise ValueError(f"{name} names unknown resource {r!r}")
                if amount == math.inf and default == math.inf:
                    continue  # an unlimited capacity
                array[resource[r]] = finite_real(amount, name, nonnegative=True)
            return array

        self.demand = np.array([vector(d, 0.0, f"demand of {w!r}") for w, d in zip(self.workloads, demands)]).reshape(W, R)
        self.capacity = np.array([vector(c, math.inf, f"capacity of {h!r}") for h, c in zip(self.hosts, capacities)]).reshape(H, R)
        self.utilization = np.array([finite_real(e.get("max_utilization", 1.0), "max_utilization", nonnegative=True) for e in data])
        if (self.utilization > 1).any():
            raise ValueError("max_utilization is a share of capacity, at most 1")
        self.usable = self.capacity * self.utilization[:, None]
        self.usable[np.isinf(self.capacity)] = math.inf
        self.active_cost = np.array([finite_real(e.get("active_cost", 0.0), "active_cost") for e in data])
        self.unit_costs = np.array([vector(e.get("unit_costs", 0.0), 0.0, f"unit_costs of {h!r}")
                                    for h, e in zip(self.hosts, data)]).reshape(H, R)
        self.always_on = np.array([flag(e.get("always_on", False), "always_on") for e in data], dtype=bool)
        self.domain = [e.get("domain", h) for h, e in zip(self.hosts, data)]

        self.current = np.full(W, -1, dtype=np.int64)
        self.migration = np.zeros(W)
        self.allowed = np.ones((W, H), dtype=bool)
        for w, (name, entry) in enumerate(zip(self.workloads, work)):
            if entry.get("host") is not None:
                if entry["host"] not in host:
                    raise ValueError(f"Workload {name!r} runs on unknown host {entry['host']!r}")
                self.current[w] = host[entry["host"]]
            self.migration[w] = finite_real(entry.get("migration_cost", 0.0), f"migration_cost of {name!r}", nonnegative=True)
            if "hosts" in entry:
                permitted = list(entry["hosts"])
                unknown = [h for h in permitted if h not in host]
                if unknown:
                    raise ValueError(f"Workload {name!r} names unknown host {unknown[0]!r}")
                self.allowed[w] = False
                self.allowed[w, [host[h] for h in permitted]] = True
        self.allowed &= (self.demand[:, None, :] <= self.usable[None, :, :]).all(axis=2)
        homeless = [self.workloads[w] for w in np.flatnonzero(~self.allowed.any(axis=1))]
        if homeless:
            raise ValueError(f"Workload {homeless[0]!r} fits no host it may run on")
        # Cost of running workload w on host h: dynamic power plus migration when moved.
        self.cost = self.demand @ self.unit_costs.T
        self.cost += np.where(np.arange(H)[None, :] == self.current[:, None], 0.0,
                              np.where(self.current[:, None] >= 0, self.migration[:, None], 0.0))

        work_index = {w: i for i, w in enumerate(self.workloads)}

        def groups(value, name):
            out = []
            for group in value or []:
                members = list(dict.fromkeys(group))
                unknown = [w for w in members if w not in work_index]
                if unknown:
                    raise ValueError(f"{name} group names unknown workload {unknown[0]!r}")
                if len(members) > 1:
                    out.append([work_index[w] for w in members])
            return out

        self.affinity = groups(affinity, "affinity")
        self.anti_affinity = groups(anti_affinity, "anti_affinity")
        self.spread = groups(spread, "spread")
        self.max_migrations = None if max_migrations is None else positive_integer(max_migrations, "max_migrations", minimum=0)
        self.domains = list(dict.fromkeys(self.domain))
        self.in_domain = np.array([self.domains.index(d) for d in self.domain])

    # Evaluation -----------------------------------------------------------------------------

    def evaluate(self, placement, powered=(), result=None):
        """Return the solution for ``placement`` (a host index per workload, ``-1`` for none)
        and hosts ``powered`` on without workloads, with its cost and every violated
        requirement."""

        W, H = len(self.workloads), len(self.hosts)

        def host(value, what, low):
            if isinstance(value, bool) or not is_finite_real(value) or value != int(value) or not low <= value < H:
                raise ValueError(f"{what} {value!r} is not a host index" + (" (or -1 for none)" if low < 0 else ""))
            return int(value)

        placement = list(placement)
        if len(placement) != W:
            raise ValueError(f"placement needs one host index per workload ({W})")
        placement = np.array([host(v, "Placement", -1) for v in placement], dtype=np.int64)
        powered = [host(v, "Powered host", 0) for v in powered]
        violations = [f"Workload {self.workloads[w]!r} has no host" for w in np.flatnonzero(placement < 0)]
        placed = placement >= 0
        violations += [f"Workload {self.workloads[w]!r} may not run on host {self.hosts[placement[w]]!r}"
                       for w in np.flatnonzero(placed) if not self.allowed[w, placement[w]]]
        load = np.zeros_like(self.capacity)
        active = np.zeros(H, dtype=bool)
        active[placement[placed]] = True
        active |= self.always_on
        active[powered] = True
        for h in range(H):
            members = np.flatnonzero(placement == h)
            for r, capacity in enumerate(self.usable[h]):
                demands = self.demand[members, r]
                load[h, r] = math.fsum(demands)
                if budget_exceeded(demands, float(capacity), load[h, r]):
                    violations.append(f"Host {self.hosts[h]!r} uses {load[h, r]:.17g} "
                                      f"{self.resources[r] or 'units'}, beyond {capacity:.17g}")
        for members in self.affinity:
            if len({int(placement[w]) for w in members}) > 1:
                violations.append(f"Affine workloads {[self.workloads[w] for w in members]!r} run on different hosts")
        for members in self.anti_affinity:
            hosts = [int(placement[w]) for w in members if placement[w] >= 0]
            if len(set(hosts)) < len(hosts):
                violations.append(f"Anti-affine workloads {[self.workloads[w] for w in members]!r} share a host")
        for members in self.spread:
            domains = [int(self.in_domain[placement[w]]) for w in members if placement[w] >= 0]
            if len(set(domains)) < len(domains):
                violations.append(f"Spread workloads {[self.workloads[w] for w in members]!r} share a fault domain")
        moved = [w for w in range(W) if self.current[w] >= 0 and placed[w] and placement[w] != self.current[w]]
        if self.max_migrations is not None and len(moved) > self.max_migrations:
            violations.append(f"{len(moved)} workloads move, more than {self.max_migrations}")
        cost = math.fsum([*self.active_cost[active], *(self.cost[w, placement[w]] for w in np.flatnonzero(placed))])
        with np.errstate(divide="ignore", invalid="ignore"):
            share = np.where(np.isfinite(self.capacity) & (self.capacity > 0), load / self.capacity, 0.0)
        utilization = {self.hosts[h]: dict(zip(self.resources, share[h].tolist())) if self.resources != [None] else float(share[h, 0])
                       for h in np.flatnonzero(active)}
        return ConsolidationSolution(cost, tuple(violations), result,
                                     {self.workloads[w]: self.hosts[placement[w]] for w in np.flatnonzero(placed)},
                                     [self.hosts[h] for h in np.flatnonzero(active)],
                                     [self.workloads[w] for w in moved], utilization)

    # Formulations ---------------------------------------------------------------------------

    def _keys(self):
        return [(w, h) for w in range(len(self.workloads)) for h in np.flatnonzero(self.allowed[w])]

    def _binding(self):
        """Return the ``(host, resource)`` pairs whose capacity can bind."""

        pairs = []
        for h in range(len(self.hosts)):
            for r in range(len(self.resources)):
                # Only a capacity that no placement can exceed is left out.
                demands = self.demand[self.allowed[:, h], r]
                if budget_exceeded(demands, float(self.usable[h, r]), math.fsum(demands)):
                    pairs.append((h, r))
        return pairs

    def _build(self, formulation, penalty):
        keys = self._keys()
        x = {key: Binary(f"x[{key[0]},{key[1]}]") for key in keys}
        y = [1 if self.always_on[h] else Binary(f"y[{h}]") for h in range(len(self.hosts))]
        if formulation == "QUBO":
            return self._qubo(keys, x, y, penalty)
        model = Model("workload_consolidation")
        for w in range(len(self.workloads)):
            model.add_constraint(quicksum(x[w, h] for h in np.flatnonzero(self.allowed[w])) == 1, label=f"place[{w}]")
        for (w, h), v in x.items():
            if not self.always_on[h]:
                model.add_constraint(v <= y[h])
        for h, r in self._binding():
            model.add_constraint(quicksum(float(self.demand[w, r]) * x[w, h] for w in np.flatnonzero(self.allowed[:, h])
                                          if self.demand[w, r]) <= float(self.usable[h, r]) * y[h], label=f"capacity[{h},{r}]")
        for members in self.affinity:
            for a, b in zip(members, members[1:]):
                for h in range(len(self.hosts)):
                    if (a, h) in x or (b, h) in x:
                        model.add_constraint((x[a, h] if (a, h) in x else 0) == (x[b, h] if (b, h) in x else 0))
        for g, members in enumerate(self.anti_affinity):
            for h in range(len(self.hosts)):
                on = [x[w, h] for w in members if (w, h) in x]
                if len(on) > 1:
                    model.add_constraint(quicksum(on) <= 1, label=f"anti_affinity[{g},{h}]")
        for g, members in enumerate(self.spread):
            for d in range(len(self.domains)):
                on = [x[w, h] for w in members for h in np.flatnonzero(self.in_domain == d) if (w, h) in x]
                if len(on) > 1:
                    model.add_constraint(quicksum(on) <= 1, label=f"spread[{g},{d}]")
        if self.max_migrations is not None:
            stay = [x[w, self.current[w]] for w in range(len(self.workloads)) if (w, self.current[w]) in x]
            movable = int((self.current >= 0).sum())
            model.add_constraint(movable - quicksum(stay) <= self.max_migrations, label="migrations")
        cost = [float(self.cost[w, h]) * v for (w, h), v in x.items() if self.cost[w, h]]
        cost += [float(self.active_cost[h]) * y[h] for h in range(len(self.hosts)) if self.active_cost[h]]
        model.minimize(quicksum(cost))
        return model

    def _qubo(self, keys, x, y, penalty):
        W, H = len(self.workloads), len(self.hosts)
        variables = list(x.values()) + [v for v in y if not isinstance(v, int)]
        index = {key: i for i, key in enumerate(keys)}
        position = {}
        for h in range(H):
            if not isinstance(y[h], int):
                position[h] = len(position) + len(keys)
        binding = self._binding()
        demand = integer_array(self.demand[:, [r for _, r in binding]], "demands (integers for the QUBO formulation)") \
            if binding else np.zeros((W, 0), dtype=np.int64)
        linear_index, linear_values = [], []
        constant = math.fsum(self.active_cost[self.always_on])
        for key, i in index.items():
            linear_index.append(i), linear_values.append(float(self.cost[key]))
        for h, j in position.items():
            linear_index.append(j), linear_values.append(float(self.active_cost[h]))
        lower = constant + math.fsum(min(c, 0.0) for c in linear_values)
        # Every feasible placement costs at most each workload's dearest host with all hosts on.
        upper = math.fsum(np.maximum(self.active_cost, 0.0)) + math.fsum(
            max(self.cost[w, h] for h in np.flatnonzero(self.allowed[w])) for w in range(W))
        if penalty is None:
            penalty = dyadic_penalty(max(0, upper - lower))
        pairs = []  # (i, j, coefficient) quadratic penalties
        for (w, h), i in index.items():
            if h in position:
                # A workload on a powered-off host: x (1 - y) costs the penalty.
                linear_index.append(i), linear_values.append(penalty)
                pairs.append((i, position[h], -penalty))
        for members in self.anti_affinity:
            for h in range(H):
                on = [index[w, h] for w in members if (w, h) in index]
                pairs += [(a, b, penalty) for n, a in enumerate(on) for b in on[n + 1:]]
        for members in self.spread:
            for d in range(len(self.domains)):
                on = [index[w, h] for w in members for h in np.flatnonzero(self.in_domain == d) if (w, h) in index]
                pairs += [(a, b, penalty) for n, a in enumerate(on) for b in on[n + 1:]]
        groups, coefficients, targets = [], [], []
        for w in range(W):
            members = [index[w, h] for h in np.flatnonzero(self.allowed[w])]
            groups.append(members), coefficients.append(np.ones(len(members))), targets.append(1.0)
        for members in self.affinity:
            for a, b in zip(members, members[1:]):
                for h in range(H):
                    pair = [index[w, h] for w in (a, b) if (w, h) in index]
                    if len(pair) == 2:
                        groups.append(pair), coefficients.append(np.array([1.0, -1.0])), targets.append(0.0)
                    elif pair:
                        groups.append(pair), coefficients.append(np.ones(1)), targets.append(0.0)
        capacity_penalties = []
        for column, (h, r) in enumerate(binding):
            members = np.flatnonzero(self.allowed[:, h])
            capacity_penalties.append(binary_budget_penalty(
                [x[w, h] for w in members], demand[members, column], self.usable[h, r], penalty,
                name=f"capacity,{h},{r}",
            ))
        if self.max_migrations is not None:
            stay = [index[w, self.current[w]] for w in range(W) if (w, self.current[w]) in index]
            movable = int((self.current >= 0).sum())
            # movable - stays + slack = max_migrations, when the limit can bind.
            if movable > self.max_migrations:
                bits = slack_weights(self.max_migrations)
                begin = len(variables)
                variables += [Binary(f"m[{b}]") for b in range(len(bits))]
                groups.append(stay + list(range(begin, len(variables))))
                coefficients.append(np.concatenate((-np.ones(len(stay)), bits)))
                targets.append(float(self.max_migrations - movable))
        pairs = np.array(pairs, dtype=float).reshape(-1, 3)
        energy = binary_energy(variables, (np.array(linear_index, dtype=np.int64), np.array(linear_values, dtype=float)),
                               (pairs[:, 0].astype(np.int64), pairs[:, 1].astype(np.int64), pairs[:, 2]), constant)
        energy = energy + squared_penalty(variables, [np.array(g, dtype=np.int64) for g in groups], coefficients, targets, penalty)
        model = Model("workload_consolidation")
        model.minimize(energy + quicksum(capacity_penalties))
        return model

    def _decode(self, values, result):
        placement = np.full(len(self.workloads), -1, dtype=np.int64)
        doubled = []
        for w in range(len(self.workloads)):
            chosen = [h for h in np.flatnonzero(self.allowed[w]) if values[f"x[{w},{h}]"] > 0.5]
            if len(chosen) > 1:
                doubled.append(f"Workload {self.workloads[w]!r} is placed on {len(chosen)} hosts")
            if chosen:
                placement[w] = chosen[0]
        # A host switched on without workloads still draws its idle power.
        powered = [h for h in range(len(self.hosts)) if not self.always_on[h] and values[f"y[{h}]"] > 0.5]
        solution = self.evaluate(placement, powered, result)
        if doubled:
            solution = ConsolidationSolution(solution.objective, tuple(doubled) + solution.violations, result,
                                             solution.placement, solution.active, solution.migrations, solution.utilization)
        return solution


def _entry(value, fields, main, name):
    """Return a data mapping from either the data itself or its main value alone."""

    if hasattr(value, "items") and any(key in fields for key in value):
        unknown = [key for key in value if key not in fields]
        if unknown:
            raise ValueError(f"{name} has unknown field {unknown[0]!r}; fields are {', '.join(fields)}")
        return value
    return {main: value}
