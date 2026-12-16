"""Capacitated multi-level production planning (lot sizing)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from ...opt_modeller import Binary, Continuous, Model, quicksum
from .._base import (
    Solution,
    Template,
    balance_scale,
    exceeds,
    finite_real,
    positive_integer,
    real_array,
)

_TOLERANCE = 1e-6


@dataclass(frozen=True)
class LotSizingSolution(Solution):
    """Per-period plans keyed by item (``production``, ``setups``, end-of-period
    ``inventory`` and ``backlog``) and by resource (``overtime``); ``objective`` is the total
    setup, production, holding, backlog and overtime cost."""

    production: dict
    setups: dict
    inventory: dict
    backlog: dict
    overtime: dict


class ProductionLotSizing(Template):
    """Plan production lots of items over periods at least cost (multi-level capacitated
    lot sizing, MLCLSP).

    ``demand`` maps each item to its external demand per period. ``bom`` maps a parent item
    to ``{component: quantity per unit}``; producing a parent consumes its components in the
    period production starts, and items produced in period ``t`` are available in period
    ``t + lead_times[item]`` (default 0). ``capacities`` maps resources (machines, lines,
    labour) to their capacity, one value or one per period; ``usage[item][resource]`` is the
    capacity one unit takes and ``setup_times[item][resource]`` the capacity a production
    lot's setup takes.

    Costs are one value for all items, or a mapping from item to one value or one per
    period: ``setup_costs`` per lot, ``production_costs`` per unit, ``holding_costs`` per unit
    in stock at a period's end. ``initial_inventory`` maps items to their starting stock.
    ``backlog_costs`` lets end items (those no other item consumes) serve demand late at
    that cost per unit and period, all demand being served by the last period;
    ``overtime_costs`` lets resources exceed capacity at that cost per unit, up to
    ``max_overtime`` (one value or one per period; unlimited by default). All costs are
    non-negative.
    """

    formulations = ("MILP",)

    def __init__(self, demand, *, bom=None, capacities=None, usage=None, setup_times=None,
                 setup_costs=0.0, production_costs=0.0, holding_costs=0.0, lead_times=None,
                 initial_inventory=None, backlog_costs=None, overtime_costs=None, max_overtime=None):
        if not hasattr(demand, "items") or not demand:
            raise ValueError("demand must map each item to its demand per period")
        rows = {item: real_array(values, f"demand of item {item!r}", ndim=1, nonnegative=True)
                for item, values in demand.items()}
        self.periods = len(next(iter(rows.values())))
        if self.periods == 0 or any(len(row) != self.periods for row in rows.values()):
            raise ValueError("demand needs the same, positive number of periods for every item")
        bom = bom or {}
        self.items = list(rows)
        for parent, components in bom.items():
            for item in (parent, *components):
                if item not in rows:
                    rows[item] = np.zeros(self.periods)
                    self.items.append(item)
        index = {item: i for i, item in enumerate(self.items)}
        n, periods = len(self.items), self.periods
        self.demand = np.array([rows[item] for item in self.items])
        self.bom = np.zeros((n, n))  # bom[i, j]: units of i per unit of j
        for parent, components in bom.items():
            for component, quantity in components.items():
                if component == parent:
                    raise ValueError(f"Item {parent!r} cannot be its own component")
                self.bom[index[component], index[parent]] = finite_real(
                    quantity, f"bom quantity of {component!r} in {parent!r}", nonnegative=True)
        self.order = self._topological_order()

        def per_item(values, name, default=0.0):
            if values is None or not hasattr(values, "items"):
                value = default if values is None else values
                return np.broadcast_to(self._per_period(value, name), (n, periods)).copy()
            table = np.full((n, periods), float(default))
            for item, value in values.items():
                if item in index:  # entries for items outside the plan are unused
                    table[index[item]] = self._per_period(value, f"{name} of item {item!r}")
            return table

        self.setup_costs = per_item(setup_costs, "setup_costs")
        self.production_costs = per_item(production_costs, "production_costs")
        self.holding_costs = per_item(holding_costs, "holding_costs")
        self.lead_times = [0] * n
        for item, lead in (lead_times or {}).items():
            if item in index:
                self.lead_times[index[item]] = positive_integer(lead, f"lead time of item {item!r}", minimum=0)
        self.initial = np.zeros(n)
        for item, stock in (initial_inventory or {}).items():
            if item in index:
                self.initial[index[item]] = finite_real(stock, f"initial inventory of item {item!r}", nonnegative=True)
        self.backlog_items = np.zeros(n, dtype=bool)
        if backlog_costs is not None:
            if hasattr(backlog_costs, "items"):
                named = [index[item] for item in backlog_costs if item in index]
            else:
                named = np.flatnonzero(~self.bom.any(axis=1))  # one cost for every end item
            for i in named:
                if self.bom[i].any():
                    parent = self.items[int(np.flatnonzero(self.bom[i])[0])]
                    raise ValueError(f"Only end items can be backlogged; item {self.items[i]!r} is a component of {parent!r}")
            self.backlog_items[named] = True
        self.backlog_costs = np.where(self.backlog_items[:, None], per_item(backlog_costs, "backlog_costs"), 0.0)

        self.resources = list(capacities or {})
        self.capacities = np.array([self._per_period(c, f"capacity of resource {r!r}") for r, c in (capacities or {}).items()]
                                   ).reshape(len(self.resources), periods)
        position = {r: k for k, r in enumerate(self.resources)}

        def per_resource(table, name):
            out = np.zeros((n, len(self.resources)))
            for item, entries in (table or {}).items():
                if item not in index:
                    continue
                for resource, value in entries.items():
                    if resource in position:  # a resource without capacity is not limiting
                        out[index[item], position[resource]] = finite_real(
                            value, f"{name} of item {item!r} on resource {resource!r}", nonnegative=True)
            return out

        self.usage = per_resource(usage, "usage")
        self.setup_times = per_resource(setup_times, "setup time")
        self.overtime = np.zeros(len(self.resources), dtype=bool)
        self.overtime_costs = np.zeros(len(self.resources))
        self.max_overtime = np.full((len(self.resources), periods), math.inf)
        if overtime_costs is not None and not hasattr(overtime_costs, "items"):
            # One cost lets every resource work overtime.
            overtime_costs = dict.fromkeys(self.resources, overtime_costs)
        for resource, cost in (overtime_costs or {}).items():
            if resource in position:
                k = position[resource]
                self.overtime[k] = True
                self.overtime_costs[k] = finite_real(cost, f"overtime cost of resource {resource!r}", nonnegative=True)
        if max_overtime is not None and not hasattr(max_overtime, "items"):
            max_overtime = dict.fromkeys(self.resources, max_overtime)
        for resource, limit in (max_overtime or {}).items():
            if resource in position and self.overtime[position[resource]]:
                self.max_overtime[position[resource]] = self._per_period(limit, f"max_overtime of resource {resource!r}")
        self.big = self._lot_bounds()

    def _per_period(self, value, name):
        array = real_array(value, name, nonnegative=True)
        if array.ndim == 0:
            return np.full(self.periods, float(array))
        if array.shape != (self.periods,):
            raise ValueError(f"{name} must be one value or one per period ({self.periods})")
        return array

    def _topological_order(self):
        """Return the items with every parent before its components."""

        n = len(self.items)
        parents = (self.bom > 0).sum(axis=1)  # number of parents of each component
        order = [i for i in range(n) if parents[i] == 0]
        for i in order:
            for component in np.flatnonzero(self.bom[:, i] > 0):
                parents[component] -= 1
                if parents[component] == 0:
                    order.append(int(component))
        if len(order) != n:
            raise ValueError("The bill of materials contains a cycle")
        return order

    def _lot_bounds(self):
        """Return the most worth producing of each item in each period.

        Production of item ``i`` started in ``s`` serves demand and parent production from
        ``s + L_i`` on (or any demand, when backlogged). With non-negative costs, making more
        pays only to turn initial component stock into ``i`` (cutting its holding cost), so
        some optimal plan never makes more than that requirement plus the amount the stock
        of its components, and of their components, could build. Capacity bounds a single
        period's lot.
        """

        n, periods = len(self.items), self.periods
        convertible = np.zeros(n)  # most of each item the initial stock below it could build
        for j in reversed(self.order):
            components = np.flatnonzero(self.bom[:, j] > 0)
            convertible[j] = math.fsum((self.initial[c] + convertible[c]) / self.bom[c, j] for c in components)
        need = np.zeros((n, periods + 1))  # need[i, s]: most production of i in periods >= s
        tail = np.concatenate((np.cumsum(self.demand[:, ::-1], axis=1)[:, ::-1], np.zeros((n, 1))), axis=1)
        for i in self.order:
            for s in range(periods):
                ready = s + self.lead_times[i]
                if ready >= periods:
                    continue
                external = tail[i, 0] if self.backlog_items[i] else tail[i, ready]
                terms = (Fraction(float(coefficient)) * Fraction(float(need[j, ready]))
                         for j, coefficient in enumerate(self.bom[i]) if coefficient and need[j, ready])
                upper = sum(terms, Fraction(float(external)) + Fraction(float(convertible[i])))
                rounded = float(upper)
                need[i, s] = math.nextafter(rounded, math.inf) if rounded < upper else rounded
        big = need[:, :periods].copy()
        for k in range(len(self.resources)):
            limit = self.capacities[k] + (self.max_overtime[k] if self.overtime[k] else 0.0)
            for i in np.flatnonzero(self.usage[:, k] > 0):
                big[i] = np.minimum(big[i], np.maximum(limit - self.setup_times[i, k], 0.0) / self.usage[i, k])
        for k in range(len(self.resources)):
            # A lot whose setup alone exceeds the capacity cannot be made.
            limit = self.capacities[k] + (self.max_overtime[k] if self.overtime[k] else 0.0)
            big[self.setup_times[:, k][:, None] > limit[None, :] * (1 + _TOLERANCE)] = 0.0
        return big

    def _build(self, formulation, penalty):
        n, periods = len(self.items), self.periods
        model = Model("production_lot_sizing")
        lots = [(i, t) for i in range(n) for t in range(periods) if self.big[i, t] > 0]
        x = {(i, t): Continuous(f"x[{i},{t}]", 0.0, float(self.big[i, t])) for i, t in lots}
        setup_needed = (self.setup_costs > 0) | (self.setup_times.sum(axis=1)[:, None] > 0)
        y = {(i, t): Binary(f"y[{i},{t}]") for i, t in lots if setup_needed[i, t]}
        for (i, t), lot in y.items():
            maximum = float(self.big[i, t])
            scale = balance_scale(maximum)
            model.add_constraint(scale * x[i, t] <= (scale * maximum) * lot, label=f"setup[{i},{t}]")
        reference = np.zeros_like(self.demand)
        for i in range(n):
            if self.initial[i] and np.any((self.demand[i] > 0) & (self.demand[i] <= math.ulp(self.initial[i]))):
                level = Fraction(float(self.initial[i]))
                for t in range(periods):
                    level -= Fraction(float(self.demand[i, t]))
                    reference[i, t] = float(max(level, 0))
        stock = {(i, t): Continuous(f"I[{i},{t}]", -float(reference[i, t]))
                 for i in range(n) for t in range(periods)}
        late = {(i, t): Continuous(f"B[{i},{t}]", 0.0) for i in np.flatnonzero(self.backlog_items) for t in range(periods - 1)}
        zero = 0.0
        for i in range(n):
            for t in range(periods):
                start = self.lead_times[i]
                receipts = x.get((i, t - start), zero) if t >= start else zero
                consumed = quicksum(float(self.bom[i, j]) * x[j, t] for j in np.flatnonzero(self.bom[i]) if (j, t) in x)
                before = stock[i, t - 1] - late.get((i, t - 1), zero) if t else zero
                previous = reference[i, t - 1] if t else self.initial[i]
                demand = math.fsum([self.demand[i, t], reference[i, t], -previous])
                scale = balance_scale(demand)
                model.add_constraint(
                    scale * (before + receipts - consumed - stock[i, t] + late.get((i, t), zero)) == scale * demand,
                    label=f"balance[{i},{t}]",
                )
        extra = {}
        for k in range(len(self.resources)):
            for t in range(periods):
                load = quicksum([*(float(self.usage[i, k]) * x[i, t] for i in range(n) if self.usage[i, k] and (i, t) in x),
                                 *(float(self.setup_times[i, k]) * y[i, t] for i in range(n) if self.setup_times[i, k] and (i, t) in y)])
                capacity = float(self.capacities[k, t])
                scale = balance_scale(capacity)
                if self.overtime[k]:
                    extra[k, t] = Continuous(f"O[{k},{t}]", 0.0, float(self.max_overtime[k, t]))
                    capacity = capacity + extra[k, t]
                model.add_constraint(scale * load <= scale * capacity, label=f"capacity[{k},{t}]")
        cost = [float(self.setup_costs[i, t]) * v for (i, t), v in y.items() if self.setup_costs[i, t]]
        cost += [float(self.production_costs[i, t]) * v for (i, t), v in x.items() if self.production_costs[i, t]]
        cost += [float(self.holding_costs[i, t]) * v for (i, t), v in stock.items() if self.holding_costs[i, t]]
        cost += [float(self.backlog_costs[i, t]) * v for (i, t), v in late.items() if self.backlog_costs[i, t]]
        cost += [float(self.overtime_costs[k]) * v for (k, t), v in extra.items() if self.overtime_costs[k]]
        model.minimize(quicksum(cost) + math.fsum((self.holding_costs * reference).ravel()))
        return model

    def _decode(self, values, result):
        n, periods = len(self.items), self.periods
        production = np.array([[max(float(values[f"x[{i},{t}]"]), 0.0) if self.big[i, t] > 0 else 0.0
                                for t in range(periods)] for i in range(n)]).reshape(n, periods)
        # Each item's quantities are compared at that item's own volume.
        least_demand = self.demand.min(axis=1, where=self.demand > 0, initial=np.inf)
        demand_scale = _TOLERANCE * np.where(np.isfinite(least_demand), least_demand, 0.0)[:, None]
        # A lot with a setup indicator is made when the solver set it, which is what its
        # objective and capacity rows charged; any lot size, however small, can need one.
        made = production > 0
        setup_needed = (self.setup_costs > 0) | (self.setup_times.sum(axis=1)[:, None] > 0)
        for i, t in zip(*np.nonzero(setup_needed & (self.big > 0))):
            made[i, t] = values[f"y[{i},{t}]"] > 0.5
        net = np.zeros((n, periods))
        roundoff = np.zeros((n, periods))
        for i in range(n):
            level = Fraction(float(self.initial[i]))
            component_scale = 0.0
            components = [(j, Fraction(float(self.bom[i, j]))) for j in np.flatnonzero(self.bom[i])]
            for t in range(periods):
                start = self.lead_times[i]
                if t >= start:
                    level += Fraction(float(production[i, t - start]))
                level -= Fraction(float(self.demand[i, t]))
                consumed = sum(coefficient * Fraction(float(production[j, t])) for j, coefficient in components)
                level -= consumed
                component_scale += float(consumed)
                roundoff[i, t] = (t + 2) * math.ulp(component_scale)
                net[i, t] = float(level)
        inventory, backlog = np.maximum(net, 0.0), np.maximum(-net, 0.0)
        violations = []
        for i, t in zip(*np.nonzero(net < -np.maximum(demand_scale, roundoff))):
            if not self.backlog_items[i] or t == periods - 1:
                violations.append(f"Item {self.items[i]!r} is short by {-net[i, t]:g} in period {t}")
        load = self.usage.T @ production + self.setup_times.T @ made
        overtime = np.maximum(load - self.capacities, 0.0)
        for k, t in zip(*np.nonzero(overtime > _TOLERANCE * np.maximum(1.0, self.capacities))):
            if not self.overtime[k] or exceeds(overtime[k, t], self.max_overtime[k, t], _TOLERANCE):
                violations.append(f"Resource {self.resources[k]!r} is loaded {load[k, t]:g} above its capacity "
                                  f"{self.capacities[k, t]:g} in period {t}")
        late_items = self.backlog_items[:, None] & np.ones((1, periods), dtype=bool)
        objective = math.fsum([*(self.setup_costs * made).ravel(), *(self.production_costs * production).ravel(),
                               *(self.holding_costs * inventory).ravel(), *(self.backlog_costs * backlog * late_items).ravel(),
                               *(self.overtime_costs[:, None] * overtime).ravel()])

        def table(array, keys):
            return {key: array[k].tolist() for k, key in enumerate(keys)}

        return LotSizingSolution(objective, tuple(violations), result, table(production, self.items),
                                 table(made, self.items), table(inventory, self.items),
                                 {self.items[i]: backlog[i].tolist() for i in np.flatnonzero(self.backlog_items)},
                                 table(overtime, self.resources))
