"""Resource-balanced partitioning of circuit netlists (hypergraphs) across dies, FPGAs or blocks."""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from ...opt_modeller import Binary, Continuous, Model, quicksum
from .._base import (
    Solution,
    Template,
    binary_budget_penalty,
    binary_sum_rows,
    budget_exceeded,
    dyadic_penalty,
    finite_real,
    polynomial,
    positive_integer,
    real_array,
    slack_weights,
)

OBJECTIVES = ("cut", "connectivity")


@dataclass(frozen=True)
class NetlistPartitionSolution(Solution):
    """``partition`` maps each cell to its part; ``cut_nets`` lists the nets spanning more
    than one part. ``objective`` is the weighted cut or connectivity."""

    partition: dict
    cut_nets: list


class NetlistPartitioning(Template):
    """Partition the cells of a netlist into ``parts`` under resource limits, minimizing the
    nets that cross parts.

    ``nets`` lists each net's cells (pins), or maps net labels to them; ``net_weights``
    gives their weights (default 1). ``objective="cut"`` counts each crossing net once;
    ``"connectivity"`` counts ``parts spanned - 1`` (the ``lambda - 1`` metric, which tracks
    the inter-part wires or I/O a net needs). ``cell_resources`` maps cells to a resource
    usage, or a vector of usages (area, LUTs, flip-flops, DSPs, ...); without it every cell
    uses 1, and cells it does not list use nothing. Each part
    holds at most ``capacities`` of each resource (one vector for all parts or one row per
    part); by default ``(1 + imbalance) * ceil(total / parts)`` for integral usage and
    ``(1 + imbalance) * total / parts`` otherwise. ``fixed`` maps cells (I/O pads,
    pre-placed macros) to their part.
    """

    formulations = ("MILP", "QUBO", "HUBO")

    def __init__(self, nets, parts=2, *, net_weights=None, cell_resources=None, capacities=None,
                 imbalance=0.0, fixed=None, objective="cut"):
        if objective not in OBJECTIVES:
            raise ValueError(f"objective must be one of {', '.join(map(repr, OBJECTIVES))}")
        self.objective = objective
        self.parts = k = positive_integer(parts, "parts", minimum=2)
        items = list(nets.items()) if hasattr(nets, "items") else list(enumerate(nets))
        self.net_labels = [label for label, _ in items]
        cells = {}
        pins = [[cells.setdefault(cell, len(cells)) for cell in dict.fromkeys(members)] for _, members in items]
        if net_weights is None:
            weights = np.ones(len(items))
        elif hasattr(net_weights, "items"):
            weights = real_array([net_weights.get(label, 1.0) for label in self.net_labels], "net_weights", nonnegative=True)
        else:
            weights = real_array(net_weights, "net_weights", ndim=1, nonnegative=True)
            if len(weights) != len(items):
                raise ValueError("net_weights needs one weight per net")
        for cell in list(cell_resources or {}) + list(fixed or {}):
            cells.setdefault(cell, len(cells))
        self.cells = list(cells)
        n = len(self.cells)
        # Nets with fewer than two cells never cross parts.
        self.nets = [np.array(p, dtype=np.int64) for p in pins]
        self.weights = weights
        self.active = [e for e, p in enumerate(self.nets) if len(p) > 1 and weights[e] > 0]

        if cell_resources is None:
            usage = np.ones((n, 1))
        else:
            if not hasattr(cell_resources, "items"):
                raise ValueError("cell_resources must map cells to a usage or a usage vector")
            rows = {cell: np.atleast_1d(real_array(value, f"resources of cell {cell!r}", nonnegative=True))
                    for cell, value in cell_resources.items()}
            size = max(len(row) for row in rows.values()) if rows else 1
            if any(len(row) != size for row in rows.values()):
                raise ValueError("Every cell needs the same number of resource usages")
            usage = np.array([rows.get(cell, np.zeros(size)) for cell in self.cells]).reshape(n, size)
        self.usage = usage
        integral = np.all(usage == np.round(usage), axis=0)
        exact_limits = None
        if capacities is None:
            imbalance = finite_real(imbalance, "imbalance", nonnegative=True)
            multiplier = 1 + Fraction(imbalance)
            exact_limits = [
                math.floor(multiplier * ((sum(map(int, column)) + k - 1) // k)) if discrete else None
                for column, discrete in zip(usage.T, integral)
            ]
            per_part = np.array([float(capacity) if capacity is not None else
                                 (1.0 + imbalance) * math.fsum(column) / k
                                 for capacity, column in zip(exact_limits, usage.T)])
            self.capacities = np.tile(per_part, (k, 1))
        else:
            capacities = real_array(capacities, "capacities", nonnegative=True, allow_infinite=True)
            if capacities.shape in ((), (1,), (usage.shape[1],)):
                capacities = np.broadcast_to(capacities, (k, usage.shape[1]))
            if capacities.shape != (k, usage.shape[1]):
                raise ValueError(f"capacities needs one value per resource ({usage.shape[1]}), for all parts or per part")
            self.capacities = np.array(capacities, dtype=float)
        self.capacity_limits = [
            tuple(exact_limits) if exact_limits is not None else
            tuple(math.floor(c) if discrete and math.isfinite(c) else None for c, discrete in zip(row, integral))
            for row in self.capacities.tolist()
        ]
        self.fixed = np.full(n, -1, dtype=np.int64)
        index = {cell: i for i, cell in enumerate(self.cells)}
        for cell, part in (fixed or {}).items():
            self.fixed[index[cell]] = positive_integer(part, f"part of fixed cell {cell!r}", minimum=0)
            if self.fixed[index[cell]] >= k:
                raise ValueError(f"Fixed cell {cell!r} is assigned to part {part}, but parts are 0..{k - 1}")
        for p in range(k):
            pinned = usage[self.fixed == p]
            for r, capacity in enumerate(self.capacities[p]):
                if budget_exceeded(pinned[:, r], self._capacity(p, r), math.fsum(pinned[:, r])):
                    raise ValueError(f"The cells fixed to part {p} exceed its capacity of resource {r}")
        fits = np.all(usage[:, None, :] <= self.capacities[None, :, :], axis=2)
        for p, limits in enumerate(self.capacity_limits):
            for r, limit in enumerate(limits):
                if limit is not None and limit >= 1 << 53:
                    fits[:, p] &= [int(value) <= limit for value in usage[:, r]]
        homeless = np.flatnonzero(~fits.any(axis=1))
        if len(homeless):
            raise ValueError(f"Cell {self.cells[homeless[0]]!r} needs more resources than any part holds")
        # With interchangeable parts and nothing fixed, the first cell may go to part 0.
        interchangeable = self.capacity_limits.count(self.capacity_limits[0]) == k and (
            self.capacities == self.capacities[0]).all()
        self.anchor = 0 if n and (self.fixed < 0).all() and interchangeable else None

    def _capacity(self, part, resource):
        integer = self.capacity_limits[part][resource]
        return float(self.capacities[part, resource]) if integer is None else integer

    def _constrain_capacity(self, model, x, p, r, free, is_free):
        capacity = self._capacity(p, r)
        users = [v for v in free if self.usage[v, r]]
        if not users or capacity == math.inf:
            return
        label = f"capacity[{p},{r}]"
        pinned = [self.usage[v, r] for v in range(len(x)) if v not in is_free and x[v][p]]
        if isinstance(capacity, int):
            remaining = capacity - sum(map(int, pinned))
            weights = [int(self.usage[v, r]) for v in users]
            if remaining < 0:
                model.add_constraint(quicksum(x[v][p] for v in users) <= -1, label=label)
                return
            if sum(weights) <= remaining:
                return
            if max(weights) >= 1 << 20:
                variables = []
                terms = []
                for v, weight in zip(users, weights):
                    if weight > remaining:
                        model.add_constraint(x[v][p] == 0, label=f"capacity[{p},{r},cell,{v}]")
                    else:
                        terms.append((len(variables), weight))
                        variables.append(x[v][p])
                if sum(weight for _, weight in terms) <= remaining:
                    return
                for bit, weight in enumerate(slack_weights(remaining)):
                    terms.append((len(variables), weight))
                    variables.append(Binary(f"s[capacity,{p},{r},{bit}]"))
                groups, coefficients, targets = binary_sum_rows(variables, terms, remaining, name=f"capacity,{p},{r}")
                for row, (indices, weights, target) in enumerate(zip(groups, coefficients, targets)):
                    model.add_constraint(quicksum(w * variables[i] for i, w in zip(indices, weights)) == target,
                                         label=f"capacity[{p},{r},{row}]")
                return
        else:
            remaining = capacity - math.fsum(pinned)
        load = quicksum(float(self.usage[v, r]) * x[v][p] for v in users)
        model.add_constraint(load <= remaining, label=label)

    def _indicators(self):
        """Return per cell its part indicators: variables, or constants for fixed cells."""

        k = self.parts
        rows = []
        for v in range(len(self.cells)):
            part = 0 if v == self.anchor else self.fixed[v]
            rows.append([int(p == part) for p in range(k)] if part >= 0 else [Binary(f"x[{v},{p}]") for p in range(k)])
        return rows

    def _span_bound(self):
        """Return the largest objective of any partition."""

        if self.objective == "cut":
            return math.fsum(self.weights[self.active])
        return math.fsum(self.weights[e] * (min(len(self.nets[e]), self.parts) - 1) for e in self.active)

    def _build(self, formulation, penalty):
        x = self._indicators()
        k = self.parts
        free = [v for v, row in enumerate(x) if not isinstance(row[0], int)]
        is_free = set(free)
        model = Model("netlist_partitioning")
        if formulation == "MILP":
            for v in free:
                model.add_constraint(quicksum(x[v]) == 1, label=f"assign[{v}]")
            for p in range(k):
                for r in range(self.usage.shape[1]):
                    self._constrain_capacity(model, x, p, r, free, is_free)
            cost = []
            for e in self.active:
                w = float(self.weights[e])
                if self.objective == "cut":
                    # inside[p] <= x[v][p] for every pin: the net lies wholly in part p.
                    inside = [Continuous(f"z[{e},{p}]", 0.0, 1.0) for p in range(k)]
                    for p in range(k):
                        for v in self.nets[e]:
                            model.add_constraint(inside[p] <= x[v][p])
                    cost.append(w * (1 - quicksum(inside)))
                else:
                    # touch[p] >= x[v][p] for every pin: the net reaches part p.
                    touch = [Continuous(f"y[{e},{p}]", 0.0, 1.0) for p in range(k)]
                    for p in range(k):
                        for v in self.nets[e]:
                            model.add_constraint(touch[p] >= x[v][p])
                    cost.append(w * (quicksum(touch) - 1))
            model.minimize(quicksum(cost))
            return model

        if k == 2 and formulation == "QUBO" and all(
            math.fsum(row) < (1 << 12) for row in self.usage.T
        ):
            return self._two_way(model, penalty)
        if penalty is None:
            # Any partition scores at most the span bound; with one-hot or auxiliary
            # violations the objective terms can fall to minus the total net weight times
            # (parts - 1); every violation costs the weight.
            penalty = dyadic_penalty(self._span_bound() + math.fsum(self.weights[self.active]) * (k - 1))
        terms, constant = [], 0.0
        for e in self.active:
            w = float(self.weights[e])
            pins = self.nets[e]
            if self.objective == "cut" and formulation == "HUBO":
                # 1 - sum_p prod_v x[v][p]: one unless every pin lies in one part.
                constant += w
                for p in range(k):
                    factors = [x[v][p] for v in pins]
                    if all(isinstance(f, int) for f in factors):
                        constant -= w * math.prod(factors)
                    elif not any(f == 0 for f in factors if isinstance(f, int)):
                        terms.append((-w, tuple(f for f in factors if not isinstance(f, int))))
                continue
            for p in range(k):
                flag = Binary(f"{'z' if self.objective == 'cut' else 'y'}[{e},{p}]")
                if self.objective == "cut":
                    # z rewarded when set; each pin outside part p while z is set costs the weight.
                    terms.append((-w, (flag,)))
                    terms += _times_not(penalty, flag, [x[v][p] for v in pins])
                else:
                    # y paid when set; each pin in part p while y is clear costs the weight.
                    terms.append((w, (flag,)))
                    more, offset = _not_times(penalty, flag, [x[v][p] for v in pins])
                    terms += more
                    constant += offset
            constant += w if self.objective == "cut" else -w
        energy = polynomial(terms, constant)
        for v in free:
            energy = energy + penalty * (quicksum(x[v]) - 1) ** 2
        energy = energy + self._capacity_energy(x, penalty)
        model.minimize(energy)
        return model

    def _two_way(self, model, penalty):
        """Two parts need one binary per cell, x[v,1] = 1 placing v in part 1; cut and
        connectivity then coincide. Flag z[e,p] marks net e lying wholly in part p, and each
        pin on the other side while it is set costs the weight. Per resource, part 1 holds
        between the total minus the capacity of part 0 and its own capacity."""

        side = [0 if v == self.anchor else int(self.fixed[v]) if self.fixed[v] >= 0 else Binary(f"x[{v},1]")
                for v in range(len(self.cells))]
        if penalty is None:
            # Every cut lies between 0 and the total net weight; violations cost the weight.
            penalty = dyadic_penalty(math.fsum(self.weights[self.active]))
        terms, constant = [], 0.0
        for e in self.active:
            w = float(self.weights[e])
            pins = [side[v] for v in self.nets[e]]
            constant += w
            for p in (0, 1):
                if any(isinstance(s, int) and s != p for s in pins):
                    continue  # a fixed pin keeps the net out of part p
                flag = Binary(f"z[{e},{p}]")
                terms.append((-w, (flag,)))
                free = [s for s in pins if not isinstance(s, int)]
                # penalty * flag * (1 - x) for part 1, penalty * flag * x for part 0.
                terms += _times_not(penalty, flag, free) if p else [(penalty, (flag, s)) for s in free]
        energy = polynomial(terms, constant)

        free = [v for v, s in enumerate(side) if not isinstance(s, int)]
        for r in range(self.usage.shape[1]):
            usage = self.usage[:, r]
            if not np.all(usage == np.round(usage)):
                raise ValueError("The binary formulations need integer cell resources; use formulation='MILP'")
            pinned = sum(int(usage[v]) for v, s in enumerate(side) if isinstance(s, int) and s == 1)
            movable = sum(map(int, usage[free]))
            # The free load of part 1 lies in [low, high]; part 0 takes the rest.
            caps = [self.capacity_limits[p][r] for p in (0, 1)]
            low = 0 if caps[0] is None else max(0, sum(map(int, usage)) - caps[0] - pinned)
            high = movable if caps[1] is None else min(movable, caps[1] - pinned)
            if low == 0 and high == movable:
                continue
            bits = slack_weights(high - low)
            slack = [Binary(f"s[{r},{b}]") for b in range(len(bits))]
            load = quicksum(float(usage[v]) * side[v] for v in free if usage[v])
            energy = energy + penalty * (load + quicksum(float(b) * s for b, s in zip(bits, slack)) - high) ** 2
        model.minimize(energy)
        return model

    def _capacity_energy(self, x, penalty):
        """Return the penalized ``load + slack = capacity`` equations of the binary models."""

        k = self.parts
        terms = []
        for p in range(k):
            for r in range(self.usage.shape[1]):
                users = [v for v in range(len(x)) if self.usage[v, r] and not (isinstance(x[v][p], int) and x[v][p] == 0)]
                usage = self.usage[users, r]
                capacity = self._capacity(p, r)
                if not budget_exceeded(usage, capacity, math.fsum(usage)):
                    continue  # no selection can exceed it
                if not np.all(usage == np.round(usage)):
                    raise ValueError("The binary formulations need integer cell resources; use formulation='MILP'")
                fixed_load = sum(int(self.usage[v, r]) for v in users if isinstance(x[v][p], int))
                free = [v for v in users if not isinstance(x[v][p], int)]
                terms.append(binary_budget_penalty(
                    [x[v][p] for v in free], self.usage[free, r], math.floor(capacity) - fixed_load,
                    penalty, name=f"capacity,{p},{r}",
                ))
        return quicksum(terms) if terms else 0

    def _decode(self, values, result):
        k = self.parts
        part = np.full(len(self.cells), -1, dtype=np.int64)
        violations = []
        for v in range(len(self.cells)):
            fixed = 0 if v == self.anchor else self.fixed[v]
            if fixed >= 0:
                part[v] = fixed
                continue
            if k == 2 and f"x[{v},0]" not in values:
                chosen = [int(values[f"x[{v},1]"] > 0.5)]  # the two-way binary forms
            else:
                chosen = [p for p in range(k) if values[f"x[{v},{p}]"] > 0.5]
            if len(chosen) != 1:
                violations.append(f"Cell {self.cells[v]!r} is in {len(chosen)} parts")
            part[v] = chosen[0] if chosen else -1
        for p in range(k):
            members = np.flatnonzero(part == p)
            for r, capacity in enumerate(self.capacities[p]):
                usage = self.usage[members, r]
                load = math.fsum(usage)
                if budget_exceeded(usage, self._capacity(p, r), load):
                    violations.append(f"Part {p} uses {load:.17g} of resource {r}, above its capacity {capacity:.17g}")
        objective, cut = 0.0, []
        for e, pins in enumerate(self.nets):
            spanned = len(set(part[pins].tolist()) - {-1})
            if spanned > 1:
                cut.append(self.net_labels[e])
                objective += self.weights[e] * (1 if self.objective == "cut" else spanned - 1)
        partition = {cell: int(part[v]) for v, cell in enumerate(self.cells) if part[v] >= 0}
        return NetlistPartitionSolution(float(objective), tuple(violations), result, partition, cut)


def _times_not(weight, flag, factors):
    """Return terms of ``weight * flag * (1 - f)`` for each factor ``f`` (variable or 0/1)."""

    terms = []
    for f in factors:
        if isinstance(f, int):
            if f == 0:
                terms.append((weight, (flag,)))
        else:
            terms += [(weight, (flag,)), (-weight, (flag, f))]
    return terms


def _not_times(weight, flag, factors):
    """Return the terms and constant of ``weight * f * (1 - flag)`` for each factor ``f``
    (variable or 0/1)."""

    terms, constant = [], 0.0
    for f in factors:
        if isinstance(f, int):
            if f == 1:
                terms.append((-weight, (flag,)))
                constant += weight
        else:
            terms += [(weight, (f,)), (-weight, (f, flag))]
    return terms, constant
