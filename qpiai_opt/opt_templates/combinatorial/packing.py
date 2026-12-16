"""Bin packing: standard, vector (multi-resource) and heterogeneous bins."""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from ...opt_modeller import Binary, Model, dot, quicksum
from .._base import (
    Solution,
    Template,
    binary_budget_penalty,
    binary_energy,
    budget_exceeded,
    dyadic_penalty,
    integer_array,
    real_array,
    slack_weights,
    squared_penalty,
)


@dataclass(frozen=True)
class BinPackingSolution(Solution):
    """``bins`` maps each used bin to its items; ``objective`` is the cost (or count) of used bins."""

    bins: dict


class BinPacking(Template):
    """Pack every item into bins at minimum bin cost.

    Give ``capacity`` for unlimited identical bins (minimize the number used), or ``bins``
    listing each available bin's capacity with optional ``costs`` (heterogeneous bins).
    Sizes and capacities may be vectors (vector bin packing).
    """

    formulations = ("MILP", "QUBO")

    def __init__(self, sizes, capacity=None, *, bins=None, costs=None):
        sizes = real_array(sizes, "sizes", nonnegative=True)
        self.sizes = sizes[:, None] if sizes.ndim == 1 else sizes
        if self.sizes.ndim != 2:
            raise ValueError("sizes must hold one size or size vector per item")
        if (capacity is None) == (bins is None):
            raise ValueError("Give either capacity (identical bins) or bins (heterogeneous bins)")
        self.identical = bins is None
        if self.identical:
            if costs is not None:
                raise ValueError("costs apply only to heterogeneous bins")
            capacity = np.atleast_1d(real_array(capacity, "capacity", nonnegative=True))
            if capacity.shape != (self.sizes.shape[1],):
                raise ValueError("capacity must have one entry per size dimension")
            if np.any(self.sizes > capacity):
                raise ValueError("Some item is larger than the bin capacity")
            # A first-fit-decreasing packing bounds the number of bins needed.
            self.capacities = np.tile(capacity, (len(self._first_fit(capacity)), 1))
            self.costs = np.ones(len(self.capacities))
        else:
            bins = real_array(bins, "bins", nonnegative=True)
            self.capacities = bins[:, None] if bins.ndim == 1 else bins
            if self.capacities.ndim != 2 or self.capacities.shape[1] != self.sizes.shape[1]:
                raise ValueError("Bin capacities must have one entry per size dimension")
            self.costs = np.ones(len(self.capacities)) if costs is None else real_array(costs, "costs", ndim=1)
            if len(self.costs) != len(self.capacities):
                raise ValueError("costs must have one value per bin")
        fits = np.all(self.sizes[:, None, :] <= self.capacities[None, :, :], axis=2)
        if len(self.sizes) and not fits.any(axis=1).all():
            raise ValueError(f"Item {int(np.flatnonzero(~fits.any(axis=1))[0])} fits in no bin")
        self.fits = fits

    def _first_fit(self, capacity):
        remaining = []
        capacities = [Fraction(value) for value in capacity.tolist()]
        relative = (self.sizes / np.where(capacity > 0, capacity, 1)).sum(axis=1)
        for item in np.argsort(-relative, kind="stable"):
            sizes = [Fraction(value) for value in self.sizes[item].tolist()]
            for remaining_capacity in remaining:
                if all(size <= space for size, space in zip(sizes, remaining_capacity)):
                    remaining_capacity[:] = [space - size for size, space in zip(sizes, remaining_capacity)]
                    break
            else:
                remaining.append([space - size for size, space in zip(sizes, capacities)])
        return remaining

    def _build(self, formulation, penalty):
        items, bins = len(self.sizes), len(self.capacities)
        # With identical bins, item i only uses bins 0..i, a classic symmetry reduction.
        allowed = self.fits & (np.tri(items, bins, dtype=bool) if self.identical else True)
        x = {(i, b): Binary(f"x[{i},{b}]") for i, b in zip(*np.nonzero(allowed))}
        y = [Binary(f"y[{b}]") for b in range(bins)]
        if formulation == "QUBO":
            return self._qubo(x, y, penalty)
        model = Model("bin_packing")
        for i in range(items):
            model.add_constraint(quicksum(x[i, b] for b in np.flatnonzero(allowed[i])) == 1, label=f"item[{i}]")
        for b in range(bins):
            members = np.flatnonzero(allowed[:, b])
            for d in range(self.sizes.shape[1]):
                sizes = self.sizes[members, d]
                load = dot(sizes.tolist(), [x[i, b] for i in members])
                # A capacity above everything the bin can hold never binds.
                capacity = min(float(self.capacities[b, d]), math.fsum(sizes))
                model.add_constraint(load <= capacity * y[b], label=f"capacity[{b},{d}]")
            for i in members:
                model.add_constraint(x[i, b] <= y[b])
            if self.costs[b] < 0:
                # A negative cost is a credit for using the bin, so an empty bin must stay closed.
                model.add_constraint(y[b] <= quicksum(x[i, b] for i in members), label=f"used[{b}]")
            if self.identical and b + 1 < bins:
                model.add_constraint(y[b] >= y[b + 1])
        model.minimize(dot(self.costs.tolist(), y))
        return model

    def _qubo(self, x, y, penalty):
        sizes = integer_array(self.sizes, "sizes (integers for the QUBO formulation)")
        keys = list(x)
        variables = list(x.values()) + y
        bin_base = len(keys)
        if penalty is None:
            # Any packing costs at most the positive bin costs and at least the negative ones;
            # every violation costs the weight.
            penalty = dyadic_penalty(math.fsum(np.abs(self.costs)))
        groups, coefficients, targets = [], [], []
        for i in range(len(sizes)):
            members = [k for k, (item, _) in enumerate(keys) if item == i]
            groups.append(members), coefficients.append(np.ones(len(members))), targets.append(1.0)
        load_groups, load_coefficients, capacity_penalties = [], [], []
        for b in range(len(self.capacities)):
            members = [k for k, (_, bin_) in enumerate(keys) if bin_ == b]
            for d in range(sizes.shape[1]):
                capacity_penalties.append(binary_budget_penalty(
                    [variables[k] for k in members], sizes[[keys[k][0] for k in members], d],
                    self.capacities[b, d], penalty, name=f"capacity,{b},{d}",
                ))
        for b in np.flatnonzero(self.costs < 0):
            # A negative cost is a credit for using the bin, so an empty bin must stay closed:
            # sum_i x_ib = y_b + t with t in 0..n_b-1.
            members = [k for k, (_, bin_) in enumerate(keys) if bin_ == b]
            bits = slack_weights(len(members) - 1) if members else []
            start = len(variables)
            variables += [Binary(f"u[{b},{k}]") for k in range(len(bits))]
            load_groups.append(np.array([*members, *range(start, len(variables)), bin_base + b], dtype=np.int64))
            load_coefficients.append(np.array([*[1.0] * len(members), *(-w for w in bits), -1.0], dtype=float))
        # A packed item marks its bin used: x_ib (1 - y_b).
        linking = np.array([[k, bin_base + bin_] for k, (_, bin_) in enumerate(keys)], dtype=np.int64).reshape(-1, 2)
        energy = binary_energy(variables, (np.concatenate((linking[:, 0], bin_base + np.arange(len(y)))),
                                           np.concatenate((np.full(len(linking), penalty), self.costs))),
                               (linking[:, 0], linking[:, 1], np.full(len(linking), -penalty)))
        energy = energy + squared_penalty(variables, groups, coefficients, targets, penalty)
        energy = energy + squared_penalty(variables, load_groups, load_coefficients, [0.0] * len(load_groups), penalty)
        model = Model("bin_packing")
        model.minimize(energy + quicksum(capacity_penalties))
        return model

    def _decode(self, values, result):
        items, bins = len(self.sizes), len(self.capacities)
        contents, violations = {}, []
        for i in range(items):
            chosen = [b for b in range(bins) if values.get(f"x[{i},{b}]", 0) > 0.5]
            if len(chosen) != 1:
                violations.append(f"Item {i} is in {len(chosen)} bins")
            for b in chosen:
                contents.setdefault(b, []).append(i)
        for b, members in contents.items():
            for d, capacity in enumerate(self.capacities[b]):
                sizes = self.sizes[members, d]
                load = math.fsum(sizes)
                if budget_exceeded(sizes, float(capacity), load):
                    violations.append(f"Bin {b} load {load:.17g} exceeds its capacity {capacity:.17g}")
        used = sorted(contents)
        return BinPackingSolution(math.fsum(self.costs[used]), tuple(violations), result,
                                  {b: contents[b] for b in used})
