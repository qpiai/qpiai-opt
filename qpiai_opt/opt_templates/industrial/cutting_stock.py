"""One-dimensional cutting stock: cut ordered pieces from stock lengths at least cost."""

from __future__ import annotations

import math
from collections import Counter, deque
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from ...opt_modeller import Binary, Integer, Model, quicksum
from .._base import Solution, Template, finite_real, real_array

# Relative allowance for rounding in sums of the input data: it never hides a whole
# unit of data below 1e12, where a larger allowance would let real excesses pass.
_MAX_GRID = 200_000  # largest scaled stock length the arc-flow model is built for
_MAX_EXACT = 10 ** 9  # largest scaled stock length modelled with integer lengths


@dataclass(frozen=True)
class CuttingSolution(Solution):
    """``patterns`` lists ``(stock, pieces, count)``: ``count`` stock items of type ``stock``
    each cut into ``pieces`` (piece labels); ``rolls`` counts the stock used per type and
    ``trim`` is the total length left over. ``objective`` is the stock cost."""

    patterns: list
    rolls: dict
    trim: float


def _labelled(values, name, labels=None):
    """Return ``(labels, array)`` from a mapping or a sequence (labels are positions)."""

    if hasattr(values, "items"):
        keys = list(values) if labels is None else labels
        missing = [key for key in keys if key not in values]
        if missing:
            raise ValueError(f"{name} has no value for {missing[0]!r}")
        return keys, real_array([values[key] for key in keys], name, ndim=1, allow_infinite=True)
    array = real_array(values, name, allow_infinite=True)
    if array.ndim == 0:
        count = 1 if labels is None else len(labels)
        return (list(range(count)) if labels is None else labels), np.full(count, float(array))
    if array.ndim != 1 or (labels is not None and len(array) != len(labels)):
        raise ValueError(f"{name} must be one value or one per entry")
    return (list(range(len(array))) if labels is None else labels), array


class CuttingStockOptimization(Template):
    """Cut pieces of given lengths from stock lengths (bars, rolls, coils, boards) to meet
    demand at least cost.

    ``lengths`` and ``demands`` give each piece type's length and ordered quantity (two
    sequences, or two mappings keyed by piece label). ``stock_lengths`` is one length or
    several stock types (a sequence or a mapping keyed by stock label); ``stock_costs``
    defaults to 1 per stock item with one stock type (fewest rolls) and to the stock length
    with several (least material). ``stock_available`` limits the stock of each type
    (unlimited by default). ``kerf`` is the width every cut removes; a cut at the very end
    of the stock is not needed. Pieces beyond the demand may be cut (overproduction is
    allowed).

    The model uses arc flow when the exact length grid is small and an assignment
    (Kantorovich) formulation otherwise. Fine grids use integer carries to keep
    length constraints within the solver's numerical range.
    """

    formulations = ("MILP",)

    def __init__(self, lengths, demands, stock_lengths, *, stock_costs=None, stock_available=None, kerf=0.0):
        self.pieces, self.lengths = _labelled(lengths, "lengths")
        _, demands = _labelled(demands, "demands", self.pieces)
        if not np.isfinite(self.lengths).all() or (self.lengths <= 0).any():
            raise ValueError("Piece lengths must be positive finite numbers")
        if not np.isfinite(demands).all() or (demands < 0).any() or (demands != np.round(demands)).any():
            raise ValueError("Demands must be non-negative whole numbers")
        if (demands >= 2**63).any():
            raise ValueError("Demands must be smaller than 2**63")
        self.demands = demands.astype(np.int64)
        self.stocks, self.stock_lengths = _labelled(stock_lengths, "stock_lengths")
        if not len(self.stock_lengths) or not np.isfinite(self.stock_lengths).all() or (self.stock_lengths <= 0).any():
            raise ValueError("Stock lengths must contain at least one positive finite number")
        default = 1.0 if len(self.stocks) == 1 else self.stock_lengths
        _, costs = _labelled(default if stock_costs is None else stock_costs, "stock_costs", self.stocks)
        if not np.isfinite(costs).all() or (costs < 0).any():
            raise ValueError("Stock costs must be non-negative finite numbers")
        self.costs = costs
        available = np.full(len(self.stocks), math.inf) if stock_available is None else \
            _labelled(stock_available, "stock_available", self.stocks)[1]
        if np.isnan(available).any() or (available < 0).any() or (np.isfinite(available) & (available != np.round(available))).any():
            raise ValueError("stock_available must hold non-negative whole numbers")
        self.available = available
        self.kerf = finite_real(kerf, "kerf", nonnegative=True)
        # n pieces fit a stock of length W when sum(length) + (n - 1) * kerf <= W.
        self.fits = self.lengths[:, None] <= self.stock_lengths[None, :]
        unplaceable = [self.pieces[i] for i in np.flatnonzero(~self.fits.any(axis=1) & (self.demands > 0))]
        if unplaceable:
            raise ValueError(f"Piece {unplaceable[0]!r} is longer than every stock length")
        kerf = Fraction(self.kerf)
        lengths = [Fraction(float(length)) + kerf for length in (*self.lengths, *self.stock_lengths)]
        denominator = max(value.denominator for value in lengths)
        widths = [value.numerator * (denominator // value.denominator) for value in lengths]
        unit = math.gcd(*widths)
        widths = [value // unit for value in widths]
        self.widths, self.stock_widths = widths[:len(self.pieces)], widths[len(self.pieces):]
        self.length_unit = Fraction(unit, denominator)
        self.arc_flow = max(self.stock_widths) <= _MAX_GRID

    def _bound(self, s):
        """Return the most stock items of type ``s`` worth using."""

        pieces = sum(map(int, self.demands[self.fits[:, s]]))
        return int(min(self.available[s], pieces))

    def _build(self, formulation, penalty):
        return self._arc_flow() if self.arc_flow else self._assignment()

    def _arc_flow(self):
        model = Model("cutting_stock")
        width, capacities = self.widths, self.stock_widths
        produced = [[] for _ in self.pieces]
        cost = []
        for s in range(len(self.stocks)):
            rolls = self._bound(s)
            capacity = int(capacities[s])
            # Item arcs in non-increasing length order, at most the demand of each in a row.
            positions, arcs = {0}, set()
            for i in sorted(np.flatnonzero(self.fits[:, s] & (self.demands > 0)), key=lambda i: (-width[i], i)):
                added = set()
                for p in sorted(positions):
                    q = p
                    for _ in range(int(self.demands[i])):
                        if q + width[i] > capacity:
                            break
                        arcs.add((q, q + width[i], int(i)))
                        q += width[i]
                        added.add(q)
                positions |= added
            arcs = sorted(arcs)
            losses = sorted(p for p in positions if p < capacity)
            used = Integer(f"z[{s}]", 0, rolls)
            flow = {arc: Integer(f"f[{s},{arc[0]},{arc[1]},{arc[2]}]", 0, int(min(self.demands[arc[2]], rolls)))
                    for arc in arcs}
            loss = {p: Integer(f"w[{s},{p}]", 0, rolls) for p in losses}
            into, out = {}, {}
            for (p, q, i), f in flow.items():
                out.setdefault(p, []).append(f)
                into.setdefault(q, []).append(f)
                produced[i].append(f)
            for p, f in loss.items():
                out.setdefault(p, []).append(f)
                into.setdefault(capacity, []).append(f)
            for p in sorted(positions | {capacity}):
                balance = quicksum(into.get(p, [])) - quicksum(out.get(p, []))
                target = -used if p == 0 else used if p == capacity else 0
                model.add_constraint(balance == target, label=f"flow[{s},{p}]")
            if self.costs[s]:
                cost.append(float(self.costs[s]) * used)
        for i, arcs in enumerate(produced):
            if self.demands[i]:
                model.add_constraint(quicksum(arcs) >= int(self.demands[i]), label=f"demand[{i}]")
        model.minimize(quicksum(cost))
        return model

    def _assignment(self):
        model = Model("cutting_stock")
        width, capacities = self.widths, self.stock_widths
        produced = [[] for _ in self.pieces]
        cost = []
        for s in range(len(self.stocks)):
            rolls = self._bound(s)
            previous = None
            for r in range(rolls):
                y = Binary(f"y[{s},{r}]")
                limits = {i: min(int(self.demands[i]), capacities[s] // width[i])
                          for i in np.flatnonzero(self.fits[:, s] & (self.demands > 0))}
                x = {i: Integer(f"x[{s},{r},{i}]", 0, count) for i, count in limits.items()}
                self._constrain_length(model, x, limits, y, s, r)
                if previous is not None:
                    model.add_constraint(previous >= y)  # use stock items in order
                previous = y
                for i, v in x.items():
                    produced[i].append(v)
                if self.costs[s]:
                    cost.append(float(self.costs[s]) * y)
        for i, parts in enumerate(produced):
            if self.demands[i]:
                model.add_constraint(quicksum(parts) >= int(self.demands[i]), label=f"demand[{i}]")
        model.minimize(quicksum(cost))
        return model

    def _constrain_length(self, model, pieces, limits, used, stock, roll):
        capacity = self.stock_widths[stock]
        label = f"length[{stock},{roll}]"
        if capacity <= _MAX_EXACT:
            model.add_constraint(quicksum(self.widths[i] * v for i, v in pieces.items()) <= capacity * used,
                                 label=label)
            return

        # Exact integer length balance with slack. Carrying between digits keeps
        # matrix coefficients small even when the common length grid is very fine.
        base = 2**16
        carry, position = 0, 0
        widths = {i: self.widths[i] for i in pieces}
        carry_limit = sum(limits.values()) + 1
        while capacity:
            capacity, digit = divmod(capacity, base)
            contributions = [carry, Integer(f"trim[{stock},{roll},{position}]", 0, base - 1)]
            for i, variable in pieces.items():
                widths[i], amount = divmod(widths[i], base)
                if amount:
                    contributions.append(amount * variable)
            carry = Integer(f"carry[{stock},{roll},{position}]", 0, carry_limit) if capacity else 0
            model.add_constraint(quicksum(contributions) == digit * used + base * carry,
                                 label=f"{label}_{position}")
            position += 1

    def _cuts(self, values):
        """Yield ``(stock type, piece indices, multiplicity)`` for the used patterns."""

        if not self.arc_flow:
            for s in range(len(self.stocks)):
                for r in range(self._bound(s)):
                    if values[f"y[{s},{r}]"] > 0.5:
                        pieces = []
                        for i in range(len(self.pieces)):
                            pieces += [i] * int(round(values.get(f"x[{s},{r},{i}]", 0)))
                        yield s, pieces, 1
            return
        flows, losses = {}, []
        for name, value in values.items():
            if not name.startswith(("f[", "w[", "z[")):
                continue
            count = round(value)
            if count < 0 or abs(value - count) > 1e-6:
                raise ValueError(f"Cutting-stock flow {name!r} must be a non-negative whole number")
            if not count:
                continue
            if name.startswith("f["):
                s, p, q, i = (int(part) for part in name[2:-1].split(","))
                if not 0 <= s < len(self.stocks) or not 0 <= i < len(self.pieces) or q - p != self.widths[i] or not 0 <= p < q <= self.stock_widths[s]:
                    raise ValueError(f"Cutting-stock result contains an invalid piece arc {name!r}")
                flows.setdefault(s, {}).setdefault(p, deque()).append([q, i, count])
            elif name.startswith("w["):
                s, p = (int(part) for part in name[2:-1].split(","))
                if not 0 <= s < len(self.stocks) or not 0 <= p < self.stock_widths[s]:
                    raise ValueError(f"Cutting-stock result contains an invalid trim arc {name!r}")
                losses.append((s, p, count))
        for s, p, count in losses:
            flows.setdefault(s, {}).setdefault(p, deque()).append([None, None, count])
        for s in range(len(self.stocks)):
            graph = flows.get(s, {})
            remaining = int(round(values.get(f"z[{s}]", 0)))
            capacity = self.stock_widths[s]
            while remaining:
                p, pieces, path = 0, [], []
                while p is not None and p != capacity:
                    arcs = graph.get(p)
                    if not arcs:
                        raise ValueError("Cutting-stock result has an incomplete pattern flow")
                    step = arcs[0]
                    path.append((arcs, step))
                    p, piece, _ = step
                    if piece is not None:
                        pieces.append(piece)
                count = min(remaining, *(step[2] for _, step in path)) if path else remaining
                for arcs, step in path:
                    step[2] -= count
                    if not step[2]:
                        arcs.popleft()
                remaining -= count
                yield s, pieces, count
            if any(graph.values()):
                raise ValueError("Cutting-stock result has unused pattern flow")

    def _decode(self, values, result):
        violations = []
        made = [0] * len(self.pieces)
        used = [0] * len(self.stocks)
        patterns = Counter()
        unused_width, empty_rolls = 0, 0
        for s, pieces, count in self._cuts(values):
            used[s] += count
            for i in pieces:
                made[i] += count
            patterns[s, tuple(sorted(pieces))] += count
            width = sum(self.widths[i] for i in pieces)
            if width > self.stock_widths[s]:
                length = float(width * self.length_unit - Fraction(self.kerf))
                violations.append(f"A stock item of type {self.stocks[s]!r} is cut into {length:g}, beyond its length")
            unused_width += count * max(self.stock_widths[s] - width, 0)
            empty_rolls += count if not pieces else 0
        violations += [f"Piece {self.pieces[i]!r} is cut {made[i]} times, short of its demand {self.demands[i]}"
                       for i, demand in enumerate(self.demands) if made[i] < demand]
        violations += [f"{used[s]} stock items of type {self.stocks[s]!r} are used, more than the {int(self.available[s])} available"
                       for s, available in enumerate(self.available) if used[s] > available]
        listed = [(self.stocks[s], [self.pieces[i] for i in pieces], count)
                  for (s, pieces), count in sorted(patterns.items(), key=lambda item: (-item[1], item[0]))]
        rolls = {self.stocks[s]: int(used[s]) for s in range(len(self.stocks)) if used[s]}
        return CuttingSolution(math.fsum(self.costs * used), tuple(violations), result, listed, rolls,
                               float(unused_width * self.length_unit - empty_rolls * Fraction(self.kerf)))
