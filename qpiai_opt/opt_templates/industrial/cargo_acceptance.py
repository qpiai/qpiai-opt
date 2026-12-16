"""Cargo booking acceptance and compartment allocation on multi-leg voyages and flights."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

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
    positive_integer,
    real_array,
    squared_penalty,
)


@dataclass(frozen=True)
class CargoSolution(Solution):
    """``accepted`` maps each accepted booking to its compartment; ``objective`` is the
    accepted revenue."""

    accepted: dict


class CargoAcceptanceOptimization(Template):
    """Accept cargo bookings and allocate them to compartments to maximize revenue.

    ``revenues[b]`` is booking ``b``'s contribution and ``quantities[b]`` its size in each
    capacity dimension (weight, volume, positions, ...). ``capacities[c]`` is compartment
    ``c``'s capacity vector (one row for a single hold). ``legs[b]`` lists the legs booking
    ``b`` occupies on a multi-stop route (default: one shared leg); capacity holds on every
    leg. ``mandatory`` lists bookings that must be carried (allotments, contracts),
    ``incompatible`` pairs of bookings that may not share a compartment on a common leg
    (dangerous-goods segregation, temperature, contamination), and ``allowed[b][c]`` marks
    the compartments a booking may use.
    """

    formulations = ("MILP", "QUBO")

    def __init__(self, revenues, quantities, capacities, *, legs=None, mandatory=None, incompatible=None,
                 allowed=None):
        self.revenues = real_array(revenues, "revenues", ndim=1)
        n = len(self.revenues)
        quantities = real_array(quantities, "quantities", nonnegative=True)
        self.quantities = quantities.reshape(n, -1) if quantities.ndim == 1 else quantities
        capacities = real_array(capacities, "capacities", nonnegative=True)
        self.capacities = capacities.reshape(-1, self.quantities.shape[1]) if capacities.ndim == 1 else capacities
        if self.quantities.shape[0] != n or self.capacities.shape[1:] != self.quantities.shape[1:]:
            raise ValueError("quantities need one row per booking and capacities one entry per dimension")
        compartments = len(self.capacities)
        routes = [[0]] * n if legs is None else [list(dict.fromkeys(route)) for route in legs]
        if len(routes) != n or any(not route for route in routes):
            raise ValueError("legs must list at least one leg per booking")
        self.legs = list(dict.fromkeys(leg for route in routes for leg in route))
        index = {leg: i for i, leg in enumerate(self.legs)}
        self.uses = np.zeros((n, len(self.legs)), dtype=bool)
        for b, route in enumerate(routes):
            self.uses[b, [index[leg] for leg in route]] = True
        marks = np.ones((n, compartments)) if allowed is None else real_array(allowed, "allowed")
        if marks.shape != (n, compartments) or not np.isin(marks, (0, 1)).all():
            raise ValueError("allowed must be a bookings-by-compartments matrix of True/False (or 1/0)")
        self.allowed = marks == 1
        self.allowed &= np.all(self.quantities[:, None, :] <= self.capacities[None, :, :], axis=2)
        booking = lambda b, name: positive_integer(b, f"Each {name} booking", minimum=0)  # noqa: E731
        self.mandatory = sorted({booking(b, "mandatory") for b in (mandatory or [])})
        if any(not 0 <= b < n for b in self.mandatory):
            raise ValueError("mandatory must list booking indices")
        unplaceable = [b for b in self.mandatory if not self.allowed[b].any()]
        if unplaceable:
            raise ValueError(f"Mandatory booking {unplaceable[0]} fits in no allowed compartment")
        incompatible = [(booking(a, "incompatible"), booking(b, "incompatible")) for a, b in (incompatible or [])]
        if any(a == b or not (0 <= a < n and 0 <= b < n) for a, b in incompatible):
            raise ValueError("incompatible must pair two different booking indices")
        # Bookings never on board together cannot conflict.
        self.conflicts = sorted({(min(a, b), max(a, b)) for a, b in incompatible if (self.uses[a] & self.uses[b]).any()})
        self.pairs = np.argwhere(self.allowed)  # (booking, compartment) of each variable

    def _violations(self, accepted, repeated=(), complete=True):
        violations = [f"Booking {b} is allocated to more than one compartment" for b in repeated]
        if complete:
            violations += [f"Mandatory booking {b} is not accepted" for b in self.mandatory if b not in accepted]
        violations += [f"Booking {b} cannot use compartment {c}" for b, c in accepted.items() if not self.allowed[b, c]]
        on_board = defaultdict(list)
        for b, c in accepted.items():
            for leg in np.flatnonzero(self.uses[b]):
                on_board[leg, c].append(b)
        for (leg, c), bookings in sorted(on_board.items()):
            for d, capacity in enumerate(self.capacities[c]):
                quantities = self.quantities[bookings, d]
                load = math.fsum(quantities)
                if budget_exceeded(quantities, float(capacity), load):
                    violations.append(f"Compartment {c} carries {load:.17g} above its capacity "
                                      f"{capacity:.17g} (dimension {d}) on leg {self.legs[leg]!r}")
        violations += [f"Incompatible bookings {a} and {b} share compartment {accepted[a]}"
                       for a, b in self.conflicts if a in accepted and b in accepted and accepted[a] == accepted[b]]
        return violations

    def _greedy(self):
        """Return a feasible allocation: mandatory bookings first, then by revenue density."""

        if not len(self.capacities):
            return {}
        capacity = self.capacities.max(axis=0)
        density = self.revenues / np.maximum((self.quantities / np.maximum(capacity, 1e-300)).sum(axis=1), 1e-300)
        order = self.mandatory + [b for b in np.argsort(-density, kind="stable").tolist()
                                  if b not in set(self.mandatory) and self.revenues[b] > 0]
        accepted = {}
        for b in order:
            for c in np.flatnonzero(self.allowed[b]):
                trial = {**accepted, b: int(c)}
                if not self._violations(trial, complete=False):
                    accepted = trial
                    break
        return accepted

    def _build(self, formulation, penalty):
        n, compartments = len(self.revenues), len(self.capacities)
        booking, place = self.pairs[:, 0], self.pairs[:, 1]
        x = [Binary(f"x[{b},{c}]") for b, c in self.pairs.tolist()]
        per_booking = [np.flatnonzero(booking == b) for b in range(n)]
        mandatory = set(self.mandatory)
        rows = []  # (variable positions, coefficient row, capacity) per leg, compartment, dimension
        for leg in range(len(self.legs)):
            for c in range(compartments):
                members = np.flatnonzero((place == c) & self.uses[booking, leg])
                for d in range(self.quantities.shape[1]):
                    weights = self.quantities[booking[members], d]
                    # Only a row that no selection can exceed is left out.
                    if budget_exceeded(weights, float(self.capacities[c, d]), math.fsum(weights)):
                        rows.append((members[weights > 0], weights[weights > 0], self.capacities[c, d], (leg, c, d)))
        clashes = [(i, j) for a, b in self.conflicts for c in range(compartments)
                   for i in np.flatnonzero((booking == a) & (place == c)) for j in np.flatnonzero((booking == b) & (place == c))]
        model = Model("cargo_acceptance")
        if formulation == "MILP":
            for b, members in enumerate(per_booking):
                if len(members) > 1 or b in mandatory:
                    total = quicksum(x[i] for i in members)
                    model.add_constraint(total == 1 if b in mandatory else total <= 1, label=f"booking[{b}]")
            for members, weights, capacity, (leg, c, d) in rows:
                model.add_constraint(dot(weights.tolist(), [x[i] for i in members]) <= float(capacity),
                                     label=f"capacity[{leg},{c},{d}]")
            for i, j in clashes:
                model.add_constraint(x[i] + x[j] <= 1)
            model.maximize(dot(self.revenues[booking].tolist(), x))
            return model

        if penalty is None:
            # The optimum is at least a feasible allocation's revenue (or the sum of negative
            # revenues); no selection of variables, feasible or not, earns more than their
            # positive revenues; violations cost the weight.
            greedy = self._greedy()
            lower = math.fsum(self.revenues[list(greedy)]) if not self._violations(greedy) else math.fsum(np.minimum(self.revenues, 0))
            penalty = dyadic_penalty(max(0, math.fsum(np.maximum(self.revenues[booking], 0)) - lower))
        capacity_penalties = [binary_budget_penalty(
            [x[i] for i in members], integer_array(weights, "quantities (integers for the QUBO formulation)"),
            capacity, penalty, name=f"capacity,{leg},{c},{d}",
        ) for members, weights, capacity, (leg, c, d) in rows]
        exact = [members for b, members in enumerate(per_booking) if b in mandatory]
        once = [(i, j) for b, members in enumerate(per_booking) if b not in mandatory
                for k, i in enumerate(members) for j in members[k + 1:]]
        pairs = np.array(once + clashes, dtype=np.int64).reshape(-1, 2)
        energy = binary_energy(x, (np.arange(len(x)), self.revenues[booking]),
                               (pairs[:, 0], pairs[:, 1], np.full(len(pairs), -penalty)))
        energy = energy + squared_penalty(x, exact, [np.ones(len(m)) for m in exact], [1.0] * len(exact), -penalty)
        energy = energy - quicksum(capacity_penalties)
        model.maximize(energy)
        return model

    def _decode(self, values, result):
        accepted, repeated = {}, []
        for b, c in self.pairs.tolist():
            if values[f"x[{b},{c}]"] > 0.5:
                if b in accepted:
                    repeated.append(b)
                accepted.setdefault(b, c)
        violations = self._violations(accepted, sorted(set(repeated)))
        revenue = math.fsum(self.revenues[list(accepted)]) + math.fsum(self.revenues[repeated])
        return CargoSolution(revenue, tuple(violations), result, accepted)
