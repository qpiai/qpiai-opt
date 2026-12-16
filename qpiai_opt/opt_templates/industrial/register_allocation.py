"""Compiler register allocation with spilling, coalescing, register classes and precolouring."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ...opt_modeller import Binary, Continuous, Model, quicksum
from .._base import Solution, Template, binary_energy, finite_real, squared_penalty, strictly_above


@dataclass(frozen=True)
class AllocationSolution(Solution):
    """``registers`` maps each variable kept in a register to it, ``spilled`` lists the
    variables kept in memory and ``coalesced`` the moves whose ends share a register.
    ``objective`` is the spill cost plus the weight of the moves that remain."""

    registers: dict
    spilled: list
    coalesced: list


class RegisterAllocation(Template):
    """Assign program variables (virtual registers) to physical registers so that variables
    live at the same time never share one, spilling to memory at least cost.

    ``registers`` is the number of registers or their names. Interference comes from
    ``live_ranges``, mapping each variable to an interval ``(start, end)`` (end exclusive) or
    a list of them, and from ``interference``, pairs of variables that may not share a
    register. ``spill_costs`` maps variables to the cost of keeping them in memory (default 1;
    ``inf`` means the variable needs a register). ``moves`` lists copies ``(a, b)`` or
    ``(a, b, weight)``: a move disappears when both ends get the same register, otherwise it
    costs its weight (default 1). ``allowed`` maps variables to their register class (the
    registers they may use) and ``precolored`` maps variables to a required register.
    """

    formulations = ("MILP", "QUBO")

    def __init__(self, registers, *, live_ranges=None, interference=None, spill_costs=None, moves=None,
                 allowed=None, precolored=None):
        if isinstance(registers, (int, np.integer)) and not isinstance(registers, bool):
            if registers < 0:
                raise ValueError("registers must be a count of at least 0 or a list of names")
            self.registers = list(range(int(registers)))
        else:
            self.registers = list(registers)
            if len(set(self.registers)) != len(self.registers):
                raise ValueError("Register names must be distinct")
        regs = {r: i for i, r in enumerate(self.registers)}
        moves = [tuple(m) for m in (moves or [])]
        interference = list(interference or [])
        if any(len(m) not in (2, 3) for m in moves):
            raise ValueError("Each move must be (a, b) or (a, b, weight)")
        names = [*(live_ranges or {}), *(v for pair in (interference or []) for v in pair),
                 *(v for m in moves for v in m[:2]), *(spill_costs or {}), *(allowed or {}), *(precolored or {})]
        self.variables = list(dict.fromkeys(names))
        index = {v: i for i, v in enumerate(self.variables)}
        n = len(self.variables)

        edges = set()
        for pair in interference or []:
            a, b = tuple(pair)
            if a != b:
                edges.add((min(index[a], index[b]), max(index[a], index[b])))
        intervals = []
        for v, ranges in (live_ranges or {}).items():
            ranges = [ranges] if len(ranges) == 2 and not hasattr(ranges[0], "__len__") else list(ranges)
            for interval in ranges:
                if len(interval) != 2:
                    raise ValueError(f"Live range {interval!r} of {v!r} must be (start, end)")
                start, end = finite_real(interval[0], "live range start"), finite_real(interval[1], "live range end")
                if start > end:
                    raise ValueError(f"Live range {interval!r} of {v!r} ends before it starts")
                if start < end:
                    intervals.append((start, end, index[v]))
        # Sweep: a range interferes with every range still live when it starts.
        intervals.sort()
        live = []
        for start, end, v in intervals:
            live = [(e, u) for e, u in live if e > start]
            edges |= {(min(u, v), max(u, v)) for _, u in live if u != v}
            live.append((end, v))
        self.edges = sorted(edges)

        self.spill = np.ones(n)
        for v, cost in (spill_costs or {}).items():
            self.spill[index[v]] = math.inf if cost == math.inf else finite_real(cost, f"spill cost of {v!r}", nonnegative=True)
        self.choices = [list(range(len(self.registers))) for _ in range(n)]
        for v, members in (allowed or {}).items():
            members = list(members)
            unknown = [r for r in members if r not in regs]
            if unknown:
                raise ValueError(f"Variable {v!r} may use unknown register {unknown[0]!r}")
            self.choices[index[v]] = sorted({regs[r] for r in members})
        for v, r in (precolored or {}).items():
            if r not in regs or regs[r] not in self.choices[index[v]]:
                raise ValueError(f"Variable {v!r} is precoloured with {r!r}, a register it may not use")
            self.choices[index[v]] = [regs[r]]
            self.spill[index[v]] = math.inf
        self.precolored = {index[v] for v in (precolored or {})}
        for u, v in self.edges:
            if u in self.precolored and v in self.precolored and self.choices[u] == self.choices[v]:
                raise ValueError(f"Interfering variables {self.variables[u]!r} and {self.variables[v]!r} are precoloured "
                                 "with the same register")
        stuck = [self.variables[v] for v in range(n) if not self.choices[v] and math.isinf(self.spill[v])]
        if stuck:
            raise ValueError(f"Variable {stuck[0]!r} needs a register but may use none")
        merged = {}
        for m in moves:
            a, b = index[m[0]], index[m[1]]
            weight = finite_real(m[2] if len(m) == 3 else 1.0, "move weight", nonnegative=True)
            if a != b and weight:
                key = (min(a, b), max(a, b))
                merged[key] = merged.get(key, 0.0) + weight
        self.moves = [(a, b, w) for (a, b), w in merged.items()]

    def _shared(self, a, b):
        return sorted(set(self.choices[a]) & set(self.choices[b]))

    def _build(self, formulation, penalty):
        n = len(self.variables)
        keys = [(v, r) for v in range(n) for r in self.choices[v]]
        slot = {key: i for i, key in enumerate(keys)}
        x = [Binary(f"x[{v},{r}]") for v, r in keys]
        spillable = [v for v in range(n) if np.isfinite(self.spill[v])]
        model = Model("register_allocation")
        if formulation == "MILP":
            for v in range(n):
                if self.choices[v]:
                    held = quicksum(x[slot[v, r]] for r in self.choices[v])
                    model.add_constraint(held <= 1 if v in spillable else held == 1, label=f"assign[{v}]")
            for u, v in self.edges:
                for r in self._shared(u, v):
                    model.add_constraint(x[slot[u, r]] + x[slot[v, r]] <= 1)
            cost = [float(self.spill[v]) * (1 - quicksum(x[slot[v, r]] for r in self.choices[v])) for v in spillable if self.spill[v]]
            for j, (a, b, w) in enumerate(self.moves):
                # c[r] = 1 only when both ends hold register r: the move is coalesced.
                together = []
                for r in self._shared(a, b):
                    c = Continuous(f"c[{j},{r}]", 0.0, 1.0)
                    model.add_constraint(c <= x[slot[a, r]])
                    model.add_constraint(c <= x[slot[b, r]])
                    together.append(c)
                cost.append(w * (1 - quicksum(together)))
            model.minimize(quicksum(cost))
            return model
        spill = {v: len(x) + i for i, v in enumerate(spillable)}
        variables = x + [Binary(f"s[{v}]") for v in spillable]
        linear = [(spill[v], float(self.spill[v])) for v in spillable]
        quadratic = [(slot[a, r], slot[b, r], -w) for a, b, w in self.moves for r in self._shared(a, b)]
        constant = math.fsum(w for *_, w in self.moves)
        if penalty is None:
            # Spilling everything spillable and keeping every move bounds the optimum from
            # above; no state scores below the negative terms; violations cost the weight.
            upper = math.fsum(self.spill[spillable]) + constant
            lower = constant + math.fsum(c for *_, c in quadratic)
            penalty = strictly_above(upper, lower)
        conflicts = [(slot[u, r], slot[v, r], penalty) for u, v in self.edges for r in self._shared(u, v)]
        pairs = np.array(quadratic + conflicts, dtype=float).reshape(-1, 3)
        energy = binary_energy(variables, (np.array([i for i, _ in linear], dtype=np.int64), np.array([c for _, c in linear])),
                               (pairs[:, 0].astype(np.int64), pairs[:, 1].astype(np.int64), pairs[:, 2]), constant)
        groups = [np.array([slot[v, r] for r in self.choices[v]] + ([spill[v]] if v in spill else []), dtype=np.int64)
                  for v in range(n)]
        energy = energy + squared_penalty(variables, groups, [np.ones(len(g)) for g in groups], [1.0] * n, penalty)
        model.minimize(energy)
        return model

    def _decode(self, values, result):
        assigned, violations = {}, []
        for v in range(len(self.variables)):
            chosen = [r for r in self.choices[v] if values[f"x[{v},{r}]"] > 0.5]
            if len(chosen) > 1:
                violations.append(f"Variable {self.variables[v]!r} holds {len(chosen)} registers")
            if chosen:
                assigned[v] = chosen[0]
        return self.evaluate({self.variables[v]: self.registers[r] for v, r in assigned.items()}, result, violations)

    def evaluate(self, registers, result=None, violations=()):
        """Return the solution for ``registers`` (variable to register; others spilled)."""

        index = {v: i for i, v in enumerate(self.variables)}
        regs = {r: i for i, r in enumerate(self.registers)}
        assigned = {index[v]: regs[r] for v, r in registers.items()}
        violations = list(violations)
        violations += [f"Variable {self.variables[v]!r} may not use register {self.registers[r]!r}"
                       for v, r in assigned.items() if r not in self.choices[v]]
        violations += [f"Interfering variables {self.variables[u]!r} and {self.variables[v]!r} share register "
                       f"{self.registers[assigned[u]]!r}" for u, v in self.edges
                       if u in assigned and v in assigned and assigned[u] == assigned[v]]
        spilled = [v for v in range(len(self.variables)) if v not in assigned]
        violations += [f"Variable {self.variables[v]!r} needs a register" for v in spilled if math.isinf(self.spill[v])]
        coalesced = [(a, b) for a, b, _ in self.moves if a in assigned and b in assigned and assigned[a] == assigned[b]]
        cost = math.fsum([*(self.spill[v] for v in spilled if np.isfinite(self.spill[v])),
                          *(w for a, b, w in self.moves if (a, b) not in coalesced)])
        return AllocationSolution(cost, tuple(violations), result,
                                  {self.variables[v]: self.registers[r] for v, r in assigned.items()},
                                  [self.variables[v] for v in spilled],
                                  [(self.variables[a], self.variables[b]) for a, b in coalesced])
