"""Protein design and side-chain packing: the global minimum-energy rotamer conformation."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from ...opt_modeller import Binary, Continuous, Model, quicksum
from .._base import Solution, Template, polynomial, real_array, strictly_above


@dataclass(frozen=True)
class RotamerSolution(Solution):
    """``rotamers`` maps each position to its chosen rotamer; ``objective`` is the total
    self, pair and three-body energy."""

    rotamers: dict


class ProteinDesignOptimization(Template):
    """Choose one rotamer at every designable position to minimize the total energy (the
    global minimum-energy conformation, GMEC).

    ``rotamers`` maps each position to its candidate rotamers (labels such as
    ``("LEU", 3)``, so sequence design and side-chain packing are the same problem).
    ``self_energies[i]`` gives each rotamer's energy with the fixed backbone,
    ``pair_energies[(i, j)]`` the rotamer-by-rotamer interaction matrix of positions ``i``
    and ``j``, and ``triple_energies[(i, j, k)]`` optional three-body terms (higher-order
    solvation or polarization). Missing energies are zero. Pairwise problems are first
    reduced by Goldstein dead-end elimination, which removes only rotamers no optimum uses.
    """

    formulations = ("MILP", "QUBO", "HUBO")

    def __init__(self, rotamers, self_energies=None, pair_energies=None, *, triple_energies=None):
        if not hasattr(rotamers, "items") or not rotamers:
            raise ValueError("rotamers must map each position to its candidate rotamers")
        self.positions = list(rotamers)
        self.rotamers = [list(rotamers[p]) for p in self.positions]
        if any(not options for options in self.rotamers):
            empty = self.positions[[len(o) for o in self.rotamers].index(0)]
            raise ValueError(f"Position {empty!r} has no rotamers")
        index = {p: i for i, p in enumerate(self.positions)}
        sizes = [len(o) for o in self.rotamers]
        self.single = [np.zeros(s) for s in sizes]
        for p, values in (self_energies or {}).items():
            if p in index:
                row = real_array(values, f"self energies of position {p!r}", ndim=1)
                if len(row) != sizes[index[p]]:
                    raise ValueError(f"Position {p!r} needs one self energy per rotamer ({sizes[index[p]]})")
                self.single[index[p]] = row

        def table(key, values, order):
            if any(q not in index for q in key):
                return None  # energies with positions outside the design are unused
            if len(set(key)) != order:
                raise ValueError(f"Energy term {key!r} must join {order} different positions")
            positions = tuple(index[q] for q in key)
            array = real_array(values, f"energies of {key!r}", ndim=order)
            if array.shape != tuple(sizes[i] for i in positions):
                raise ValueError(f"Energies of {key!r} must have shape {tuple(sizes[i] for i in positions)}")
            # Store with positions in increasing order.
            permutation = np.argsort(positions)
            return tuple(positions[i] for i in permutation), np.transpose(array, permutation)

        self.pairs, self.triples = {}, {}
        for key, values in (pair_energies or {}).items():
            entry = table(tuple(key), values, 2)
            if entry:
                self.pairs[entry[0]] = self.pairs.get(entry[0], 0) + entry[1]
        for key, values in (triple_energies or {}).items():
            entry = table(tuple(key), values, 3)
            if entry:
                self.triples[entry[0]] = self.triples.get(entry[0], 0) + entry[1]
        self.alive = self._dead_end_elimination() if not self.triples else [np.ones(s, dtype=bool) for s in sizes]

    def _pair(self, i, j):
        """Return the ``(rotamers of i) x (rotamers of j)`` energy matrix, or ``None``."""

        if (i, j) in self.pairs:
            return self.pairs[i, j]
        return self.pairs[j, i].T if (j, i) in self.pairs else None

    def _dead_end_elimination(self):
        """Goldstein singles: drop rotamer r of i when some t of i is better whatever the
        other positions choose, ``E(r) - E(t) + sum_j min_s [E(r, s) - E(t, s)] > 0``."""

        alive = [np.ones(len(o), dtype=bool) for o in self.rotamers]
        neighbours = [[j for j in range(len(self.positions)) if j != i and self._pair(i, j) is not None]
                      for i in range(len(self.positions))]
        changed = True
        while changed:
            changed = False
            for i in range(len(self.positions)):
                live = np.flatnonzero(alive[i])
                if len(live) < 2:
                    continue
                single = self.single[i][live]
                tables = [self._pair(i, j)[np.ix_(live, alive[j])] for j in neighbours[i]]
                with np.errstate(over="ignore", invalid="ignore"):
                    gap = single[:, None] - single[None, :]
                    for energies in tables:
                        gap += (energies[:, None, :] - energies[None, :, :]).min(axis=2)
                scale = max(float(np.abs(table).max()) for table in (single, *tables))
                allowance = math.ulp(scale) * (4 * (len(tables) + 1) ** 2)
                eliminated = np.zeros(len(live), dtype=bool)
                for r, t in zip(*np.nonzero((gap > 0) | (np.abs(gap) <= allowance) | ~np.isfinite(gap))):
                    if r == t or eliminated[r]:
                        continue
                    if not math.isfinite(gap[r, t]) or gap[r, t] <= allowance:
                        exact = Fraction(float(single[r])) - Fraction(float(single[t]))
                        exact += sum(min(Fraction(float(left)) - Fraction(float(right))
                                         for left, right in zip(table[r], table[t])) for table in tables)
                        eliminated[r] = exact > 0
                    else:
                        eliminated[r] = True
                dead = live[eliminated]
                if len(dead):
                    alive[i][dead] = False
                    changed = True
        return alive

    def _variables(self):
        return {(i, r): Binary(f"x[{i},{r}]") for i, live in enumerate(self.alive) for r in np.flatnonzero(live)}

    def _greedy(self):
        """Return the energy of each position's best live rotamer by self energy."""

        choice = [int(np.flatnonzero(live)[np.argmin(self.single[i][live])]) for i, live in enumerate(self.alive)]
        return self._energy(choice)

    def _energy(self, choice):
        value = [self.single[i][r] for i, r in enumerate(choice)]
        value += [E[choice[i], choice[j]] for (i, j), E in self.pairs.items()]
        value += [E[choice[i], choice[j], choice[k]] for (i, j, k), E in self.triples.items()]
        return math.fsum(value)

    def _source(self, formulation):
        # Three-body energies are cubic, so the QUBO and Ising forms quadratize the HUBO model.
        if self.triples and formulation in {"QUBO", "ISING"}:
            return "HUBO"
        return super()._source(formulation)

    def _build(self, formulation, penalty):
        if formulation == "MILP":
            x = self._variables()
            groups = [[x[i, r] for r in np.flatnonzero(live)] for i, live in enumerate(self.alive)]
            return self._milp(Model("protein_design"), x, groups)
        return self._domain_wall(penalty)

    def _domain_wall(self, penalty):
        """Return the penalty model in the domain-wall encoding.

        Position i with R live rotamers has R - 1 binaries d[i,0..R-2], read as a wall
        1...10...0: rotamer k is chosen when d[i,k-1] = 1 and d[i,k] = 0 (with d[i,-1] = 1
        and d[i,R-1] = 0), so x[i,k] = d[i,k-1] - d[i,k]. Each broken wall (a 1 after a 0)
        costs the penalty, so every valid assignment is one conformation. Annealers move
        between rotamers with one flip here, where one-hot needs two.
        """

        live = [np.flatnonzero(alive) for alive in self.alive]
        d = [[Binary(f"d[{i},{k}]") for k in range(len(rows) - 1)] for i, rows in enumerate(live)]
        # Energies in the walls: x = e0 + D d, where D^T v is the difference of v.
        constants = []
        linear = [np.zeros(len(rows) - 1) for rows in live]
        quadratic, cubic = {}, []

        def add(positions, table):
            # Expand prod_a (e0 + D_a d_a) over the subsets of positions that take D.
            for chosen in itertools.product((False, True), repeat=len(positions)):
                block = table
                for axis, take in enumerate(chosen):
                    block = np.diff(block, axis=axis) if take else block.take([0], axis=axis)
                block = block.reshape([b for b, take in zip(block.shape, chosen) if take])
                walls = [positions[a] for a, take in enumerate(chosen) if take]
                if not walls:
                    constants.append(float(block))
                elif len(walls) == 1:
                    linear[walls[0]] += block
                elif len(walls) == 2:
                    quadratic[tuple(walls)] = quadratic.get(tuple(walls), 0.0) + block
                else:
                    cubic.append((tuple(walls), block))

        for i, energies in enumerate(self.single):
            add((i,), energies[live[i]])
        for (i, j), E in self.pairs.items():
            add((i, j), E[np.ix_(live[i], live[j])])
        for (i, j, k), E in self.triples.items():
            add((i, j, k), E[np.ix_(live[i], live[j], live[k])])
        constant = math.fsum(constants)

        terms = [(float(c), (d[i][a],)) for i, row in enumerate(linear) for a, c in enumerate(row) if c]
        for (i, j), block in quadratic.items():
            terms += [(float(block[a, b]), (d[i][a], d[j][b])) for a, b in zip(*np.nonzero(block))]
        for (i, j, k), block in cubic:
            terms += [(float(block[a, b, c]), (d[i][a], d[j][b], d[k][c])) for a, b, c in zip(*np.nonzero(block))]
        if penalty is None:
            # A feasible conformation bounds the optimum; no wall assignment scores below the
            # constant plus the negative terms; each broken wall costs the weight.
            penalty = strictly_above(self._greedy(), constant + math.fsum(min(c, 0.0) for c, _ in terms))
        for walls in d:
            for upper, lower in zip(walls, walls[1:]):
                # penalty * d[k+1] * (1 - d[k]) charges a 1 after a 0.
                terms += [(penalty, (lower,)), (-penalty, (upper, lower))]
        model = Model("protein_design")
        model.minimize(polynomial(terms, constant))
        return model

    def _milp(self, model, x, groups):
        for i, members in enumerate(groups):
            model.add_constraint(quicksum(members) == 1, label=f"position[{i}]")
        if all(len(members) == 1 for members in groups):
            model.minimize(self._energy([int(np.flatnonzero(live)[0]) for live in self.alive]))
            return model
        needed = set(self.pairs) | {pair for i, j, k in self.triples for pair in ((i, j), (i, k), (j, k))}
        y, cost = {}, [float(self.single[i][r]) * v for (i, r), v in x.items() if self.single[i][r]]
        for i, j in sorted(needed):
            live_i, live_j = np.flatnonzero(self.alive[i]), np.flatnonzero(self.alive[j])
            E = self._pair(i, j)
            for r in live_i:
                for s in live_j:
                    y[i, j, r, s] = Continuous(f"y[{i},{j},{r},{s}]", 0.0, 1.0)
                    if E is not None and E[r, s]:
                        cost.append(float(E[r, s]) * y[i, j, r, s])
            # Marginals: the pair's joint choice agrees with each position's choice.
            for r in live_i:
                model.add_constraint(quicksum(y[i, j, r, s] for s in live_j) == x[i, r])
            for s in live_j:
                model.add_constraint(quicksum(y[i, j, r, s] for r in live_i) == x[j, s])
        for (i, j, k), E in self.triples.items():
            live = [np.flatnonzero(self.alive[q]) for q in (i, j, k)]
            z = {rst: Continuous(f"z[{i},{j},{k},{rst[0]},{rst[1]},{rst[2]}]", 0.0, 1.0) for rst in itertools.product(*live)}
            cost += [float(E[rst]) * v for rst, v in z.items() if E[rst]]
            for r, s in itertools.product(live[0], live[1]):
                model.add_constraint(quicksum(z[r, s, t] for t in live[2]) == y[i, j, r, s])
            for r, t in itertools.product(live[0], live[2]):
                model.add_constraint(quicksum(z[r, s, t] for s in live[1]) == y[i, k, r, t])
            for s, t in itertools.product(live[1], live[2]):
                model.add_constraint(quicksum(z[r, s, t] for r in live[0]) == y[j, k, s, t])
        model.minimize(quicksum(cost))
        return model

    def _decode(self, values, result):
        choice, violations = [], []
        for i, alive in enumerate(self.alive):
            live = [int(r) for r in np.flatnonzero(alive)]
            if f"x[{i},{live[0]}]" in values:  # the one-hot MILP form
                chosen = [r for r in live if values[f"x[{i},{r}]"] > 0.5]
                if len(chosen) != 1:
                    violations.append(f"Position {self.positions[i]!r} has {len(chosen)} rotamers")
            else:
                wall = [1, *(values[f"d[{i},{k}]"] for k in range(len(live) - 1)), 0]
                # A valid wall steps down once; a broken one steps down at least twice.
                chosen = [r for k, r in enumerate(live) if wall[k] > wall[k + 1]]
                if len(chosen) != 1:
                    violations.append(f"Position {self.positions[i]!r} is not assigned exactly one rotamer")
            choice.append(chosen[0] if len(chosen) == 1 else None)
        energy = self._energy(choice) if not violations else math.nan
        rotamers = {p: self.rotamers[i][r] for i, (p, r) in enumerate(zip(self.positions, choice)) if r is not None}
        return RotamerSolution(energy, tuple(violations), result, rotamers)
