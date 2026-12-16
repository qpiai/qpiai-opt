"""Configurational ground states of alloys and solid solutions from a cluster expansion."""

from __future__ import annotations

import itertools
import math
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from ..._numeric import finite_fsum
from ...opt_modeller import Binary, Continuous, Model, quicksum
from .._base import Solution, Template, finite_real, polynomial, strictly_above

BASES = ("occupation", "spin")


def _cluster_totals(contributions):
    # Keep duplicate contributions exact until fixed sites and indicators have been
    # substituted. Distinct occupation terms can then become the same monomial.
    totals = {}
    for key, coefficient in contributions:
        previous = totals.get(key)
        totals[key] = coefficient if previous is None else Fraction(previous) + Fraction(coefficient)
    return {key: coefficient for key, coefficient in totals.items() if coefficient}


@dataclass(frozen=True)
class MaterialsConfigurationSolution(Solution):
    """``configuration`` maps each site to its species and ``composition`` counts the
    species; ``objective`` is the cluster-expansion energy (minus ``sum mu_s N_s`` with
    chemical potentials)."""

    configuration: dict
    composition: dict


class MaterialsConfigurationOptimization(Template):
    """Find the lowest-energy arrangement of species on the sites of a lattice described by
    a cluster expansion.

    ``sites`` is the number of sites or their labels; ``species`` lists the possible
    occupants (vacancies included as a species). ``interactions`` lists the effective
    cluster interactions. With ``basis="occupation"`` (any number of species) each entry is
    ``(sites, species, energy)``: the energy counts when those sites hold those species
    (a lattice-gas term). With ``basis="spin"`` (two species, the Ising form of a binary
    cluster expansion) each entry is ``(sites, energy)`` contributing ``energy * prod
    sigma_i``, with ``sigma = +1`` for ``species[0]`` and ``-1`` for ``species[1]``; an empty
    site tuple is the constant term. ``composition`` maps species to their exact site counts
    (canonical ensemble); ``chemical_potentials`` maps species to ``mu_s``, subtracting
    ``mu_s N_s`` (grand canonical). ``fixed`` maps sites to a required species.
    """

    formulations = ("MILP", "HUBO", "ISING")

    def __init__(self, sites, species, interactions, *, basis="occupation", composition=None,
                 chemical_potentials=None, fixed=None):
        self.sites = list(range(sites)) if isinstance(sites, (int, np.integer)) else list(sites)
        if len(set(self.sites)) != len(self.sites):
            raise ValueError("sites must list distinct site labels")
        self.species = list(species)
        if len(set(self.species)) != len(self.species) or len(self.species) < 2:
            raise ValueError("species must list at least two distinct species")
        if basis not in BASES:
            raise ValueError(f"basis must be one of {', '.join(map(repr, BASES))}")
        if basis == "spin" and len(self.species) != 2:
            raise ValueError("The spin basis describes binary systems; use basis='occupation' for more species")
        site = {label: i for i, label in enumerate(self.sites)}
        kind = {label: s for s, label in enumerate(self.species)}
        n, k = len(self.sites), len(self.species)

        def sites_of(cluster, entry):
            missing = [s for s in cluster if s not in site]
            if missing:
                raise ValueError(f"Interaction {entry!r} names unknown site {missing[0]!r}")
            return [site[s] for s in cluster]

        # Energy as {((site, species), ...): coefficient} over occupation indicators.
        contributions = []
        spin_terms = []
        for entry in interactions:
            if basis == "occupation":
                cluster, occupants, energy = entry
                members, occupants = sites_of(cluster, entry), list(occupants)
                if len(occupants) != len(members) or any(o not in kind for o in occupants):
                    raise ValueError(f"Interaction {entry!r} needs one known species per site")
                factors = dict()
                for i, o in zip(members, occupants):
                    if factors.setdefault(i, kind[o]) != kind[o]:
                        factors = None  # one site cannot hold two species: the term never counts
                        break
                if factors is not None:
                    contributions.append((tuple(sorted(factors.items())), finite_real(energy, "interaction energy")))
            else:
                cluster, energy = entry
                members = sites_of(cluster, entry)
                energy = finite_real(energy, "interaction energy")
                # sigma_i = 1 - 2 [site i holds species 1]; repeated sites square to one.
                odd = tuple(sorted(i for i, count in Counter(members).items() if count % 2))
                spin_terms.append((odd, energy))
        for odd, energy in _cluster_totals(spin_terms).items():
            for size in range(len(odd) + 1):
                coefficient = Fraction(energy) * (-2) ** size
                contributions.extend((tuple((i, 1) for i in subset), coefficient)
                                     for subset in itertools.combinations(odd, size))
        self.potentials = np.zeros(k)
        for label, mu in (chemical_potentials or {}).items():
            if label not in kind:
                raise ValueError(f"Chemical potential of unknown species {label!r}")
            self.potentials[kind[label]] = finite_real(mu, f"chemical potential of {label!r}")
        for i in range(n):
            for s in range(k):
                if self.potentials[s]:
                    contributions.append((((i, s),), -float(self.potentials[s])))
        self.terms = _cluster_totals(contributions)
        self.constant = self.terms.pop((), 0.0)

        self.fixed = np.full(n, -1, dtype=np.int64)
        for label, occupant in (fixed or {}).items():
            if label not in site or occupant not in kind:
                raise ValueError(f"fixed entry {label!r}: {occupant!r} names an unknown site or species")
            self.fixed[site[label]] = kind[occupant]
        self.counts = None
        if composition is not None:
            counts = np.array([composition.get(label, 0) for label in self.species])
            if (counts < 0).any() or (counts != np.round(counts)).any() or counts.sum() != n:
                raise ValueError(f"composition must give whole site counts summing to the {n} sites")
            unknown = [label for label in composition if label not in kind]
            if unknown:
                raise ValueError(f"composition names unknown species {unknown[0]!r}")
            pinned = np.bincount(self.fixed[self.fixed >= 0], minlength=k)
            if (pinned > counts).any() or ((self.fixed >= 0).all() and (pinned != counts).any()):
                raise ValueError("The fixed sites do not fit the composition")
            self.counts = counts.astype(np.int64)
        # Binary systems use one variable per site (1: species[1]); others one per species.
        self.binary = k == 2

    def _indicators(self, walls=False):
        """Return ``ind[i][s]`` as signed monomials ``[(variables, sign), ...]`` per site and species.

        Binary systems use one variable per site (1: species[1]). With more species the
        MILP and canonical models use one variable per species; grand-canonical penalty
        models use a domain wall, binaries d[i,0..k-2] read as 1...10...0 with species s
        chosen when d[i,s-1] = 1 and d[i,s] = 0 (d[i,-1] = 1, d[i,k-1] = 0), so annealers
        change a site's species with one flip instead of two.
        """

        n, k = len(self.sites), len(self.species)
        rows = []
        for i in range(n):
            if self.fixed[i] >= 0:
                rows.append([[((), 1.0)] if s == self.fixed[i] else [] for s in range(k)])
            elif self.binary:
                v = Binary(f"x[{i}]")
                rows.append([[((), 1.0), ((v,), -1.0)], [((v,), 1.0)]])
            elif walls:
                d = [Binary(f"d[{i},{s}]") for s in range(k - 1)]
                rows.append([[*([((d[s - 1],), 1.0)] if s else [((), 1.0)]), *([((d[s],), -1.0)] if s < k - 1 else [])]
                             for s in range(k)])
            else:
                rows.append([[((Binary(f"x[{i},{s}]"),), 1.0)] for s in range(k)])
        return rows

    def _monomials(self, ind):
        """Expand the energy into ``{variables: coefficient}`` plus a constant."""

        def contributions():
            yield (), self.constant
            for key, coefficient in self.terms.items():
                parts = [((), coefficient)]
                for i, s in key:
                    parts = [(m + f, c if sign == 1 else -c) for m, c in parts for f, sign in ind[i][s]]
                for monomial, value in parts:
                    yield tuple(sorted(monomial, key=lambda v: v.name)), value

        expanded = _cluster_totals(contributions())
        constant = float(expanded.pop((), 0.0))
        return {monomial: float(coefficient) for monomial, coefficient in expanded.items()}, constant

    def _greedy_energy(self):
        """Energy of a configuration meeting the composition and fixed sites."""

        k = len(self.species)
        config = self.fixed.copy()
        need = (self.counts - np.bincount(config[config >= 0], minlength=k)) if self.counts is not None else None
        for i in np.flatnonzero(config < 0):
            if need is None:
                config[i] = 0
            else:
                s = int(np.flatnonzero(need > 0)[0])
                config[i] = s
                need[s] -= 1
        return self._energy(config)

    def _energy(self, config):
        value = [self.constant] + [c for key, c in self.terms.items() if all(config[i] == s for i, s in key)]
        if any(isinstance(coefficient, Fraction) for coefficient in value):
            return float(sum(map(Fraction, value), Fraction()))
        return finite_fsum(value)

    def _walls(self, formulation):
        """Whether the model uses the domain-wall encoding."""

        return not self.binary and self.counts is None and formulation != "MILP"

    def _build(self, formulation, penalty):
        walls = self._walls(formulation)
        ind = self._indicators(walls)
        free = [i for i in range(len(self.sites)) if self.fixed[i] < 0]
        monomials, constant = self._monomials(ind)
        model = Model("materials_configuration")
        # Linear indicator expressions for the constraints: one-hot or binary forms only.
        rows = [[quicksum(sign * v for f, sign in factor for v in f) + sum(sign for f, sign in factor if not f)
                 for factor in row] for row in ind]
        counts = [quicksum(rows[i][s] for i in range(len(self.sites))) for s in range(len(self.species))]
        if formulation == "MILP":
            if not self.binary:
                for i in free:
                    model.add_constraint(quicksum(rows[i]) == 1, label=f"site[{i}]")
            if self.counts is not None and free:
                for s in range(len(self.species)):
                    model.add_constraint(counts[s] == int(self.counts[s]), label=f"composition[{s}]")
            cost = [constant]
            for j, (monomial, c) in enumerate(monomials.items()):
                if len(monomial) == 1:
                    cost.append(c * monomial[0])
                    continue
                # p equals the product at an optimum: bounded by the side its sign pushes.
                p = Continuous(f"p[{j}]", 0.0, 1.0)
                if c < 0:
                    for v in monomial:
                        model.add_constraint(p <= v)
                else:
                    model.add_constraint(p >= quicksum(monomial) - (len(monomial) - 1))
                cost.append(c * p)
            model.minimize(quicksum(cost))
            return model
        energy = polynomial([(c, m) for m, c in monomials.items()], constant)
        if free and (self.counts is not None or not self.binary):
            if penalty is None:
                # A feasible configuration bounds the optimum; no selection of variables
                # scores below the negative coefficients; each violation costs the weight.
                penalty = strictly_above(self._greedy_energy(), constant + math.fsum(min(c, 0.0) for c in monomials.values()))
            if walls:
                for i in free:
                    d = [ind[i][s][0][0][0] for s in range(1, len(self.species))]  # species s starts with +d[i,s-1]
                    # penalty * d[i,s+1] * (1 - d[i,s]) charges a 1 after a 0.
                    energy = energy + penalty * quicksum(lower * (1 - upper) for upper, lower in zip(d, d[1:]))
            elif not self.binary:
                for i in free:
                    energy = energy + penalty * (quicksum(rows[i]) - 1) ** 2
            if self.counts is not None:
                for s in range(len(self.species)):
                    if not self.binary or s == 1:
                        energy = energy + penalty * (counts[s] - int(self.counts[s])) ** 2
        model.minimize(energy)
        return model

    def _decode(self, values, result):
        k = len(self.species)
        config, violations = self.fixed.copy(), []
        for i in np.flatnonzero(config < 0):
            if self.binary:
                config[i] = int(values[f"x[{i}]"] > 0.5)
                continue
            if f"x[{i},0]" not in values:
                # A valid wall steps down once; a broken one steps down at least twice.
                wall = [1, *(values[f"d[{i},{s}]"] for s in range(k - 1)), 0]
                chosen = [s for s in range(k) if wall[s] > wall[s + 1]]
            else:
                chosen = [s for s in range(k) if values[f"x[{i},{s}]"] > 0.5]
            if len(chosen) != 1:
                violations.append(f"Site {self.sites[i]!r} is not assigned exactly one species")
            config[i] = chosen[0] if chosen else -1
        counts = np.bincount(config[config >= 0], minlength=k)
        if self.counts is not None:
            violations += [f"Species {self.species[s]!r} occupies {counts[s]} sites instead of {self.counts[s]}"
                           for s in np.flatnonzero(counts != self.counts)]
        energy = self._energy(config) if (config >= 0).all() else math.nan
        return MaterialsConfigurationSolution(energy, tuple(violations), result,
                                     {self.sites[i]: self.species[s] for i, s in enumerate(config) if s >= 0},
                                     {self.species[s]: int(counts[s]) for s in range(k)})
