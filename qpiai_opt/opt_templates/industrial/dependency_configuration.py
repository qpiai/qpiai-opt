"""Software dependency resolution and product configuration."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from ..._numeric import finite_fsum
from ...opt_modeller import Binary, Model, quicksum
from ...opt_modeller.expressions import _float_contributions
from .._base import Solution, Template, finite_real, polynomial, strictly_above

CRITERIA = ("removed", "changed", "new", "outdated")


@dataclass(frozen=True)
class DependencySolution(Solution):
    """``configuration`` maps each selected package (feature) to its version (option);
    ``removed``, ``changed`` and ``new`` list the packages removed, moved to another version
    and newly selected relative to the installed state. ``objective`` is the weighted cost."""

    configuration: dict
    removed: list
    changed: list
    new: list


class DependencyConfigurationOptimization(Template):
    """Choose package versions (or product features and options) that satisfy every
    dependency, conflict and request, at least weighted cost.

    ``packages`` maps each package to its versions, oldest first, as a list or as a mapping
    from version to its cost (price, size, risk). A package spec is a package name (any
    version), ``(package, version)`` or ``(package, [versions])``. ``depends`` lists
    ``(spec, alternatives)``, with one spec or a list of specs as alternatives: selecting the
    spec requires one of them.
    Alternatives that name packages or versions missing from ``packages`` cannot be
    selected. ``conflicts`` lists pairs of specs that exclude each other; ``install`` lists
    specs the configuration must contain and ``remove`` specs it must not. At most one
    version of each package is selected.

    ``installed`` maps packages to their current versions. ``criteria`` weighs the change
    (defaults in brackets): ``removed`` installed packages [1], ``changed`` versions [1],
    ``new`` packages [0] and ``outdated`` selections, not at the latest version [0]; version
    costs count with weight 1.
    """

    formulations = ("MILP", "HUBO")

    def __init__(self, packages, *, depends=None, conflicts=None, install=None, remove=None, installed=None,
                 criteria=None):
        if not hasattr(packages, "items") or not packages:
            raise ValueError("packages must map each package to its versions")
        self.packages = list(packages)
        self.versions, self.keys = [], []
        costs = []
        for p, versions in packages.items():
            options = list(versions)
            if len(set(options)) != len(options):
                raise ValueError(f"Versions of {p!r} must be distinct")
            self.versions.append(options)
            for v in options:
                self.keys.append((p, v))
                cost = versions[v] if hasattr(versions, "items") else 0.0
                costs.append(finite_real(cost, f"cost of {p!r} {v!r}", nonnegative=True))
        self.cost = np.array(costs)
        self.index = {key: i for i, key in enumerate(self.keys)}
        self.members = []
        start = 0
        for options in self.versions:
            self.members.append(list(range(start, start + len(options))))
            start += len(options)
        position = {p: i for i, p in enumerate(self.packages)}
        self.position = position

        weights = dict(zip(CRITERIA, (1.0, 1.0, 0.0, 0.0)))
        for name, value in (criteria or {}).items():
            if name not in weights:
                raise ValueError(f"Unknown criterion {name!r}; criteria are {', '.join(CRITERIA)}")
            weights[name] = finite_real(value, f"criterion {name!r}", nonnegative=True)
        self.criteria = weights
        self.current = {}
        for p, v in (installed or {}).items():
            if (p, v) not in self.index:
                raise ValueError(f"Installed {p!r} {v!r} is not among the known packages and versions")
            self.current[position[p]] = self.index[p, v]

        # Rules over version sets: depends[i] = (selections, [alternative sets]).
        self.depends = []
        for entry in depends or []:
            if len(entry) != 2:
                raise ValueError(f"Dependency {entry!r} must be (spec, alternatives)")
            spec, alternatives = entry
            alternatives = alternatives if isinstance(alternatives, list) else [alternatives]
            sets = _by_package([self._spec(a, strict=False) for a in alternatives], self._package)
            for chosen in self._spec(spec, strict=False):
                self.depends.append((chosen, sets))
        self.conflicts = set()
        for entry in conflicts or []:
            if len(entry) != 2:
                raise ValueError(f"Conflict {entry!r} must be a pair of specs")
            a, b = (self._spec(s, strict=False) for s in entry)
            self.conflicts.update(
                (min(i, j), max(i, j)) for i in a for j in b
                if i == j or self._package(i) != self._package(j)
            )
        self.conflicts = sorted(self.conflicts)
        self.install = []
        for spec in install or []:
            chosen = self._spec(spec, strict=True)
            if not chosen:
                raise ValueError(f"Requested {spec!r} has no available version")
            self.install.append(chosen)
        self.forbidden = sorted({i for spec in (remove or []) for i in self._spec(spec, strict=False)})

    def _spec(self, spec, *, strict):
        """Return the version indices a spec covers (unknown packages or versions cover none)."""

        try:
            whole = spec in self.position
        except TypeError:  # (package, [versions]) is not hashable
            whole = False
        if whole:
            return list(self.members[self.position[spec]])
        if isinstance(spec, tuple) and len(spec) == 2 and spec[0] in self.position:
            p, chosen = spec
            chosen = list(chosen) if isinstance(chosen, (list, set, frozenset)) else [chosen]
            known = [self.index[p, v] for v in chosen if (p, v) in self.index]
            if strict and len(known) < len(chosen):
                missing = [v for v in chosen if (p, v) not in self.index]
                raise ValueError(f"Package {p!r} has no version {missing[0]!r}")
            return sorted(set(known))
        if strict:
            raise ValueError(f"Unknown package in {spec!r}")
        return []

    def _package(self, i):
        return self.position[self.keys[i][0]]

    def _version_costs(self):
        """Keep each charge separate until all contributions can be combined."""

        w = self.criteria
        for p, members in enumerate(self.members):
            current = self.current.get(p)
            for i in members:
                yield i, (float(self.cost[i]), w["outdated"] if i != members[-1] else 0.0,
                          w["new"] if current is None else w["changed"] if i != current else 0.0)

    def _build(self, formulation, penalty):
        x = [Binary(f"x[{i}]") for i in range(len(self.keys))]
        model = Model("dependency_configuration")
        mandatory = {self._package(chosen[0]) for chosen in self.install}
        removed = {p: Binary(f"removed[{p}]") for p in self.current
                   if p not in mandatory and self.criteria["removed"]}
        version_costs = list(self._version_costs())
        shifts = {}
        if formulation == "MILP" and mandatory:
            # Every mandatory package contributes exactly one version cost.
            # Move any common baseline to the offset before rounding the columns.
            for i, charges in version_costs:
                p = self._package(i)
                if p in mandatory:
                    value = sum(map(Fraction, charges))
                    shifts[p] = min(value, shifts.get(p, value))
            shifted = []
            for i, charges in version_costs:
                baseline = shifts.get(self._package(i), 0)
                if baseline:
                    charges = _float_contributions(sum(map(Fraction, charges)) - baseline, "Version cost")
                shifted.append((i, charges))
            version_costs = shifted
        terms = [(charge, (x[i],)) for i, charges in version_costs for charge in charges if charge]
        terms.extend((self.criteria["removed"], (bit,)) for bit in removed.values())
        terms.extend((value, ()) for value in _float_contributions(sum(shifts.values()), "Version cost offset") if value)
        cost = polynomial(terms)
        if formulation == "MILP":
            for p, members in enumerate(self.members):
                if p in removed:
                    model.add_constraint(removed[p] + quicksum(x[i] for i in members) == 1, label=f"one_version[{p}]")
                elif len(members) > 1:
                    model.add_constraint(quicksum(x[i] for i in members) <= 1, label=f"one_version[{p}]")
            for j, (i, sets) in enumerate(self.depends):
                model.add_constraint(x[i] <= quicksum(x[k] for s in sets for k in s), label=f"depends[{j}]")
            for a, b in self.conflicts:
                model.add_constraint(x[a] == 0 if a == b else x[a] + x[b] <= 1)
            for j, chosen in enumerate(self.install):
                model.add_constraint(quicksum(x[i] for i in chosen) >= 1, label=f"install[{j}]")
            for i in self.forbidden:
                model.add_constraint(x[i] == 0, label=f"remove[{i}]")
            model.minimize(cost)
            return model

        # s[S] = 1 exactly when a version in S is selected (S within one package), so every
        # rule below is a product of binary factors and costs the penalty only when broken.
        sets = dict.fromkeys(tuple(s) for _, alternatives in self.depends for s in alternatives if len(s) > 1)
        sets.update(dict.fromkeys(tuple(s) for s in self.install if len(s) > 1))
        aux = {s: Binary(f"s[{n}]") for n, s in enumerate(sets)}

        def any_of(s):
            return aux[tuple(s)] if len(s) > 1 else x[s[0]]

        if penalty is None:
            package_max = [0.0] * len(self.members)
            for i, charges in self._version_costs():
                p = self._package(i)
                package_max[p] = max(package_max[p], finite_fsum(charges))
            for p in removed:
                package_max[p] = max(package_max[p], self.criteria["removed"])
            penalty = strictly_above(finite_fsum(package_max))
        rules = [(penalty, (x[a], x[b])) for p, m in enumerate(self.members) if p not in removed
                 for n, a in enumerate(m) for b in m[n + 1:]]
        rules += [(penalty, (x[a],) if a == b else (x[a], x[b])) for a, b in self.conflicts]
        rules += [(penalty, (x[i],)) for i in self.forbidden]
        penalties = [polynomial(rules)]
        penalties.extend(penalty * (bit + quicksum(x[i] for i in self.members[p]) - 1) ** 2
                         for p, bit in removed.items())
        unsatisfied = {}
        for i, alternatives in self.depends:
            providers = tuple(sorted(tuple(s) for s in alternatives))
            if any(i in s for s in providers):
                continue
            if providers not in unsatisfied:
                # Each link enforces z = a*b with a nonnegative quadratic penalty.
                absent = 1
                for step, provider in enumerate(providers):
                    missing = 1 - any_of(provider)
                    if step == 0:
                        absent = missing
                    else:
                        z = Binary(f"missing[{len(unsatisfied)},{step}]")
                        penalties.append(penalty * (absent * missing - 2 * z * (absent + missing) + 3 * z))
                        absent = z
                unsatisfied[providers] = absent
            penalties.append(penalty * x[i] * unsatisfied[providers])
        for chosen in self.install:
            penalties.append(penalty * (1 - any_of(chosen)))
        for s, v in aux.items():
            penalties.append(penalty * (v - quicksum(x[i] for i in s)) ** 2)
        model.minimize(quicksum([cost, *penalties]))
        return model

    def _decode(self, values, result):
        selected = [i for i in range(len(self.keys)) if values[f"x[{i}]"] > 0.5]
        return self.evaluate({self.keys[i][0]: self.keys[i][1] for i in selected}, result,
                             duplicates=len(selected) - len({self.keys[i][0] for i in selected}))

    def evaluate(self, configuration, result=None, duplicates=0):
        """Return the solution for ``configuration`` (package to version), with its cost and
        every violated rule."""

        chosen = {self.index[p, v] for p, v in configuration.items()}
        violations = [f"{duplicates} packages have several versions selected"] if duplicates else []
        for i, alternatives in self.depends:
            if i in chosen and not any(k in chosen for s in alternatives for k in s):
                violations.append(f"{self.keys[i]!r} misses a dependency")
        violations += [f"{self.keys[a]!r} conflicts with {self.keys[b]!r}" for a, b in self.conflicts if a in chosen and b in chosen]
        violations += [f"No requested version of {self.keys[s[0]][0]!r} is selected" for s in self.install if not chosen & set(s)]
        violations += [f"{self.keys[i]!r} must not be selected" for i in self.forbidden if i in chosen]
        by_package = {self._package(i): i for i in chosen}
        removed = [self.packages[p] for p in self.current if p not in by_package]
        changed = [self.packages[p] for p, i in self.current.items() if p in by_package and by_package[p] != i]
        new = [self.packages[p] for p in by_package if p not in self.current]
        charges = [charge for i, items in self._version_costs() if i in chosen for charge in items]
        charges.extend(self.criteria["removed"] for _ in removed)
        objective = finite_fsum(charges)
        return DependencySolution(objective, tuple(violations), result, dict(configuration), removed, changed, new)


def _by_package(sets, package):
    """Merge alternative version sets by package: one set per package."""

    merged = {}
    for s in sets:
        for i in s:
            merged.setdefault(package(i), set()).add(i)
    return [sorted(s) for s in merged.values() if s]
