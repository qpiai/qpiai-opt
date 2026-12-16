"""Boolean satisfiability: SAT, MaxSAT, weighted, partial and weighted partial MaxSAT."""

from __future__ import annotations

import itertools
import math
import numbers
from dataclasses import dataclass

from ..._numeric import is_finite_real
from ...opt_modeller import Binary, Continuous, Model, quicksum
from .._base import Solution, Template, dyadic_penalty, finite_real, polynomial

# A clause with p positive literals expands into 2**p monomials in the HUBO formulation.
_MAX_HUBO_POSITIVE_LITERALS = 20


@dataclass(frozen=True)
class SatisfiabilitySolution(Solution):
    """``assignment`` maps each variable (1, 2, ...) to its truth value; ``unsatisfied`` lists
    the indices of unsatisfied clauses. The objective is the total weight of the unsatisfied
    soft clauses; an unsatisfied hard clause is a violation."""

    assignment: dict
    unsatisfied: list


class MaxSAT(Template):
    """Satisfy all hard clauses and maximize the weight of satisfied soft clauses.

    Clauses use DIMACS literals: ``3`` is variable 3, ``-3`` its negation. ``weights`` gives
    each clause a positive weight or ``None`` for a hard clause; without ``weights`` every
    clause is soft with weight 1 (MaxSAT). Mixed hard and soft clauses give partial MaxSAT and
    all-hard clauses SAT. The objective is the weight of unsatisfied soft clauses (to minimize).
    """

    formulations = ("MILP", "HUBO")

    def __init__(self, clauses, weights=None):
        self.clauses = []
        for index, clause in enumerate(clauses):
            # Checked before removing repeats: True and 1.0 equal 1 and would hide behind it.
            literals = list(clause)
            if not literals or any(not isinstance(literal, numbers.Integral) or isinstance(literal, bool) or literal == 0 for literal in literals):
                raise ValueError(f"Clause {index} must be a non-empty list of non-zero integer literals")
            self.clauses.append(list(dict.fromkeys(int(literal) for literal in literals)))
        if weights is None:
            weights = [1.0] * len(self.clauses)
        weights = list(weights)
        if len(weights) != len(self.clauses):
            raise ValueError("weights must have one entry per clause")
        if any(w is not None and (not is_finite_real(w) or w <= 0) for w in weights):
            raise ValueError("Clause weights must be positive finite numbers, or None for hard clauses")
        self.weights = [None if w is None else finite_real(w, "Clause weight") for w in weights]
        self.variables = sorted({abs(literal) for clause in self.clauses for literal in clause})

    def _satisfied(self, clause, truth):
        return any(truth.get(abs(literal), False) == (literal > 0) for literal in clause)

    def _hard_penalties(self, clauses):
        parent = {v: v for v in self.variables}

        def component(v):
            while parent[v] != v:
                parent[v] = parent[parent[v]]
                v = parent[v]
            return v

        for _, clause in clauses:
            root = component(abs(clause[0]))
            for member in clause[1:]:
                parent[component(abs(member))] = root
        soft = {}
        for index, clause in clauses:
            if self.weights[index] is not None:
                soft.setdefault(component(abs(clause[0])), []).append(self.weights[index])
        return {index: dyadic_penalty(math.fsum(soft.get(component(abs(clause[0])), ())))
                for index, clause in clauses if self.weights[index] is None}

    def _build(self, formulation, penalty):
        x = {v: Binary(f"x[{v}]") for v in self.variables}
        model = Model("maxsat")
        # Tautologies (v or not v) always hold and are dropped.
        clauses = [(i, c) for i, c in enumerate(self.clauses) if not {literal for literal in c} & {-literal for literal in c}]
        if formulation == "MILP":
            violated = []
            for i, clause in clauses:
                satisfied = quicksum(x[literal] if literal > 0 else 1 - x[-literal] for literal in clause)
                if self.weights[i] is None:
                    model.add_constraint(satisfied >= 1, label=f"clause[{i}]")
                else:
                    z = Continuous(f"z[{i}]", 0.0, 1.0)
                    model.add_constraint(satisfied + z >= 1, label=f"clause[{i}]")
                    violated.append(self.weights[i] * z)
            model.minimize(quicksum(violated))
            return model
        # Separate connected components, so weights on unrelated clauses do
        # not inflate a hard penalty or swallow small objective terms.
        hard = self._hard_penalties(clauses) if penalty is None else {}
        terms = []
        for i, clause in clauses:
            weight = hard.get(i, penalty) if self.weights[i] is None else self.weights[i]
            positive = [x[literal] for literal in clause if literal > 0]
            negative = tuple(x[-literal] for literal in clause if literal < 0)
            if len(positive) > _MAX_HUBO_POSITIVE_LITERALS:
                raise ValueError(
                    f"Clause {i} has {len(positive)} positive literals, so its HUBO term would expand "
                    f"into 2**{len(positive)} monomials; use formulation='MILP'"
                )
            # The clause is violated exactly when prod(1 - x_pos) * prod(x_neg) is one.
            terms += [
                ((-1) ** size * weight, (*subset, *negative))
                for size in range(len(positive) + 1)
                for subset in itertools.combinations(positive, size)
            ]
        model.minimize(polynomial(terms))
        return model

    def _decode(self, values, result):
        truth = {v: values.get(f"x[{v}]", 0) > 0.5 for v in self.variables}
        unsatisfied = [i for i, clause in enumerate(self.clauses) if not self._satisfied(clause, truth)]
        violations = tuple(f"Hard clause {i} is not satisfied" for i in unsatisfied if self.weights[i] is None)
        soft = math.fsum(self.weights[i] for i in unsatisfied if self.weights[i] is not None)
        return SatisfiabilitySolution(soft, violations, result, truth, unsatisfied)
