"""Exact selection of production or operating patterns (set partitioning)."""

from __future__ import annotations

from dataclasses import dataclass

from .._base import Solution, Template
from ..combinatorial.set_systems import SetPartitioning


@dataclass(frozen=True)
class PatternSelectionSolution(Solution):
    """``patterns`` lists the selected patterns; ``objective`` is their total cost."""

    patterns: list


class PatternSelectionOptimization(Template):
    """Select patterns that serve every requirement exactly once at minimum cost.

    ``patterns`` maps each admissible pattern (a production campaign, crew pairing,
    operating mode, ...) to the requirements it serves; ``costs`` maps patterns to costs
    (default 1, which minimizes the number of patterns). ``requirements`` lists the
    requirements to serve; by default those any pattern serves. Other requirements a pattern
    serves (deadheads, optional work) may be served any number of times.
    """

    formulations = SetPartitioning._native

    def __init__(self, patterns, costs=None, *, requirements=None):
        self.core = SetPartitioning(patterns, costs, universe=requirements)

    def _build(self, formulation, penalty):
        return self.core._build(formulation, penalty)

    def _decode(self, values, result):
        core = self.core._decode(values, result)
        counts = self.core._counts(self.core._selected(values))
        violations = tuple(f"Requirement {self.core.elements[r]!r} is served {counts[r]} times"
                           for r in self.core.required if counts[r] != 1)
        return PatternSelectionSolution(core.objective, violations, result, core.selected)
