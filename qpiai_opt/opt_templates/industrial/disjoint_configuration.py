"""Selection of mutually exclusive configurations (set packing)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .._base import Solution, Template
from ..combinatorial.set_systems import SetPacking


@dataclass(frozen=True)
class ConfigurationSolution(Solution):
    """``configurations`` lists the selected configurations; ``objective`` is their value."""

    configurations: list


class DisjointConfigurationSelection(Template):
    """Select admissible configurations of maximum total value that share no component.

    ``configurations`` maps each admissible configuration to the components (machines,
    channels, slots, parts, ...) it occupies; ``values`` maps configurations to their value
    (default 1, which maximizes the number selected).
    """

    formulations = SetPacking._native

    def __init__(self, configurations, values=None):
        self.core = SetPacking(configurations, values)

    def _build(self, formulation, penalty):
        return self.core._build(formulation, penalty)

    def _decode(self, values, result):
        core = self.core._decode(values, result)
        counts = self.core._counts(self.core._selected(values))
        violations = tuple(f"Component {self.core.elements[c]!r} is used by {counts[c]} selected configurations"
                           for c in np.flatnonzero(counts > 1))
        return ConfigurationSolution(core.objective, violations, result, core.selected)
