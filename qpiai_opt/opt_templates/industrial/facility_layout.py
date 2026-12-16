"""Facility layout: placing equipment or departments at candidate sites (quadratic assignment)."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import chain

import numpy as np

from .._base import Solution, Template, distance_matrix, float_array, real_array
from ..combinatorial.assignment import QuadraticAssignment

METRICS = ("rectilinear", "euclidean")


@dataclass(frozen=True)
class LayoutSolution(Solution):
    """``layout`` maps each facility to its location; ``objective`` is the material-handling
    cost plus ``placement_cost`` (placement and relocation costs)."""

    layout: dict
    handling_cost: float
    placement_cost: float


class FacilityLayoutOptimization(Template):
    """Place facilities (machines, departments, cells) at distinct candidate locations to
    minimize material-handling cost.

    ``flows[i][j]`` is the material flow (trips or loads per period) from facility ``i`` to
    ``j``. Give candidate ``locations`` as coordinates, measured by the ``"rectilinear"``
    (aisle travel, default) or ``"euclidean"`` metric, or a ``distances`` matrix between
    locations. ``handling_costs`` is the cost per unit of flow and distance (one value or a
    facility-by-facility matrix for different handling equipment).

    ``placement_costs[i][k]`` adds installation or site costs (``inf`` forbids the site),
    ``fixed`` maps facilities to locations they must keep, and ``current_layout`` with
    ``relocation_costs`` (one value or one per facility) charges moving a facility away from
    its present location (re-layout).
    """

    formulations = QuadraticAssignment._native

    def __init__(self, flows, locations=None, *, distances=None, metric="rectilinear", handling_costs=1.0,
                 placement_costs=None, fixed=None, current_layout=None, relocation_costs=0.0):
        flows = real_array(flows, "flows", ndim=2, nonnegative=True)
        n = len(flows)
        if (locations is None) == (distances is None):
            raise ValueError("Give either locations (coordinates) or distances")
        if distances is None:
            if metric not in METRICS:
                raise ValueError(f"metric must be one of {', '.join(map(repr, METRICS))}")
            points = real_array(locations, "locations", ndim=2)
            if metric == "rectilinear":
                distances = np.abs(points[:, None, :] - points[None, :, :]).sum(axis=2)
                if not np.isfinite(distances).all():
                    raise ValueError("The distances between locations exceed the float range")
            else:
                distances = distance_matrix(points, "locations")
        else:
            distances = real_array(distances, "distances", ndim=2, nonnegative=True)
        m = len(distances)
        handling = real_array(handling_costs, "handling_costs", nonnegative=True)
        if handling.shape not in ((), (n, n)) or flows.shape != (n, n):
            raise ValueError("flows must be square and handling_costs one value or a matrix like flows")
        handling = np.broadcast_to(handling, (n, n))

        costs = np.zeros((n, m))
        if placement_costs is not None:
            placement = float_array(placement_costs, "placement_costs")
            if placement.shape != (n, m) or np.isnan(placement).any() or np.isneginf(placement).any():
                raise ValueError("placement_costs must be a facilities-by-locations matrix of real numbers or inf")
            costs = costs + placement
        self.current = {}
        if current_layout is not None:
            if not isinstance(current_layout, Mapping):
                raise ValueError("current_layout must map facility indices to location indices")
            relocation = real_array(relocation_costs, "relocation_costs", nonnegative=True)
            if relocation.shape not in ((), (n,)):
                raise ValueError("relocation_costs must be one value or one per facility")
            relocation = np.broadcast_to(relocation, (n,))
            for facility, location in current_layout.items():
                self._check(facility, location, n, m, "current_layout")
                self.current[facility] = location
                moved = (np.arange(m) != location) & np.isfinite(costs[facility])
                with np.errstate(over="ignore"):
                    total = costs[facility, moved] + relocation[facility]
                if not np.isfinite(total).all():
                    raise ValueError(f"Placement plus relocation cost of facility {facility} exceeds the float range")
                costs[facility, moved] = total
        elif np.any(np.asarray(relocation_costs) != 0):
            raise ValueError("relocation_costs need a current_layout")
        if fixed is not None and not isinstance(fixed, Mapping):
            raise ValueError("fixed must map facility indices to location indices")
        for facility, location in (fixed or {}).items():
            self._check(facility, location, n, m, "fixed")
            if not math.isfinite(costs[facility, location]):
                raise ValueError(f"Facility {facility} is fixed to forbidden location {location}")
            others = np.arange(m) != location
            costs[facility, others] = math.inf
            costs[np.arange(n) != facility, location] = math.inf
        self.handling = flows * handling
        self.core = QuadraticAssignment(self.handling, distances, costs=costs)

    @staticmethod
    def _check(facility, location, n, m, name):
        if not (isinstance(facility, (int, np.integer)) and 0 <= facility < n
                and not isinstance(facility, bool)
                and not isinstance(location, bool)
                and isinstance(location, (int, np.integer)) and 0 <= location < m):
            raise ValueError(f"{name} must map facility indices to location indices")

    def _build(self, formulation, penalty):
        return self.core._build(formulation, penalty)

    def _decode(self, values, result):
        layout, violations, handling, placement = self.core._decoded_placements(values)
        return LayoutSolution(math.fsum(chain(handling, placement)), violations, result, layout,
                              math.fsum(handling), math.fsum(placement))
