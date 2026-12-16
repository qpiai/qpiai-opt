"""Assignment of tasks to capacitated heterogeneous resources (generalized assignment)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .._base import Solution, Template, float_array
from ..combinatorial.assignment import GeneralizedAssignment


@dataclass(frozen=True)
class ResourceAssignmentSolution(Solution):
    """``assignment`` maps each task to its resource; ``loads`` maps each resource to the
    capacity it uses (one value per capacity dimension)."""

    assignment: dict
    loads: dict


def _labels(values, name):
    if isinstance(values, int):
        return list(range(values))
    labels = list(values)
    if len(set(labels)) != len(labels):
        raise ValueError(f"{name} must be distinct")
    return labels


class CapacitatedResourceAssignment(Template):
    """Assign every task to one resource at minimum cost within resource capacities.

    ``tasks`` and ``resources`` are label lists (or counts). ``costs[r][t]`` is the cost
    (or processing time) of task ``t`` on resource ``r``, ``inf`` where incompatible.
    ``requirements[r][t]`` is the capacity task ``t`` uses on resource ``r``; it may
    instead give one value per task (the same on every resource) and may carry a trailing
    axis of capacity dimensions (CPU, memory, ...). ``capacities[r]`` is each resource's
    capacity (vector).
    """

    formulations = GeneralizedAssignment._native

    def __init__(self, tasks, resources, costs, requirements, capacities):
        self.tasks = _labels(tasks, "tasks")
        self.resources = _labels(resources, "resources")
        costs = float_array(costs, "costs")
        if costs.shape != (len(self.resources), len(self.tasks)):
            raise ValueError("costs must be a resources-by-tasks matrix")
        requirements = float_array(requirements, "requirements")
        capacities = float_array(capacities, "capacities")
        # A resources-by-tasks matrix holds one requirement per pair, so it fits only capacities
        # with a single dimension; otherwise rows are tasks.
        dimensions = capacities.shape[1] if capacities.ndim == 2 else 1
        per_pair = requirements.shape[:2] == (len(self.resources), len(self.tasks)) and \
            (requirements.ndim == 3 or dimensions == 1)
        if requirements.shape[:1] == (len(self.tasks),) and not per_pair:
            # The same requirement on every resource.
            requirements = np.broadcast_to(requirements, (len(self.resources), *requirements.shape))
        self.core = GeneralizedAssignment(costs, requirements, capacities)

    def _build(self, formulation, penalty):
        return self.core._build(formulation, penalty)

    def _decode(self, values, result):
        core = self.core._decode(values, result)
        assigned = [[] for _ in self.resources]
        for t, r in core.assignment.items():
            assigned[r].append(t)
        loads = [
            [math.fsum(self.core.requirements[r, tasks, d]) for d in range(self.core.capacities.shape[1])]
            for r, tasks in enumerate(assigned)
        ]
        violations = []
        for message in core.violations:
            # Restate the core's agent/task wording with the caller's labels.
            kind, index, rest = message.split(" ", 2)
            label = self.tasks[int(index)] if kind == "Task" else self.resources[int(index)]
            violations.append(f"{'Task' if kind == 'Task' else 'Resource'} {label!r} {rest.replace('agents', 'resources')}")
        return ResourceAssignmentSolution(
            core.objective, tuple(violations), result,
            {self.tasks[t]: self.resources[r] for t, r in core.assignment.items()},
            dict(zip(self.resources, loads)),
        )
