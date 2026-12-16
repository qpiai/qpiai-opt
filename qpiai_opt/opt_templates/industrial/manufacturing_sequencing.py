"""Sequencing of manufacturing operations with precedence networks and machine allocation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .._base import Solution, finite_real
from ..combinatorial.job_shop import OBJECTIVES, _machine_times, _Scheduling


@dataclass(frozen=True)
class SequencingSolution(Solution):
    """``schedule`` maps each operation to ``(machine, start, end)``; ``objective`` is the
    value of the chosen scheduling objective."""

    schedule: dict


class ManufacturingOperationSequencing(_Scheduling):
    """Allocate operations to machines and sequence them under a precedence network.

    ``operations`` maps each operation to ``(machine, time)`` or to ``{machine: time}`` for
    the alternative machines able to process it (machine-dependent times). ``precedence``
    lists ``(before, after)`` or ``(before, after, lag)`` relations forming an acyclic
    network (assembly, routing, ...), ``lag`` being a minimum waiting time such as cooling or
    transfer. ``families`` maps operations to setup families (default: the operation itself)
    and ``setup_times[machine][a][b]`` gives the changeover from family ``a`` to family ``b``
    (missing entries are zero, entries of families no operation belongs to are unused) and
    applies between immediately consecutive operations.

    ``release_times`` maps operations to their earliest start. ``objective`` is
    ``"makespan"``, ``"weighted_tardiness"`` (over operations with ``due_dates``, weighted by
    ``weights``, default 1) or ``"weighted_completion_time"`` (``weights``, default 1 for
    operations without successors); inputs the chosen objective does not use are ignored.
    """

    def __init__(self, operations, *, precedence=None, families=None, setup_times=None,
                 release_times=None, due_dates=None, weights=None, objective="makespan"):
        if objective not in OBJECTIVES:
            raise ValueError(f"objective must be one of {', '.join(map(repr, OBJECTIVES))}")
        self.objective = objective
        self.labels = list(operations)
        if not self.labels:
            raise ValueError("operations must not be empty")
        index = {label: i for i, label in enumerate(self.labels)}
        self.machines, position = [], {}
        self.names = [f"Operation {label!r}" for label in self.labels]
        self.times = [_machine_times(operations[label], self.machines, position, name)
                      for label, name in zip(self.labels, self.names)]

        def known(label, name):
            if label not in index:
                raise ValueError(f"{name} names unknown operation {label!r}")
            return index[label]

        lags = {}
        for relation in precedence or []:
            if len(relation) not in (2, 3):
                raise ValueError(f"Precedence {relation!r} must be (before, after) or (before, after, lag)")
            a, b = known(relation[0], "precedence"), known(relation[1], "precedence")
            lag = finite_real(relation[2], "precedence lag", nonnegative=True) if len(relation) == 3 else 0.0
            if a == b:
                raise ValueError(f"Precedence {relation!r} relates an operation to itself")
            # Every stated relation must hold, so a repeated pair needs the largest of its lags.
            lags[a, b] = max(lags.get((a, b), 0.0), lag)
        self.arcs = [(a, b, lag) for (a, b), lag in lags.items()]

        families = families or {}
        family_of = [families.get(label, label) for label in self.labels]
        family_index = {}
        self.classes = np.array([family_index.setdefault(f, len(family_index)) for f in family_of], dtype=np.int64)
        self.setups = np.zeros((len(self.machines), len(family_index), len(family_index)))
        for machine, table in (setup_times or {}).items():
            if machine not in position:
                continue  # a machine no operation uses needs no changeovers
            for a, row in table.items():
                for b, time in row.items():
                    if a not in family_index or b not in family_index:
                        continue  # a changeover involving a family no operation belongs to
                    self.setups[position[machine], family_index[a], family_index[b]] = finite_real(
                        time, f"setup time on machine {machine!r}", nonnegative=True)

        def per_operation(values, name, default):
            out = np.full(len(self.labels), default, dtype=float)
            for label, value in (values or {}).items():
                out[known(label, name)] = finite_real(value, name, nonnegative=name != "due_dates")
            return out

        self.release = per_operation(release_times, "release_times", 0.0)
        self.due = per_operation(due_dates, "due_dates", np.nan)
        has_successor = {a for a, _, _ in self.arcs}
        if objective == "weighted_tardiness":
            if due_dates is None:
                raise ValueError("The weighted_tardiness objective needs due_dates")
            # Only operations with a due date can be tardy (weight 1 unless given).
            dated = ~np.isnan(self.due)
            self.weights = np.where(dated, per_operation(weights, "weights", 1.0), 0.0)
        elif objective == "weighted_completion_time":
            self.weights = per_operation(weights, "weights", 0.0) if weights is not None else \
                np.array([0.0 if i in has_successor else 1.0 for i in range(len(self.labels))])
        else:
            self.weights = np.zeros(len(self.labels))  # due dates and weights do not enter the makespan
        self.due = np.nan_to_num(self.due)
        self._prepare()

    def _decode(self, values, result):
        plan, value, violations = self._plan(values)
        schedule = {label: self._entry(plan, op) for op, label in enumerate(self.labels)}
        return SequencingSolution(value, violations, result, schedule)
