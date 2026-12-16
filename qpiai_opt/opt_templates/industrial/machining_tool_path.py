"""Machining tool-path sequencing for CNC drilling, punching and PCB machining."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .._base import Solution, Template, distance_matrix, finite_real, flag, real_array
from ..combinatorial.tsp import TravelingSalesman

MOTIONS = ("chebyshev", "rectilinear", "euclidean")


@dataclass(frozen=True)
class ToolPathSolution(Solution):
    """``sequence`` lists the points in machining order (starting from home); ``objective``
    is the cycle time: ``travel_time`` plus the time of ``tool_changes`` tool changes."""

    sequence: list
    travel_time: float
    tool_changes: int


class MachiningToolPathOptimization(Template):
    """Order the points a machine visits (holes, punches, features) to minimize cycle time.

    ``points`` are coordinates (2-D or more). Positioning time follows the machine's
    ``motion``: ``"chebyshev"`` for axes moving simultaneously and independently (time is
    the slowest axis, the usual drilling and punching case) or ``"rectilinear"`` for one axis
    at a time, with ``axis_speeds`` one value or one per axis; or ``"euclidean"`` for
    straight-line moves at the single path feed rate ``axis_speeds``. The machine starts at ``home`` (default the origin)
    and returns there unless ``return_home=False``.

    ``tools`` gives each point's tool; consecutive points with different tools add
    ``tool_change_time``. ``tool_order`` fixes the order in which tools are used (all points
    of a tool before the next tool), as on machines that load tools in sequence.
    """

    formulations = TravelingSalesman._native

    def __init__(self, points, *, home=None, motion="chebyshev", axis_speeds=1.0, return_home=True,
                 tools=None, tool_change_time=0.0, tool_order=None):
        points = real_array(points, "points", ndim=2)
        n, dims = points.shape
        if n == 0:
            raise ValueError("points must not be empty")
        if motion not in MOTIONS:
            raise ValueError(f"motion must be one of {', '.join(map(repr, MOTIONS))}")
        home = np.zeros(dims) if home is None else real_array(home, "home", ndim=1)
        speeds = real_array(axis_speeds, "axis_speeds")
        if home.shape != (dims,) or speeds.shape not in ((), (dims,)) or (speeds <= 0).any():
            raise ValueError("home needs one coordinate per axis and axis_speeds positive speeds")
        speeds = np.broadcast_to(speeds, (dims,))
        return_home = flag(return_home, "return_home")
        nodes = np.vstack((home, points))  # node 0 is home
        delta = np.abs(nodes[:, None, :] - nodes[None, :, :]) / speeds
        if motion == "chebyshev":
            self.travel = delta.max(axis=2)
        elif motion == "rectilinear":
            self.travel = delta.sum(axis=2)
        else:
            if len(set(speeds.tolist())) > 1:
                raise ValueError("Euclidean motion takes one path feed rate in axis_speeds")
            self.travel = distance_matrix(nodes, "points") / speeds[0]
        if not np.isfinite(self.travel).all():
            # inf would mean a forbidden move to the routing model.
            raise ValueError("A travel time exceeds the float range; rescale the coordinates or the speeds")

        self.tools = [None] * n if tools is None else list(tools)
        if len(self.tools) != n or (tools is not None and any(t is None for t in self.tools)):
            # A point without a tool would leave the tool in use after it undefined.
            raise ValueError("tools needs one tool per point; leave tools out when tool changes do not matter")
        self.change_time = finite_real(tool_change_time, "tool_change_time", nonnegative=True)
        tool = [None, *self.tools]
        changes = np.array([[a is not None and b is not None and a != b for b in tool] for a in tool])
        times = self.travel + self.change_time * changes
        if tool_order is not None:
            order = list(tool_order)
            # Tools in the order that no point uses are skipped.
            order = [t for t in dict.fromkeys(order) if t in set(self.tools)]
            missing = [t for t in dict.fromkeys(self.tools) if t not in order]
            if tools is None or missing:
                raise ValueError(f"tool_order does not include tool {missing[0]!r}" if missing else "tool_order needs tools")
            rank = np.array([-1] + [order.index(t) for t in self.tools])
            # Within a tool, or on to the next tool; home connects to the first and last tools.
            step = rank[None, :] - rank[:, None]
            allowed = (step == 0) | (step == 1)
            allowed[0, :] = rank == 0
            allowed[:, 0] = rank == len(order) - 1
            times = np.where(allowed, times, math.inf)
        np.fill_diagonal(times, 0.0)
        self.allowed = np.isfinite(times)
        self.return_home = return_home
        self.core = TravelingSalesman(times, cycle=return_home, start=0)

    def _build(self, formulation, penalty):
        return self.core._build(formulation, penalty)

    def _decode(self, values, result):
        core = self.core._decode(values, result)
        order = core.tour
        legs = list(zip(order, order[1:] + ([order[0]] if self.return_home and len(order) > 1 else [])))
        travel = math.fsum(self.travel[a, b] for a, b in legs)
        changes = sum(1 for a, b in legs if a and b and self.tools[a - 1] != self.tools[b - 1])
        sequence = [v - 1 for v in order if v]
        violations = []
        if not order or order[0] != 0:
            violations.append("The path does not start at home")
        counts = np.bincount(sequence, minlength=len(self.tools))
        violations += [f"Point {p} is visited {counts[p]} times" for p in np.flatnonzero(counts != 1)]
        violations += [f"The move to point {b - 1} breaks the tool order" if b else "The return home breaks the tool order"
                       for a, b in legs if not self.allowed[a, b]]
        return ToolPathSolution(core.objective, tuple(violations), result, sequence, travel, changes)

