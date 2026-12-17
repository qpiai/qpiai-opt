"""Multiple-patterning lithography: assign layout features to masks, trading conflicts for stitches."""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from heapq import heappop, heappush

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from ...opt_modeller import Binary, Continuous, Model, quicksum
from .._base import Solution, Template, finite_real, positive_integer, real_array, strictly_above


@dataclass(frozen=True)
class MaskSolution(Solution):
    """``masks`` maps each feature to its mask (or, for a split feature, the list of its
    fragments' masks); ``conflicts`` lists the feature pairs left on one mask closer than the
    spacing; ``stitches`` counts the stitches. ``objective`` is the weighted conflicts plus
    stitches."""

    masks: dict
    conflicts: list
    stitches: int


def _rectangle_pairs(boxes, owner, spacing):
    """Find conflicts and stitches using a sweep over rectangle projections."""

    # Choose the axis with fewer interval overlaps to reduce candidate comparisons.
    with np.errstate(over="ignore"):
        overlap_counts = [sum(np.searchsorted(np.sort(boxes[:, axis]), boxes[:, axis + 2] + spacing,
                                             side="right")) for axis in (0, 1)]
    axis = int(overlap_counts[1] < overlap_counts[0])
    other = 1 - axis
    margin = 4 * math.ulp(spacing)
    lower_spacing, upper_spacing = spacing - margin, spacing + margin
    spacing_squared = None
    active, ends = {}, []
    touching = {}
    conflicts, stitches = [], []
    for i in np.argsort(boxes[:, axis], kind="stable").tolist():
        box = boxes[i].tolist()
        while ends and box[axis] - ends[0][0] > spacing:
            _, expired = heappop(ends)
            if spacing:
                del active[expired]
            else:
                del touching[owner[expired]][expired]
        neighbours = active if spacing else touching.setdefault(owner[i], {})
        for j, previous in neighbours.items():
            along = max(0.0, box[axis] - previous[axis + 2])
            across = max(0.0, box[other] - previous[other + 2], previous[other] - box[other + 2])
            if owner[i] == owner[j]:
                if along == across == 0:
                    stitches.append((min(i, j), max(i, j)))
            elif along <= spacing and across <= spacing:
                distance = math.hypot(along, across)
                if distance < lower_spacing:
                    conflicts.append((min(i, j), max(i, j)))
                elif distance <= upper_spacing:
                    # Compare the exact endpoint differences when rounding the gaps
                    # and their norm could affect the strict spacing test.
                    if spacing_squared is None:
                        spacing_squared = Fraction(spacing) ** 2
                    dx = max(0, Fraction(box[axis]) - Fraction(previous[axis + 2]))
                    dy = max(0, Fraction(box[other]) - Fraction(previous[other + 2]),
                             Fraction(previous[other]) - Fraction(box[other + 2]))
                    if dx * dx + dy * dy < spacing_squared:
                        conflicts.append((min(i, j), max(i, j)))
        neighbours[i] = box
        heappush(ends, (box[axis + 2], i))
    return tuple(np.array(sorted(pairs), dtype=np.int64).reshape(-1, 2) for pairs in (conflicts, stitches))


class LithographyMaskDecomposition(Template):
    """Decompose a layout into ``masks`` exposures (double, triple, ... patterning).

    ``features`` lists the layout shapes, each an axis-aligned rectangle ``(x0, y0, x1, y1)``
    or a list of such rectangles: the fragments of a polygon cut at its candidate stitch
    points. Features may also be a mapping from feature label to shape. Fragments of
    different features closer than ``min_spacing`` conflict when placed on one mask;
    touching fragments of one feature placed on different masks form a stitch. The objective
    is ``conflict_weight`` per remaining conflict plus ``stitch_weight`` per stitch (the
    usual priority: conflicts first). :meth:`from_graph` takes a precomputed conflict graph.
    """

    formulations = ("MILP", "QUBO", "ISING")

    def __init__(self, features, min_spacing, *, masks=2, conflict_weight=1.0, stitch_weight=0.1):
        items = list(features.items()) if hasattr(features, "items") else list(enumerate(features))
        spacing = finite_real(min_spacing, "min_spacing", nonnegative=True)
        rectangles, owner = [], []
        for f, (label, shape) in enumerate(items):
            shape = real_array(shape, f"shape of feature {label!r}")
            shape = shape.reshape(1, -1) if shape.ndim == 1 else shape
            if shape.ndim != 2 or shape.shape[1] != 4 or not len(shape):
                raise ValueError(f"Feature {label!r} must be a rectangle (x0, y0, x1, y1) or a list of them")
            shape = np.column_stack((np.minimum(shape[:, 0], shape[:, 2]), np.minimum(shape[:, 1], shape[:, 3]),
                                     np.maximum(shape[:, 0], shape[:, 2]), np.maximum(shape[:, 1], shape[:, 3])))
            rectangles.append(shape)
            owner += [f] * len(shape)
        boxes = np.concatenate(rectangles) if rectangles else np.empty((0, 4))
        owner = np.array(owner, dtype=np.int64)
        conflicts, stitches = _rectangle_pairs(boxes, owner.tolist(), spacing)
        self._setup([label for label, _ in items], owner, conflicts, stitches, masks, conflict_weight, stitch_weight)

    @classmethod
    def from_graph(cls, conflicts, stitches=(), *, masks=2, conflict_weight=1.0, stitch_weight=0.1):
        """Build from a conflict graph: ``conflicts`` and ``stitches`` list node pairs
        (``(u, v)`` or ``(u, v, weight)``). Nodes are layout fragments; nodes joined by stitch
        edges are fragments of one feature, which ``masks`` reports by its first fragment.
        """

        self = cls.__new__(cls)
        nodes, pairs = {}, []
        for kind, edges in (("conflict", conflicts), ("stitch", stitches)):
            for edge in edges:
                if len(edge) not in (2, 3) or edge[0] == edge[1]:
                    raise ValueError(f"A {kind} edge must join two different nodes: {edge!r}")
                u, v = (nodes.setdefault(node, len(nodes)) for node in edge[:2])
                weight = finite_real(edge[2], f"{kind} edge weight", nonnegative=True) if len(edge) == 3 else 1.0
                pairs.append((kind, u, v, weight))
        stitch_pairs = np.array([(u, v) for kind, u, v, _ in pairs if kind == "stitch"], dtype=np.int64).reshape(-1, 2)
        n = len(nodes)
        groups = connected_components(csr_matrix((np.ones(len(stitch_pairs)), (stitch_pairs[:, 0], stitch_pairs[:, 1])),
                                                 shape=(n, n)), directed=False)[1] if n else np.empty(0, np.int64)
        # Each feature (stitch-connected fragments) is labelled by its first node.
        first = {}
        for node, group in zip(nodes, groups.tolist()):
            first.setdefault(group, node)
        labels = list(first.values())
        rank = {group: k for k, group in enumerate(first)}
        owner = np.array([rank[g] for g in groups.tolist()], dtype=np.int64)
        conflict = np.array([(u, v) for kind, u, v, _ in pairs if kind == "conflict"], dtype=np.int64).reshape(-1, 2)
        self._setup(labels, owner, conflict, stitch_pairs, masks, conflict_weight, stitch_weight,
                    [w for kind, *_, w in pairs if kind == "conflict"], [w for kind, *_, w in pairs if kind == "stitch"])
        return self

    def _setup(self, labels, owner, conflicts, stitches, masks, conflict_weight, stitch_weight,
               conflict_scale=None, stitch_scale=None):
        self.labels, self.owner = labels, owner
        self.masks = positive_integer(masks, "masks", minimum=2)
        conflict_weight = finite_real(conflict_weight, "conflict_weight", nonnegative=True)
        stitch_weight = finite_real(stitch_weight, "stitch_weight", nonnegative=True)
        self.conflicts = conflicts.reshape(-1, 2)
        self.stitches = stitches.reshape(-1, 2)
        self.conflict_weights = conflict_weight * (np.ones(len(self.conflicts)) if conflict_scale is None else np.array(conflict_scale))
        self.stitch_weights = stitch_weight * (np.ones(len(self.stitches)) if stitch_scale is None else np.array(stitch_scale))
        n = len(owner)
        edges = np.concatenate((self.conflicts, self.stitches))
        graph = csr_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n))
        components = connected_components(graph, directed=False)[1] if n else np.empty(0, np.int64)
        # Masks are interchangeable, so the first fragment of each component takes mask 0.
        self.anchored = np.zeros(n, dtype=bool)
        self.anchored[np.unique(components, return_index=True)[1]] = True

    def _greedy(self):
        """Return the cost of fragments assigned one at a time to their cheapest mask."""

        mask = np.full(len(self.owner), -1)
        neighbours = [[] for _ in self.owner]
        for (a, b), w in zip(self.conflicts.tolist(), self.conflict_weights):
            neighbours[a].append((b, w, True)), neighbours[b].append((a, w, True))
        for (a, b), w in zip(self.stitches.tolist(), self.stitch_weights):
            neighbours[a].append((b, w, False)), neighbours[b].append((a, w, False))
        for f in range(len(self.owner)):
            cost = np.zeros(self.masks)
            for g, w, conflict in neighbours[f]:
                if mask[g] >= 0:
                    cost += w * ((np.arange(self.masks) == mask[g]) if conflict else (np.arange(self.masks) != mask[g]))
            mask[f] = 0 if self.anchored[f] else int(np.argmin(cost))
        return self._cost(mask)[0]

    def _cost(self, mask):
        clash = mask[self.conflicts[:, 0]] == mask[self.conflicts[:, 1]]
        cut = mask[self.stitches[:, 0]] != mask[self.stitches[:, 1]]
        return math.fsum(self.conflict_weights[clash]) + math.fsum(self.stitch_weights[cut]), clash, cut

    def _indicators(self, walls=None):
        """Return per fragment its mask indicators (an expression or a constant per mask).

        Two masks need one binary per fragment. For more, the MILP uses one binary per mask
        and the penalty forms pass ``walls``, per free fragment the binaries d[f,0..k-2] of a
        domain wall read as 1...10...0: mask c is chosen when d[f,c-1] = 1 and d[f,c] = 0
        (d[f,-1] = 1, d[f,k-1] = 0). Annealers move a fragment between masks with one flip
        here, where one-hot needs two.
        """

        n, k = len(self.owner), self.masks
        if k == 2:
            # One binary per fragment: 1 places it on mask 1.
            return [[1 - v, v] for v in (0 if self.anchored[f] else Binary(f"x[{f}]") for f in range(n))]
        rows = []
        for f in range(n):
            if self.anchored[f]:
                rows.append([1, *([0] * (k - 1))])
            elif walls is not None:
                d = [1, *walls[f], 0]
                rows.append([d[c] - d[c + 1] for c in range(k)])
            else:
                rows.append([Binary(f"x[{f},{c}]") for c in range(k)])
        return rows

    def _build(self, formulation, penalty):
        k = self.masks
        walls = None
        if k > 2 and formulation != "MILP":
            walls = {f: [Binary(f"d[{f},{c}]") for c in range(k - 1)]
                     for f in range(len(self.owner)) if not self.anchored[f]}
        x = self._indicators(walls)
        model = Model("mask_decomposition")
        if formulation == "MILP":
            for f, row in enumerate(x):
                if k > 2 and not self.anchored[f]:
                    model.add_constraint(quicksum(row) == 1, label=f"mask[{f}]")
            cost = []
            for e, ((a, b), w) in enumerate(zip(self.conflicts.tolist(), self.conflict_weights)):
                # same >= x_ac + x_bc - 1 for every mask c: the pair shares a mask.
                same = Continuous(f"c[{e}]", 0.0, 1.0)
                for c in range(k):
                    model.add_constraint(same >= x[a][c] + x[b][c] - 1)
                cost.append(float(w) * same)
            for e, ((a, b), w) in enumerate(zip(self.stitches.tolist(), self.stitch_weights)):
                # cut >= x_ac - x_bc for every mask c: the fragments differ.
                cut = Continuous(f"d[{e}]", 0.0, 1.0)
                for c in range(k):
                    model.add_constraint(cut >= x[a][c] - x[b][c])
                cost.append(float(w) * cut)
            model.minimize(quicksum(cost))
            return model
        energy = [float(w) * quicksum(x[a][c] * x[b][c] for c in range(k))
                  for (a, b), w in zip(self.conflicts.tolist(), self.conflict_weights)]
        energy += [float(w) * quicksum(x[a][c] * x[b][d] for c in range(k) for d in range(k) if c != d)
                   for (a, b), w in zip(self.stitches.tolist(), self.stitch_weights)]
        energy = quicksum(energy)
        if walls is not None:
            if penalty is None:
                # A greedy assignment bounds the optimum; no wall assignment scores below
                # the constant plus the negative coefficients; each broken wall costs the weight.
                coefficients, indices, constant = energy.to_binary_quadratic_arrays()
                _, group = np.unique(np.sort(indices, axis=1), axis=0, return_inverse=True)
                merged = np.bincount(group.ravel(), coefficients)
                penalty = strictly_above(self._greedy(), constant + merged[merged < 0].sum())
            # penalty * d[f,c+1] * (1 - d[f,c]) charges a 1 after a 0.
            energy = energy + penalty * quicksum(lower * (1 - upper) for d in walls.values() for upper, lower in zip(d, d[1:]))
        model.minimize(energy)
        return model

    def _decode(self, values, result):
        n, k = len(self.owner), self.masks
        violations = []
        mask = np.zeros(n, dtype=np.int64)
        for f in range(n):
            if self.anchored[f]:
                continue
            if k == 2:
                mask[f] = int(values[f"x[{f}]"] > 0.5)
                continue
            if f"x[{f},0]" in values:  # the one-hot MILP form
                chosen = [c for c in range(k) if values[f"x[{f},{c}]"] > 0.5]
            else:
                # A valid wall steps down once; a broken one steps down at least twice.
                wall = [1, *(values[f"d[{f},{c}]"] for c in range(k - 1)), 0]
                chosen = [c for c in range(k) if wall[c] > wall[c + 1]]
            if len(chosen) != 1:
                violations.append(f"Fragment {f} of feature {self.labels[self.owner[f]]!r} is not assigned exactly one mask")
            mask[f] = chosen[0] if chosen else 0
        objective, clash, cut = self._cost(mask)
        by_feature = [[] for _ in self.labels]
        for feature, color in zip(self.owner, mask.tolist()):
            by_feature[feature].append(color)
        masks = {label: colors[0] if len(colors) == 1 else colors
                 for label, colors in zip(self.labels, by_feature)}
        conflicts = [(self.labels[self.owner[a]], self.labels[self.owner[b]]) for a, b in self.conflicts[clash].tolist()]
        return MaskSolution(objective, tuple(violations), result, masks, conflicts, int(cut.sum()))
