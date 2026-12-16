"""Outlier-robust selection of geometric correspondences (point-cloud and image registration)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from .._base import Solution, Template, distance_matrix, finite_real, flag, real_array
from ..combinatorial.vertex_selection import MaximumIndependentSet


@dataclass(frozen=True)
class CorrespondenceSolution(Solution):
    """``inliers`` lists the selected correspondences ``(source, target)`` by point index;
    ``rotation`` and ``translation`` are the least-squares rigid transform mapping their
    source points onto their targets (``None`` with fewer than two inliers) and ``rmse`` its
    residual. ``objective`` is the total weight of the inliers."""

    inliers: list
    rotation: np.ndarray | None
    translation: np.ndarray | None
    rmse: float | None


class GeometricCorrespondenceSelection(Template):
    """Select the largest (most confident) set of mutually consistent correspondences
    between two point sets, rejecting outliers before estimating the transform.

    ``source`` and ``target`` are point arrays (2-D or 3-D). ``correspondences`` lists
    putative matches ``(i, j)`` or ``(i, j, weight)`` from source point ``i`` to target point
    ``j`` (default: ``source[k]`` to ``target[k]``). Under a rigid motion scaled by
    ``scale`` (default 1), with every point within ``noise_bound`` of its true position, two
    inlier matches preserve their distance: ``| |q_a - q_b| - scale |p_a - p_b| | <= 2
    noise_bound (1 + scale)``; matches that break this cannot both be inliers. With
    ``one_to_one`` (default ``True``) no source or target point is matched twice.
    """

    formulations = MaximumIndependentSet._native

    def __init__(self, source, target, noise_bound, *, correspondences=None, scale=1.0, one_to_one=True):
        self.source = real_array(source, "source", ndim=2)
        self.target = real_array(target, "target", ndim=2)
        if self.source.shape[1] != self.target.shape[1] or self.source.shape[1] not in (2, 3):
            raise ValueError("source and target must be point arrays of the same dimension, 2 or 3")
        self.noise = finite_real(noise_bound, "noise_bound", nonnegative=True)
        self.scale = finite_real(scale, "scale", nonnegative=True)
        if self.scale == 0:
            raise ValueError("scale must be positive")
        if correspondences is None:
            if len(self.source) != len(self.target):
                raise ValueError("Without correspondences, source and target must have the same number of points")
            correspondences = [(k, k) for k in range(len(self.source))]
        pairs, weights = [], []
        for entry in correspondences:
            if len(entry) not in (2, 3):
                raise ValueError(f"Correspondence {entry!r} must be (i, j) or (i, j, weight)")
            try:
                i, j = int(entry[0]), int(entry[1])
            except (ValueError, OverflowError):  # nan or infinite
                i = j = None
            if i is None or entry[0] != i or entry[1] != j or not 0 <= i < len(self.source) or not 0 <= j < len(self.target):
                raise ValueError(f"Correspondence {entry!r} must name existing point indices")
            pairs.append((i, j))
            weights.append(finite_real(entry[2] if len(entry) == 3 else 1.0, "correspondence weight", nonnegative=True))
        self.pairs = pairs
        self.weights = np.array(weights)
        self.one_to_one = flag(one_to_one, "one_to_one")
        p, q = self.source[[i for i, _ in pairs]], self.target[[j for _, j in pairs]]
        dp, dq = distance_matrix(p, "source points"), distance_matrix(q, "target points")
        with np.errstate(over="ignore", invalid="ignore"):
            scaled = self.scale * dp
            bound = 2.0 * self.noise * (1.0 + self.scale)
            rounding = 2.0 ** -48 * np.maximum(dq, scaled)
            inconsistent = np.abs(dq - scaled) > bound + rounding
        # Besides the noise, allow for rounding of the coordinate differences: a few units in
        # the last place of the distances, below which distances cannot be told apart.
        exceptional = ~np.isfinite(scaled) if math.isfinite(bound) else np.ones_like(scaled, dtype=bool)
        if np.any(exceptional):
            factor = Fraction(self.scale)
            exact_bound = 2 * Fraction(self.noise) * (1 + factor)
            for i, j in zip(*np.nonzero(np.triu(exceptional, 1))):
                a, b = factor * Fraction(float(dp[i, j])), Fraction(float(dq[i, j]))
                inconsistent[i, j] = abs(a - b) > exact_bound + max(a, b) / (1 << 48)
        if self.one_to_one:
            src = np.array([i for i, _ in pairs])
            dst = np.array([j for _, j in pairs])
            inconsistent |= (src[:, None] == src[None, :]) | (dst[:, None] == dst[None, :])
        a, b = np.nonzero(np.triu(inconsistent, 1))
        self.core = MaximumIndependentSet(list(zip(a.tolist(), b.tolist())), dict(enumerate(self.weights)))

    def _build(self, formulation, penalty):
        return self.core._build(formulation, penalty)

    def _decode(self, values, result):
        core = self.core._decode(values, result)
        chosen = sorted(core.vertices)
        inliers = [self.pairs[c] for c in chosen]
        rotation = translation = rmse = None
        if len(inliers) >= 2:
            rotation, translation, rmse = self.fit([i for i, _ in inliers], [j for _, j in inliers])
        violations = tuple(v.replace("Nodes", "Correspondences") for v in core.violations)
        return CorrespondenceSolution(core.objective, violations, result, inliers, rotation, translation, rmse)

    def fit(self, source_indices, target_indices):
        """Return the least-squares ``(rotation, translation, rmse)`` (Kabsch, at the given
        scale) mapping the listed source points onto the listed target points."""

        p, q = self.source[list(source_indices)], self.target[list(target_indices)]
        if p.shape != q.shape or len(p) == 0:
            raise ValueError("source and target indices must identify equally sized nonempty point sets")

        def centre(points):
            columns = [list(map(Fraction, column)) for column in points.T.tolist()]
            mean = [sum(column, Fraction()) / len(column) for column in columns]
            centered = [[value - center for value in column] for column, center in zip(columns, mean)]
            size = max((abs(value) for column in centered for value in column), default=0) or 1
            return mean, np.array([[float(value / size) for value in column] for column in centered]).T

        p_mean, p_centered = centre(p)
        q_mean, q_centered = centre(q)
        u, _, vt = np.linalg.svd(p_centered.T @ q_centered)
        flip = np.ones(p.shape[1])
        flip[-1] = np.sign(np.linalg.det(vt.T @ u.T)) or 1.0  # a rotation, not a reflection
        rotation = vt.T @ np.diag(flip) @ u.T
        factor = Fraction(self.scale)
        rotated = [[factor * Fraction(value) for value in row] for row in rotation.tolist()]
        try:
            translation = np.array([float(center - sum(c * v for c, v in zip(row, p_mean)))
                                    for center, row in zip(q_mean, rotated)])
            residual = np.array([[float(Fraction(target) - Fraction(float(shift)) -
                                        sum(c * Fraction(value) for c, value in zip(row, source)))
                                  for target, shift, row in zip(targets, translation, rotated)]
                                 for source, targets in zip(p.tolist(), q.tolist())])
        except OverflowError as exc:
            raise ValueError("The rigid fit exceeds finite coordinate precision") from exc
        largest = np.abs(residual).max(initial=0.0) or 1.0  # scaled, so the squares cannot overflow
        return rotation, translation, float(largest * np.sqrt(((residual / largest) ** 2).sum(axis=1).mean()))
