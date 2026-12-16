"""Maximum-likelihood MIMO signal detection over QAM constellations."""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from ...opt_modeller import Binary, Model
from .._base import (
    Solution,
    Template,
    _exact_integer,
    binary_energy,
    dyadic_penalty,
    finite_real,
    float_array,
)

MODULATIONS = {"BPSK": 2, "QPSK": 4, "16QAM": 16, "64QAM": 64, "256QAM": 256, "1024QAM": 1024}


def _complex_array(values, name):
    raw = np.asarray(values) if isinstance(values, np.ndarray) else np.asarray(values, dtype=object)
    if raw.dtype.kind in "Mm":
        raise ValueError(f"{name} must contain real or complex numbers")
    if raw.dtype.kind in "iu":
        raw = float_array(raw, name)
    elif raw.dtype.kind == "O":
        for value in raw.flat:
            if isinstance(value, (np.datetime64, np.timedelta64)):
                raise ValueError(f"{name} must contain real or complex numbers")
            _exact_integer(value, name)
    return raw.astype(np.complex128)


@dataclass(frozen=True)
class DetectionSolution(Solution):
    """``symbols`` lists the detected symbol of each transmit stream and ``bits`` its Gray
    label (in-phase bits then quadrature bits, most significant first); ``objective`` is
    the squared residual ``||y - H s||^2``."""

    symbols: list
    bits: list


class MIMODetection(Template):
    """Detect the symbols sent over a MIMO channel by maximum likelihood (minimum
    ``||y - H s||^2`` over the constellation), the optimal detector under Gaussian noise.

    ``channel`` is the ``receive x transmit`` complex channel matrix ``H`` and ``received``
    the received vector ``y``. ``modulation`` is ``"BPSK"``, ``"QPSK"``, ``"16QAM"``,
    ``"64QAM"``, ``"256QAM"``, ``"1024QAM"`` or the order of a square QAM. The constellation
    has unit average energy unless ``scale`` gives the spacing factor (points
    ``scale * (+-1, +-3, ...)`` on each axis). Each axis level is encoded exactly by its
    natural-binary bits, so the likelihood is a quadratic form in the bits (an Ising model in
    spin form); the solution reports the usual Gray labels.
    """

    formulations = ("ISING", "QUBO")
    _default = "MILP"  # its exact linearization solves best; the penalty form is kept for annealers

    def __init__(self, channel, received, modulation="QPSK", *, scale=None):
        H = _complex_array(channel, "channel")
        y = _complex_array(received, "received").ravel()
        if H.ndim == 1:
            H = H.reshape(-1, 1)
        if H.ndim != 2 or len(y) != H.shape[0]:
            raise ValueError("channel must be a receive-by-transmit matrix and received one value per receive antenna")
        if not (np.isfinite(H).all() and np.isfinite(y).all()):
            raise ValueError("channel and received must be finite")
        order = MODULATIONS.get(modulation.upper().replace("-", "")) if isinstance(modulation, str) else modulation
        if order is None or not isinstance(order, (int, np.integer)) or order < 2:
            raise ValueError(f"modulation must be one of {', '.join(MODULATIONS)} or a square QAM order")
        self.order = int(order)
        self.real = self.order == 2  # BPSK uses the in-phase axis only
        side = 2 if self.real else math.isqrt(self.order)
        if side * side != self.order and not self.real or side & (side - 1):
            raise ValueError("Only BPSK and square QAM with a power-of-two order are supported")
        self.levels = side
        self.bits = side.bit_length() - 1  # bits per axis
        axes = 1 if self.real else 2
        if scale is None:
            # Average energy of the points +-1, +-3, ... on each axis is (L^2 - 1) / 3.
            scale = 1.0 / math.sqrt(axes * (side * side - 1) / 3.0)
        self.scale = finite_real(scale, "scale")
        if self.scale <= 0:
            raise ValueError("scale must be positive")
        self.H, self.y = H, y
        self.streams = H.shape[1]
        self.axes = axes
        self.linked = self._bit_relations() if self.bits == 1 else ()

    def _bit_relations(self):
        matrix, received, _ = self._real_form()
        numerator, denominator = self.scale.as_integer_ratio()
        pair_rows = np.flatnonzero(np.count_nonzero(matrix, axis=1) == 2)
        if not pair_rows.size:
            return ()
        baseline = received * denominator + numerator * matrix.sum(axis=1)
        step = (2 * numerator) * matrix
        representative = list(range(matrix.shape[1]))
        parity = [0] * len(representative)

        def root(index):
            path = []
            while (parent := representative[index]) != index:
                path.append(index)
                index = parent
            value = 0
            for child in reversed(path):
                value ^= parity[child]
                representative[child] = index
                parity[child] = value
            return index, value

        def join(left, right, flipped):
            a, a_flip = root(left)
            b, b_flip = root(right)
            if a != b:
                a, b = sorted((a, b))
                representative[b] = a
                parity[b] = a_flip ^ b_flip ^ flipped

        pairs = []
        for row in pair_rows:
            left, right = np.flatnonzero(matrix[row])
            base, first, second = int(baseline[row]), int(step[row, left]), int(step[row, right])
            equal = min(base ** 2, (base - first - second) ** 2)
            different = min((base - first) ** 2, (base - second) ** 2)
            if equal != different:
                pairs.append((left, right, equal, different))
        if not pairs:
            return ()

        # Build a witness using the strongest preferences first. These provisional
        # relations only select a concrete assignment and cannot eliminate a solution.
        for left, right, equal, different in sorted(pairs, key=lambda pair: abs(pair[2] - pair[3]), reverse=True):
            join(left, right, int(equal > different))
        residual = baseline.copy()
        changes = {}
        for index, column in enumerate(step.T):
            parent, flipped = root(index)
            if parent not in changes:
                changes[parent] = np.zeros_like(residual)
            if flipped:
                residual -= column
                changes[parent] -= column
            else:
                changes[parent] += column
        upper = int(residual @ residual)
        for change in changes.values():
            trial = residual - change
            energy = int(trial @ trial)
            if energy < upper:
                residual, upper = trial, energy
        upper = min(upper, int(baseline @ baseline))

        # Only certify a relation if violating it costs more in that receiver
        # alone than the complete witness costs across all receivers.
        representative = list(range(matrix.shape[1]))
        parity = [0] * len(representative)
        for left, right, equal, different in pairs:
            if max(equal, different) > upper:
                join(left, right, int(equal > upper))
        if any(index != parent for index, parent in enumerate(representative)):
            return [root(index) for index in range(len(representative))]
        return ()

    def _real_form(self):
        """Return integer arrays ``Mh``, ``My`` and a shift ``k`` with the real form of
        ``y - H s`` exactly ``Hr = Mh / 2**k``, ``yr = My / 2**k`` (columns are the in-phase,
        then the quadrature axis of each stream)."""

        H, y = self.H, self.y
        if self.real:
            Hr, yr = np.vstack((H.real, H.imag)), np.concatenate((y.real, y.imag))
        else:
            Hr = np.block([[H.real, -H.imag], [H.imag, H.real]])
            yr = np.concatenate((y.real, y.imag))
        # Every float is an integer over a power of two, so one shift makes all integers.
        ratios = [value.as_integer_ratio() for value in np.concatenate((Hr.ravel(), yr)).tolist()]
        k = max((den.bit_length() - 1 for _, den in ratios), default=0)
        ints = np.array([num << (k - den.bit_length() + 1) for num, den in ratios], dtype=object)
        return ints[:Hr.size].reshape(Hr.shape), ints[Hr.size:], k

    def _names(self):
        return [f"x[{t},{a},{b}]" for a in range(self.axes) for t in range(self.streams) for b in range(self.bits)]

    def _build(self, formulation, penalty):
        # Axis value = scale * (sum_b 2^(b+1) x_b - (L - 1)) for natural-binary bits x_b, so the
        # residual is d - sum_j w_j Hr[:, c_j] x_j with w_j = scale 2^(b_j+1) and
        # d = yr + scale (L - 1) sum_c Hr[:, c]. The energy ||residual||^2 is expanded in exact
        # integer arithmetic and each coefficient rounded once: rounding intermediate sums
        # instead loses the small differences between symbol vectors that the likelihood ranks.
        Mh, My, k = self._real_form()
        sn, sd = self.scale.as_integer_ratio()  # sd is a power of two
        Md = My * sd + sn * (self.levels - 1) * Mh.sum(axis=1)  # d * 2^k sd
        names = self._names()
        if self.linked:
            chosen = sorted({parent for parent, _ in self.linked})
            groups = {parent: index for index, parent in enumerate(chosen)}
            compressed = np.zeros((Mh.shape[0], len(chosen)), dtype=object)
            for index, (parent, flipped) in enumerate(self.linked):
                if flipped:
                    compressed[:, groups[parent]] -= Mh[:, index]
                    Md -= (2 * sn) * Mh[:, index]
                else:
                    compressed[:, groups[parent]] += Mh[:, index]
            Mh = compressed
            names = [names[index] for index in chosen]
        gram = Mh.T @ Mh  # Hr^T Hr * 4^k
        correlation = Mh.T @ Md  # Hr^T d * 4^k sd
        den = sd * sd << 2 * k
        x = [Binary(name) for name in names]
        column = np.arange(len(x)) // self.bits  # the axis column of each bit
        power = np.arange(len(x)) % self.bits + 1  # w_j = scale * 2**power[j]
        columns = column.tolist()
        powers = power.tolist()
        linear_num = [(sn * sn * gram[c, c] << 2 * b) - (sn * correlation[c] << b + 1)
                      for c, b in zip(columns, powers)]
        offset_num = Md @ Md

        def coupling(i, j):
            return 2 * sn * sn * gram[columns[i], columns[j]] << (powers[i] + powers[j])

        # If flipping a bit always improves the exact likelihood, it cannot be wrong
        # in any optimum. Substitute such a bit when its energy scale would otherwise
        # drown out the entire reduced likelihood. Keep its original name and value
        # through a penalty that exceeds a feasible reduced energy.
        fixed = {}
        for i in sorted(range(len(x)), key=lambda j: abs(linear_num[j]), reverse=True):
            reduced = [j for j in range(len(x)) if j != i and j not in fixed]
            if not reduced:
                break
            delta = linear_num[i]
            value = int(delta < 0)
            next_offset = offset_num + value * delta
            if abs(delta) <= (next_offset << 26):
                continue
            interactions = [coupling(i, j) for j in reduced]
            margin = abs(delta) - sum(max(0, c if value else -c) for c in interactions)
            next_linear = [linear_num[j] + value * c for j, c in zip(reduced, interactions)]
            if margin <= (max(next_offset, max(map(abs, next_linear))) << 26):
                continue
            if any(abs(coupling(j, k)) << 26 >= margin
                   for ix, j in enumerate(reduced) for k in reduced[ix + 1:]):
                continue
            fixed[i] = value
            offset_num = next_offset
            for j, coefficient in zip(reduced, next_linear):
                linear_num[j] = coefficient
        active = np.array([i for i in range(len(x)) if i not in fixed], dtype=np.int64)
        first, second = np.triu_indices(len(active), k=1)
        first, second = active[first], active[second]
        # Multiplying every energy by the same power of two preserves likelihood order.
        # Keep extreme channels out of the subnormal range before converting to floats.
        largest = max(abs(offset_num), max((abs(linear_num[i]) for i in active), default=0))
        largest_coupling = int(np.abs(gram).max(initial=0)) * (2 * sn * sn) << (2 * max(powers, default=0))
        scale_shift = den.bit_length() - max(largest, largest_coupling).bit_length()
        if max(largest, largest_coupling) and scale_shift > 500:
            den >>= scale_shift
        try:
            offset = offset_num / den
            weight = dyadic_penalty(offset) if fixed else 0.0
            linear = [((1 - 2 * fixed[i]) * weight if i in fixed else value / den)
                      for i, value in enumerate(linear_num)]
            if fixed:
                quadratic = [coupling(i, j) / den for i, j in zip(first.tolist(), second.tolist())]
            else:
                base = np.array([[2 * sn * sn * entry / den for entry in row]
                                 for row in gram.tolist()]).reshape(gram.shape)
                pair_base = base[column[first], column[second]]
                with np.errstate(over="ignore", under="ignore"):
                    quadratic = np.ldexp(pair_base, power[first] + power[second])
                for j in np.flatnonzero(np.abs(pair_base) < np.finfo(np.float64).tiny):
                    quadratic[j] = coupling(first[j], second[j]) / den
            offset = math.fsum((offset, weight * sum(fixed.values())))
        except OverflowError as exc:
            raise ValueError("The likelihood of this channel and received signal exceeds the float range") from exc
        if not np.isfinite(quadratic).all():
            raise ValueError("The likelihood of this channel and received signal exceeds the float range")
        if any(linear_num[i] and not linear[i] for i in active) or any(
            coupling(first[j], second[j]) for j in np.flatnonzero(np.asarray(quadratic) == 0)
        ):
            raise ValueError("This channel's likelihood differences span more than the supported float range")
        energy = binary_energy(x, (np.arange(len(x)), linear), (first, second, quadratic), offset)
        model = Model("mimo_detection")
        model.minimize(energy)
        return model

    def _indices(self, values):
        names = self._names()
        if self.linked:
            bits = [int(values[names[parent]] > 0.5) ^ flipped for parent, flipped in self.linked]
        else:
            bits = [int(values[name] > 0.5) for name in names]
        bits = np.array(bits, dtype=np.int64).reshape(self.axes, self.streams, self.bits)
        return (bits * (1 << np.arange(self.bits))).sum(axis=2)

    def _squared_residual(self, indices):
        Mh, My, k = self._real_form()
        sn, sd = self.scale.as_integer_ratio()
        points = np.array([sn * (2 * i - (self.levels - 1)) for i in indices.ravel().tolist()], dtype=object)
        residual = My * sd - Mh @ points  # (y - H s) * 2^k sd
        return Fraction(residual @ residual, sd * sd << 2 * k)

    def _source_objective(self, values):
        return self._squared_residual(self._indices(values))

    def _decode(self, values, result):
        index = self._indices(values)
        level = self.scale * (2 * index - (self.levels - 1))
        symbols = level[0] + (1j * level[1] if self.axes == 2 else 0)
        gray = index ^ (index >> 1)
        labels = [tuple(int(g >> b & 1) for a in range(self.axes) for g in [gray[a, t]] for b in reversed(range(self.bits)))
                  for t in range(self.streams)]
        objective = float(self._squared_residual(index))
        return DetectionSolution(objective, (), result, [complex(s) for s in symbols], labels)
