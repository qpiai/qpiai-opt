"""Maximum-likelihood decoding of binary linear codes (codeword and syndrome decoding)."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_array, issparse

from ...opt_modeller import Binary, Integer, Model, quicksum
from .._base import (
    Solution,
    Template,
    polynomial,
    real_array,
    slack_weights,
    squared_penalty,
    strictly_above,
)

_CHUNK = 8  # most variables in one parity term of the HUBO formulation


@dataclass(frozen=True)
class DecodingSolution(Solution):
    """``bits`` is the decoded codeword (or, in syndrome decoding, the error pattern) and
    ``unsatisfied`` lists the parity checks it fails. ``objective`` is the log-likelihood
    cost ``sum_i LLR_i * bits_i`` over bits with finite LLR (lower is more likely)."""

    bits: list
    unsatisfied: list


class ErrorCorrectionDecoding(Template):
    """Find the most likely codeword of a binary linear code, or the most likely error
    pattern for a syndrome.

    ``parity_check`` is the code's parity-check matrix ``H`` (dense or SciPy sparse).
    Codeword decoding takes the channel output as ``llr`` (``log P(bit = 0) / P(bit = 1)``
    per bit), as hard ``received`` bits with the binary symmetric channel's ``error_rate``,
    or as ``received`` BPSK values (bit 0 sent as +1) with the AWGN ``noise_variance``.
    Syndrome decoding (``syndrome`` given) finds the error pattern ``e`` with ``H e =
    syndrome`` of greatest prior probability, from per-bit ``error_rate`` (one value or one
    per bit) or prior ``llr``; by default the pattern of fewest errors. An infinite LLR (or an
    error rate of 0 or 1) fixes a bit.
    """

    formulations = ("MILP", "HUBO", "QUBO")

    def __init__(self, parity_check, *, llr=None, received=None, error_rate=None, noise_variance=None, syndrome=None):
        self.sparse = issparse(parity_check)
        if self.sparse:
            H = parity_check.tocoo()
            if H.ndim != 2:
                raise ValueError("parity_check must have two dimensions")
            data = real_array(H.data, "parity_check", ndim=1)
            H = csr_array((data, (H.row, H.col)), shape=H.shape)
            H.eliminate_zeros()
            entries = H.data
        else:
            H = entries = real_array(parity_check, "parity_check", ndim=2)
        if not np.isin(entries, (0, 1)).all():
            raise ValueError("parity_check must hold only 0 and 1")
        self.H = H.astype(bool)
        m, n = self.H.shape
        if syndrome is None:
            self.target = np.zeros(m, dtype=bool)
            self.costs = self._channel_llr(n, llr, received, error_rate, noise_variance)
        else:
            if received is not None or noise_variance is not None:
                raise ValueError("Syndrome decoding takes error_rate or llr, not received values")
            target = real_array(syndrome, "syndrome", ndim=1)
            if len(target) != m or not np.isin(target, (0, 1)).all():
                raise ValueError(f"syndrome must hold one bit per parity check ({m})")
            self.target = target.astype(bool)
            if llr is not None and error_rate is not None:
                raise ValueError("Give either error_rate or llr")
            if llr is not None:
                self.costs = self._llr(llr, n)
            elif error_rate is not None:
                self.costs = self._rate_llr(error_rate, n)
            else:
                self.costs = np.ones(n)
        self.fixed = np.where(np.isposinf(self.costs), 0, np.where(np.isneginf(self.costs), 1, -1))
        self.free = np.flatnonzero(self.fixed < 0)
        # Parity each check needs from its free bits once fixed bits are accounted for.
        self.parity = self.target ^ (self.H[:, self.fixed == 1].sum(axis=1) % 2 == 1)
        self.free_matrix = self.H[:, self.free] if self.sparse else None
        self.reference = self._particular_solution()
        if self.reference is None:
            raise ValueError("No bit pattern satisfies the parity checks with the given syndrome and fixed bits")

    @staticmethod
    def _llr(values, n):
        llr = real_array(values, "llr", ndim=1, allow_infinite=True)
        if len(llr) != n:
            raise ValueError(f"llr needs one value per code bit ({n})")
        return llr

    @staticmethod
    def _rate_llr(error_rate, n):
        rate = real_array(error_rate, "error_rate")
        if rate.shape not in ((), (n,)) or (rate < 0).any() or (rate > 1).any():
            raise ValueError(f"error_rate must be one probability or one per code bit ({n})")
        rate = np.broadcast_to(rate, (n,))
        with np.errstate(divide="ignore"):
            return np.log1p(-rate) - np.log(rate)

    def _channel_llr(self, n, llr, received, error_rate, noise_variance):
        channels = (llr is not None) + (error_rate is not None) + (noise_variance is not None)
        if channels != 1 or (received is None) != (llr is not None):
            raise ValueError("Give llr, or received with error_rate (BSC), or received with noise_variance (AWGN)")
        if llr is not None:
            return self._llr(llr, n)
        values = real_array(received, "received", ndim=1)
        if len(values) != n:
            raise ValueError(f"received needs one value per code bit ({n})")
        if error_rate is not None:
            if not np.isin(values, (0, 1)).all():
                raise ValueError("received must hold hard bits (0 or 1) on the binary symmetric channel")
            # A received 1 flips the sign of the bit's reliability.
            return np.where(values == 1, -1.0, 1.0) * self._rate_llr(error_rate, n)
        variance = real_array(noise_variance, "noise_variance")
        if variance.ndim != 0 or not variance > 0:
            raise ValueError("noise_variance must be a positive number")
        variance = float(variance)
        large = np.abs(values) > np.finfo(float).max / 2
        llr = np.empty_like(values)
        with np.errstate(over="ignore", under="ignore"):
            llr[~large] = (2.0 * values[~large]) / variance
            llr[large] = 2.0 * (values[large] / variance)
        if not np.isfinite(llr).all() or np.any((llr == 0) & (values != 0)):
            raise ValueError("AWGN log-likelihood ratios are outside the supported numeric range")
        return llr

    def _particular_solution(self):
        """Return free-bit values satisfying every check (GF(2) elimination), or ``None``."""

        if self.sparse:
            pivots = {}
            x = np.zeros(len(self.free), dtype=bool)
            for indices, rhs in self._free_checks():
                members = set(indices.tolist())
                while members:
                    col = min(members)
                    members.remove(col)
                    if col not in pivots:
                        pivots[col] = members or (), rhs
                        break
                    previous, target = pivots[col]
                    members.symmetric_difference_update(previous)
                    rhs ^= target
                else:
                    if rhs:
                        return None
            for col in sorted(pivots, reverse=True):
                members, rhs = pivots[col]
                x[col] = rhs ^ (sum(bool(x[i]) for i in members) % 2)
            return x

        A = self.H[:, self.free].copy()
        b = self.parity.copy()
        pivots, row = [], 0
        for col in range(A.shape[1]):
            hits = np.flatnonzero(A[row:, col]) + row if row < len(A) else []
            if not len(hits):
                continue
            pivot = hits[0]
            A[[row, pivot]], b[[row, pivot]] = A[[pivot, row]], b[[pivot, row]]
            others = np.flatnonzero(A[:, col])
            others = others[others != row]
            A[others] ^= A[row]
            b[others] ^= b[row]
            pivots.append(col)
            row += 1
        if b[row:].any():
            return None
        x = np.zeros(A.shape[1], dtype=bool)
        x[pivots] = b[:row]
        return x

    def _free_checks(self):
        """Return each check's free-bit positions (into ``free``) and required parity."""

        if self.sparse:
            matrix = self.free_matrix
            for a, b, parity in zip(matrix.indptr, matrix.indptr[1:], self.parity):
                yield matrix.indices[a:b], bool(parity)
        else:
            for j, parity in enumerate(self.parity):
                yield np.flatnonzero(self.H[j, self.free]), bool(parity)

    def _build(self, formulation, penalty):
        x = [Binary(f"x[{i}]") for i in self.free]
        cost = self.costs[self.free]
        model = Model("decoding")
        objective = quicksum(float(c) * v for c, v in zip(cost, x) if c)
        checks = [(bits, parity) for bits, parity in self._free_checks() if len(bits)]
        if formulation == "MILP":
            for j, (bits, parity) in enumerate(checks):
                # Bits set in a check minus twice an integer equal its parity.
                half = (len(bits) - parity) // 2
                even = quicksum(x[i] for i in bits) - int(parity)
                if half:
                    model.add_constraint(even == 2 * Integer(f"k[{j}]", 0, half), label=f"check[{j}]")
                else:
                    model.add_constraint(even == 0, label=f"check[{j}]")
            model.minimize(objective)
            return model
        if penalty is None:
            # A solution satisfying every check costs the reference pattern's cost at most;
            # no assignment costs less than the sum of negative LLRs; violations cost the weight.
            upper = math.fsum(cost[self.reference])
            penalty = strictly_above(upper, math.fsum(np.minimum(cost, 0.0)))
        if formulation == "QUBO":
            variables, groups, coefficients, targets = list(x), [], [], []
            for j, (bits, parity) in enumerate(checks):
                weights = slack_weights((len(bits) - parity) // 2)
                start = len(variables)
                variables += [Binary(f"t[{j},{b}]") for b in range(len(weights))]
                groups.append(np.concatenate((bits, np.arange(start, len(variables)))).astype(np.int64))
                coefficients.append(np.concatenate((np.ones(len(bits)), -2.0 * np.asarray(weights, dtype=float))))
                targets.append(float(parity))
            model.minimize(objective + squared_penalty(variables, groups, coefficients, targets, penalty))
            return model
        terms, constant = [], 0.0
        for j, (bits, parity) in enumerate(checks):
            members = [x[i] for i in bits]
            link = 0
            while members:
                # Parities of more than _CHUNK bits are chained through auxiliary parity bits.
                last = len(members) <= _CHUNK
                chunk, members = (members, []) if last else (members[:_CHUNK - 1], members[_CHUNK - 1:])
                if not last:
                    carry = Binary(f"a[{j},{link}]")
                    chunk, members = chunk + [carry], [carry] + members
                    link += 1
                more, offset = _parity_penalty(penalty, chunk, parity if last else False)
                terms += more
                constant += offset
        model.minimize(objective + polynomial(terms, constant))
        return model

    def _decode(self, values, result):
        bits = self.fixed == 1
        for i in self.free:
            bits[i] = values[f"x[{i}]"] > 0.5
        unsatisfied = np.flatnonzero((self.H[:, bits].sum(axis=1) % 2 == 1) != self.target)
        violations = tuple(f"Parity check {j} is not satisfied" for j in unsatisfied)
        finite = np.isfinite(self.costs)
        objective = math.fsum(self.costs[finite & bits])
        return DecodingSolution(objective, violations, result, bits.astype(int).tolist(), unsatisfied.tolist())


def _parity_penalty(weight, variables, odd):
    """Return terms and constant of ``weight`` times the indicator that the parity of
    ``variables`` differs from ``odd``: ``weight * (1 - (-1)^odd * prod(1 - 2 v)) / 2``."""

    sign = -1.0 if odd else 1.0
    terms = []
    for size in range(1, len(variables) + 1):
        coefficient = -sign * weight / 2 * (-2.0) ** size
        terms += [(coefficient, subset) for subset in itertools.combinations(variables, size)]
    return terms, weight / 2 * (1 - sign)
