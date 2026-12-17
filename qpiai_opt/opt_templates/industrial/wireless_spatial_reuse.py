"""Link scheduling with spatial reuse under the protocol (conflict) or physical (SINR) interference model."""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from ...opt_modeller import Binary, Continuous, Model, dot, quicksum
from ...opt_modeller.utils.exceptions import NumericalStabilityError
from .._base import (
    Solution,
    Template,
    binary_energy,
    finite_real,
    flag,
    positive_integer,
    real_array,
    strictly_above,
)


@dataclass(frozen=True)
class SpatialReuseSolution(Solution):
    """``active`` maps each scheduled link to its channel, ``powers`` gives their transmit
    powers and ``sinr`` their signal-to-interference-plus-noise ratios (physical model).
    ``objective`` is the total weight of the scheduled links."""

    active: dict
    powers: dict
    sinr: dict


class WirelessSpatialReuse(Template):
    """Choose the links that transmit together, and their channels, to maximize the
    scheduled weight (throughput, queue backlog, utility) under interference.

    ``weights`` gives each link's weight (links are numbered by position). In the protocol
    model, ``conflicts`` lists pairs of links that cannot share a channel (from interference
    or guard zones). In the physical model, ``gains[k][l]`` is the channel gain from link
    ``k``'s transmitter to link ``l``'s receiver; a scheduled link needs
    ``gains[l][l] p_l / (noise + sum_k gains[k][l] p_k) >= sinr_threshold`` over the other
    links ``k`` on its channel. Powers are ``powers`` (one value or one per link), or, with
    ``power_control=True`` and a positive ``noise``, chosen up to them. Both models may apply
    together. ``channels`` orthogonal channels are available and each link uses at most one.
    """

    formulations = ("MILP", "QUBO")

    def __init__(self, weights, *, conflicts=None, gains=None, noise=None, sinr_threshold=None, powers=1.0,
                 power_control=False, channels=1):
        self.weights = real_array(weights, "weights", ndim=1)
        n = len(self.weights)
        self.channels = positive_integer(channels, "channels")
        pairs = set()
        for pair in conflicts or []:
            a, b = (positive_integer(v, "conflicting link", minimum=0) for v in pair)
            if a >= n or b >= n:
                raise ValueError(f"Conflict {tuple(pair)!r} names a link outside 0..{n - 1}")
            if a != b:
                pairs.add((min(a, b), max(a, b)))
        self.conflicts = np.array(sorted(pairs), dtype=np.int64).reshape(-1, 2)
        self.gains = None
        allow_enabling_links = False
        if gains is not None:
            self.gains = real_array(gains, "gains", ndim=2, nonnegative=True)
            if self.gains.shape != (n, n):
                raise ValueError(f"gains must be a {n}x{n} matrix (transmitter by receiver)")
            if noise is None or sinr_threshold is None:
                raise ValueError("The physical model needs noise and sinr_threshold")
            self.noise = finite_real(noise, "noise", nonnegative=True)
            self.threshold = finite_real(sinr_threshold, "sinr_threshold", nonnegative=True)
            powers = real_array(powers, "powers", nonnegative=True)
            if powers.shape not in ((), (n,)):
                raise ValueError("powers must be one value or one per link")
            self.powers = np.broadcast_to(powers, (n,)).astype(float)
            self.power_control = flag(power_control, "power_control")
            if self.power_control and self.noise == 0 and self.threshold > 0:
                raise ValueError("power_control needs a positive noise: without noise the SINR depends only on power "
                                 "ratios, so links at zero power would meet any threshold")
            # A link that fails the threshold alone, at full power, can never be scheduled.
            signal = [Fraction(float(gain)) * Fraction(float(power))
                      for gain, power in zip(np.diag(self.gains), self.powers)]
            required = Fraction(self.threshold) * Fraction(self.noise)
            self.usable = np.array([value >= required and (value > 0 or not self.threshold)
                                    for value in signal], dtype=bool)
            self._variable_power = self.power_control and self.threshold > 0
            # At zero noise and threshold, an interfering link can make a zero
            # signal ratio defined. Its scheduling weight may be nonpositive.
            allow_enabling_links = not (self.noise or self.threshold) and any(
                not value and weight > 0 for value, weight in zip(signal, self.weights)
            )
        else:
            self.usable = np.ones(n, dtype=bool)
        self.candidates = np.flatnonzero(self.usable & ((self.weights > 0) | allow_enabling_links))

    def _formulation(self, formulation):
        # The physical model's default is its exact MILP.
        return super()._formulation("MILP" if formulation is None and self.gains is not None else formulation)

    def _build(self, formulation, penalty):
        k = self.channels
        links = self.candidates.tolist()
        x = {(link_index, c): Binary(f"x[{link_index},{c}]") for link_index in links for c in range(k)}
        conflicts = [(a, b) for a, b in self.conflicts.tolist() if (a, 0) in x and (b, 0) in x]
        model = Model("spatial_reuse")
        if formulation == "QUBO":
            if self.gains is not None:
                raise ValueError("The SINR constraints of the physical model have no exact QUBO form; use formulation='MILP'")
            keys = list(x)
            position = {key: i for i, key in enumerate(keys)}
            if penalty is None:
                # Dropping one link of a violated pair loses at most the largest weight.
                penalty = strictly_above(float(self.weights[links].max(initial=0.0)))
            first = [position[a, c] for a, b in conflicts for c in range(k)]
            second = [position[b, c] for a, b in conflicts for c in range(k)]
            first += [position[link_index, c] for link_index in links for c in range(k) for d in range(c + 1, k)]
            second += [position[link_index, d] for link_index in links for c in range(k) for d in range(c + 1, k)]
            gain = np.array([self.weights[link_index] for link_index, _ in keys])
            model.maximize(binary_energy(list(x.values()), (np.arange(len(keys)), gain),
                                         (np.array(first, dtype=np.int64), np.array(second, dtype=np.int64),
                                          np.full(len(first), -penalty))))
            return model
        for link_index in links:
            if k > 1:
                model.add_constraint(quicksum(x[link_index, c] for c in range(k)) <= 1, label=f"channel[{link_index}]")
        for a, b in conflicts:
            for c in range(k):
                model.add_constraint(x[a, c] + x[b, c] <= 1)
        if self.gains is not None:
            self._sinr_constraints(model, x, links)
        model.maximize(dot([float(self.weights[link_index]) for link_index, _ in x], list(x.values())))
        return model

    def _sinr_constraints(self, model, x, links):
        def scaled_expression(coefficient, expression):
            # The gains and powers are binary fractions. Retain the parts of
            # their products so the inactive link bound uses the same terms.
            parts = []
            while coefficient:
                value = float(coefficient)
                if not value:
                    raise NumericalStabilityError("A normalized SINR coefficient is below binary64 resolution")
                parts.append(value * expression)
                coefficient -= Fraction(value)
            return quicksum(parts)

        G = self.gains
        beta = Fraction(self.threshold)
        required = beta * Fraction(self.noise)
        caps = {m: Fraction(float(self.powers[m])) for m in links}
        rows = {}
        for link in links:
            signal = Fraction(float(G[link, link])) * caps[link]
            incoming = {m: Fraction(float(G[m, link])) * caps[m]
                        for m in links if m != link and G[m, link] and caps[m]}
            if not beta:
                if not self.noise and not signal:
                    rows[link] = incoming
                continue
            interference = {m: beta * gain for m, gain in incoming.items()}
            worst = sum(interference.values(), required)
            if not self._variable_power and signal >= worst:
                continue
            largest = max(signal, worst)
            unit = Fraction(2) ** (largest.numerator.bit_length() - largest.denominator.bit_length())
            rows[link] = (signal / unit, required / unit, {m: value / unit for m, value in interference.items()})
        for c in range(self.channels):
            if not beta:
                for link, incoming in rows.items():
                    model.add_constraint(x[link, c] <= quicksum(x[m, c] for m in incoming), label=f"sinr[{link},{c}]")
                continue
            power = {link: x[link, c] for link in links}
            if self._variable_power:
                power = {link: Continuous(f"p[{link},{c}]", 0.0, 1.0) for link in links}
                for link in links:
                    model.add_constraint(power[link] <= x[link, c])
            for link, (signal, required, incoming) in rows.items():
                selected = x[link, c]
                interference = quicksum(scaled_expression(value, power[m] + selected - 1)
                                        for m, value in incoming.items())
                if self._variable_power:
                    residual = interference + scaled_expression(required, selected) - scaled_expression(signal, power[link])
                else:
                    residual = interference + scaled_expression(required - signal, selected)
                model.add_constraint(residual <= 0, label=f"sinr[{link},{c}]")

    def _decode(self, values, result):
        k = self.channels
        active, violations = {}, []
        for link_index in self.candidates.tolist():
            chosen = [c for c in range(k) if values[f"x[{link_index},{c}]"] > 0.5]
            if len(chosen) > 1:
                violations.append(f"Link {link_index} is scheduled on {len(chosen)} channels")
            if chosen:
                active[link_index] = chosen[0]
        violations += [f"Links {a} and {b} conflict on channel {active[a]}" for a, b in self.conflicts.tolist()
                       if a in active and b in active and active[a] == active[b]]
        powers, sinr = {}, {}
        if self.gains is not None:
            for link_index, c in active.items():
                fraction = float(values[f"p[{link_index},{c}]"]) if self._variable_power else 1.0
                powers[link_index] = float(self.powers[link_index]) * max(fraction, 0.0)
            exact_power = {link: Fraction(power) for link, power in powers.items()}
            for link_index, c in active.items():
                interference = sum((Fraction(float(self.gains[m, link_index])) * exact_power[m]
                                    for m, d in active.items() if d == c and m != link_index), Fraction(self.noise))
                signal = Fraction(float(self.gains[link_index, link_index])) * exact_power[link_index]
                if not interference and not signal:
                    sinr[link_index] = math.nan
                    violations.append(f"Link {link_index} has undefined SINR because signal and interference plus noise are both zero")
                    continue
                if interference:
                    ratio = signal / interference
                    try:
                        sinr[link_index] = float(ratio)
                    except OverflowError:
                        sinr[link_index] = math.inf
                else:
                    sinr[link_index] = math.inf
                required = Fraction(self.threshold) * interference
                relative_tolerance = Fraction(1, 10**6) if self._variable_power else Fraction()
                if signal < required * (1 - relative_tolerance):
                    violations.append(f"Link {link_index} has SINR {sinr[link_index]:g} below the threshold {self.threshold:g}")
        objective = math.fsum(self.weights[list(active)])
        return SpatialReuseSolution(objective, tuple(violations), result, active, powers, sinr)
