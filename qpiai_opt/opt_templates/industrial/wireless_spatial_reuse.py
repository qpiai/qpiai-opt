"""Link scheduling with spatial reuse under the protocol (conflict) or physical (SINR) interference model."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ...opt_modeller import Binary, Continuous, Model, dot, quicksum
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

_TOLERANCE = 1e-6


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
            alone = np.diag(self.gains) * self.powers
            self.usable = alone >= self.threshold * self.noise * (1 - _TOLERANCE)
            self.usable &= alone > 0 if self.threshold > 0 else True
        else:
            self.usable = np.ones(n, dtype=bool)
        self.candidates = np.flatnonzero(self.usable & (self.weights > 0))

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
        G, beta = self.gains, self.threshold
        for c in range(self.channels):
            if self.power_control:
                power = {link_index: Continuous(f"p[{link_index},{c}]", 0.0, float(self.powers[link_index])) for link_index in links}
                for link_index in links:
                    model.add_constraint(power[link_index] <= float(self.powers[link_index]) * x[link_index, c])
            else:
                power = {link_index: float(self.powers[link_index]) * x[link_index, c] for link_index in links}
            for link_index in links:
                others = [m for m in links if m != link_index and G[m, link_index] > 0]
                # Most interference plus noise the link can see, scaled by the threshold.
                worst = beta * (self.noise + math.fsum(G[m, link_index] * self.powers[m] for m in others))
                interference = beta * (self.noise + quicksum(float(G[m, link_index]) * power[m] for m in others))
                signal = float(G[link_index, link_index]) * power[link_index]
                if self.power_control:
                    model.add_constraint(signal >= interference - worst * (1 - x[link_index, c]), label=f"sinr[{link_index},{c}]")
                elif worst > G[link_index, link_index] * self.powers[link_index]:
                    model.add_constraint(signal >= interference - worst * (1 - x[link_index, c]), label=f"sinr[{link_index},{c}]")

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
                powers[link_index] = max(float(values[f"p[{link_index},{c}]"]), 0.0) if self.power_control else float(self.powers[link_index])
            for link_index, c in active.items():
                interference = self.noise + math.fsum(self.gains[m, link_index] * powers[m] for m, d in active.items() if d == c and m != link_index)
                signal = self.gains[link_index, link_index] * powers[link_index]
                sinr[link_index] = signal / interference if interference > 0 else math.inf if signal > 0 else math.nan
                if signal < self.threshold * interference * (1 - _TOLERANCE):
                    violations.append(f"Link {link_index} has SINR {sinr[link_index]:g} below the threshold {self.threshold:g}")
        objective = math.fsum(self.weights[list(active)])
        return SpatialReuseSolution(objective, tuple(violations), result, active, powers, sinr)
