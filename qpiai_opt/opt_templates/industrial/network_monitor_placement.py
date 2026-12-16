"""Placement of traffic monitors (taps, probes, flow exporters) in a communication network."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .._base import Solution, Template, finite_real, graph_edges, real_array
from ..combinatorial.set_systems import MaximumCoverage, SetCover


@dataclass(frozen=True)
class MonitorSolution(Solution):
    """``monitors`` lists the nodes given a monitor and ``unmonitored`` the links (or flows)
    none of them observes; ``monitored_volume`` is the traffic they observe. ``objective``
    is the monitor cost, or with a budget the monitored volume."""

    monitors: list
    unmonitored: list
    monitored_volume: float


class NetworkMonitorPlacement(Template):
    """Place monitors on network nodes so that traffic is observed at least cost.

    A monitor at a node observes every link incident to it; with ``flows`` (a list of node
    paths, or a mapping from flow label to path) it observes every flow whose path passes
    through it. ``volumes`` weights the links (edge ``weight``, default 1) or flows (default
    1). ``costs`` maps nodes to monitor costs (default 1) and ``candidates`` lists the nodes
    that may host one (default all). Without a ``budget`` every link (or flow) must be
    observed at least cost; with one, the monitor cost stays within it and the observed
    volume is maximized.
    """

    formulations = SetCover._native

    def __init__(self, graph, *, flows=None, volumes=None, costs=None, candidates=None, budget=None):
        explicit_link_volumes = flows is None and volumes is not None
        nodes, edges = graph_edges(graph, parallel=explicit_link_volumes)
        self.kind = "Link" if flows is None else "Flow"
        if flows is None:
            if explicit_link_volumes:
                volumes = real_array(volumes, "volumes", ndim=1, nonnegative=True)
                if len(volumes) != len(edges):
                    raise ValueError("volumes needs one value per link (or flow)")
                directed = bool(getattr(graph, "is_directed", lambda: False)())
                links = {}
                for (u, v, _), amount in zip(edges, volumes):
                    key = (u, v) if directed else (min(u, v), max(u, v))
                    links.setdefault(key, ((u, v), []))[1].append(amount)
                edges = [(u, v, math.fsum(amounts)) for (u, v), amounts in links.values()]
            self.items = through = [(nodes[u], nodes[v]) for u, v, _ in edges]
            volume = [w for _, _, w in edges]
        else:
            pairs = list(flows.items()) if hasattr(flows, "items") else list(enumerate(flows))
            self.items = [label for label, _ in pairs]
            through = [list(path) for _, path in pairs]
            volume = [1.0] * len(pairs) if volumes is None else volumes
            if hasattr(volume, "items"):
                volume = [volume.get(label, 1.0) for label in self.items]
            nodes = list(dict.fromkeys([*nodes, *(node for path in through for node in path)]))
        self.volumes = real_array(volume, "volumes", ndim=1, nonnegative=True)
        if len(self.volumes) != len(self.items):
            raise ValueError("volumes needs one value per link (or flow)")
        self.nodes = list(nodes) if candidates is None else list(dict.fromkeys(candidates))
        missing = [node for node in self.nodes if node not in set(nodes)]
        if missing:
            raise ValueError(f"Candidate {missing[0]!r} is not a node of the network")
        cost = costs or {}
        self.costs = real_array([cost.get(node, 1.0) for node in self.nodes], "costs", nonnegative=True)
        observes = {node: [] for node in self.nodes}
        for item, members in enumerate(through):
            for node in dict.fromkeys(members):
                if node in observes:
                    observes[node].append(item)
        subsets = {node: observes[node] for node in self.nodes}
        if budget is None:
            reachable = {item for items in observes.values() for item in items}
            blind = [self.items[i] for i in range(len(self.items)) if i not in reachable]
            if blind:
                raise ValueError(f"No candidate node can observe {self.kind.lower()} {blind[0]!r}")
            self.budget = None
            self.core = SetCover(subsets, self.costs)
        else:
            self.budget = finite_real(budget, "budget", nonnegative=True)
            self.core = MaximumCoverage(subsets, self.budget, costs=self.costs,
                                        element_weights=dict(enumerate(self.volumes)))

    def _build(self, formulation, penalty):
        return self.core._build(formulation, penalty)

    def _decode(self, values, result):
        core = self.core._decode(values, result)
        position = {node: k for k, node in enumerate(self.nodes)}
        observed = np.zeros(len(self.items), dtype=bool)
        for node in core.selected:
            for e in self.core.members[position[node]]:
                observed[self.core.elements[e]] = True
        volume = math.fsum(self.volumes[observed])
        cost = math.fsum(self.costs[[position[node] for node in core.selected]])
        violations = []
        if self.budget is None:
            violations = [f"{self.kind} {self.items[i]!r} is not monitored" for i in np.flatnonzero(~observed)]
        else:
            violations = core.violations
        objective = cost if self.budget is None else volume
        return MonitorSolution(objective, tuple(violations), result, list(core.selected),
                               [self.items[i] for i in np.flatnonzero(~observed)], volume)
