"""Assignment templates: linear (rectangular, partial), generalized and quadratic assignment."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from ...opt_modeller import Binary, Continuous, Model, dot, quicksum
from .._base import (
    Solution,
    Template,
    binary_budget_penalty,
    binary_energy,
    budget_exceeded,
    count_penalty,
    dyadic_penalty,
    flag,
    float_array,
    integer_array,
    positive_integer,
    real_array,
    squared_penalty,
    strictly_above,
)


@dataclass(frozen=True)
class AssignmentSolution(Solution):
    """``assignment`` maps each assigned row (agent, facility) to its column (task, location)."""

    assignment: dict


def _cost_matrix(costs, name="costs"):
    """Return costs with forbidden pairs (``inf`` or ``nan``) zeroed and the allowed-pair mask."""

    try:
        matrix = float_array(costs, name)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a matrix of real numbers") from exc
    if matrix.ndim != 2:
        raise ValueError(f"{name} must be 2-dimensional, got shape {matrix.shape}")
    if np.isneginf(matrix).any():
        raise ValueError(f"{name} cannot contain -inf; use inf or nan to forbid a pair")
    allowed = np.isfinite(matrix)
    return np.where(allowed, matrix, 0.0), allowed


class LinearAssignment(Template):
    """Minimum-cost assignment of rows to columns, each used at most once.

    ``costs`` may be rectangular; ``inf`` (or ``nan``) marks a forbidden pair. ``size`` is
    the number of pairs to assign (partial assignment); by default every row or every
    column, whichever is fewer, is assigned. ``maximize=True`` maximizes instead.
    """

    formulations = ("LP", "MILP", "QUBO")

    def __init__(self, costs, *, size=None, maximize=False):
        self.costs, self.allowed = _cost_matrix(costs)
        maximize = flag(maximize, "maximize")
        self.maximize = maximize
        self.size = min(self.costs.shape) if size is None else positive_integer(size, "size", minimum=0)
        if self.size > min(self.costs.shape):
            raise ValueError(f"size cannot exceed {min(self.costs.shape)}")
        self.pairs = list(zip(*np.nonzero(self.allowed)))

    def _build(self, formulation, penalty):
        rows, columns = self.costs.shape
        if formulation == "QUBO":
            return self._qubo(penalty)
        make = (lambda name: Continuous(name, 0.0, 1.0)) if formulation == "LP" else Binary
        x = {(i, j): make(f"x[{i},{j}]") for i, j in self.pairs}
        model = Model("linear_assignment")
        by_row = [[x[i, j] for j in range(columns) if (i, j) in x] for i in range(rows)]
        by_column = [[x[i, j] for i in range(rows) if (i, j) in x] for j in range(columns)]
        for i, members in enumerate(by_row):
            if members:
                model.add_constraint(quicksum(members) <= 1, label=f"row[{i}]")
        for j, members in enumerate(by_column):
            if members:
                model.add_constraint(quicksum(members) <= 1, label=f"column[{j}]")
        model.add_constraint(quicksum(x.values()) == self.size, label="size")
        cost = dot([float(self.costs[pair]) for pair in x], list(x.values()))
        (model.maximize if self.maximize else model.minimize)(cost)
        return model

    def _qubo(self, penalty):
        pairs = np.array(self.pairs, dtype=np.int64).reshape(-1, 2)
        x = [Binary(f"x[{i},{j}]") for i, j in pairs.tolist()]
        cost = self.costs[pairs[:, 0], pairs[:, 1]] * (-1.0 if self.maximize else 1.0)
        if penalty is None:
            # No selection of pairs, feasible or not, costs more or less than the sums of the
            # positive and negative costs; every violation costs the weight.
            penalty = strictly_above(math.fsum(np.abs(cost)))
        positions = np.arange(len(x))
        energy = binary_energy(x, (positions, cost))
        if self.size == 0:
            energy += binary_energy(x, (positions, np.full(len(x), penalty)))
        else:
            rows, columns = self.costs.shape
            by_row = [[] for _ in range(rows)]
            by_column = [[] for _ in range(columns)]
            for position, (row, column) in enumerate(self.pairs):
                by_row[row].append(position)
                by_column[column].append(position)
            counted, limited = (by_row, by_column) if rows <= columns else (by_column, by_row)
            energy += count_penalty(x, limited, 0, 1, penalty)
            if self.size == len(counted):
                energy += count_penalty(x, counted, 1, 1, penalty)
            else:
                # Count matched rows or columns, so the cardinality term couples indicators
                # without coupling every pair of assignment variables.
                active_groups = [(index, members) for index, members in enumerate(counted) if members]
                variables = x + [Binary(f"matched[{index}]") for index, _ in active_groups]
                indicators = range(len(x), len(variables))
                groups = [[*members, indicator] for (_, members), indicator in zip(active_groups, indicators)]
                coefficients = [[1.0] * (len(group) - 1) + [-1.0] for group in groups]
                energy += squared_penalty(variables, groups, coefficients, [0.0] * len(groups), penalty)
                energy += count_penalty(variables, [indicators], self.size, self.size, penalty)
        model = Model("linear_assignment")
        if self.maximize:
            model.maximize(-energy)
        else:
            model.minimize(energy)
        return model

    def _decode(self, values, result):
        assignment, violations = {}, []
        fractional = [pair for pair in self.pairs if 1e-6 < values[f"x[{pair[0]},{pair[1]}]"] < 1 - 1e-6]
        if fractional:
            violations.append(f"The solution is fractional at {len(fractional)} pairs")
        chosen = [pair for pair in self.pairs if values[f"x[{pair[0]},{pair[1]}]"] > 0.5]
        for i, j in chosen:
            assignment[int(i)] = int(j)
        rows = [i for i, _ in chosen]
        columns = [j for _, j in chosen]
        if len(set(rows)) < len(rows) or len(set(columns)) < len(columns):
            violations.append("A row or column is assigned more than once")
        if len(chosen) != self.size:
            violations.append(f"{len(chosen)} pairs are assigned instead of {self.size}")
        objective = math.fsum(self.costs[pair] for pair in chosen)
        return AssignmentSolution(objective, tuple(violations), result, assignment)


class GeneralizedAssignment(Template):
    """Minimum-cost assignment of every task to one agent within agent capacities.

    ``costs[a][t]`` is the cost of agent ``a`` doing task ``t`` (``inf`` forbids it),
    ``requirements[a][t]`` the capacity it consumes (or a vector of resource amounts), and
    ``capacities[a]`` the agent's capacity (or capacity vector).
    """

    formulations = ("MILP", "QUBO")

    def __init__(self, costs, requirements, capacities):
        self.costs, self.allowed = _cost_matrix(costs)
        agents, tasks = self.costs.shape
        requirements = real_array(requirements, "requirements", nonnegative=True)
        self.requirements = requirements[:, :, None] if requirements.ndim == 2 else requirements
        capacities = real_array(capacities, "capacities", nonnegative=True)
        self.capacities = capacities[:, None] if capacities.ndim == 1 else capacities
        if self.requirements.ndim != 3 or self.requirements.shape[:2] != (agents, tasks) or \
                self.capacities.shape != (agents, self.requirements.shape[2]):
            raise ValueError("requirements and capacities must match the agents and tasks of costs")
        missing = np.flatnonzero(~self.allowed.any(axis=0))
        if len(missing):
            raise ValueError(f"Task {missing[0]} has no allowed agent")
        self.pairs = list(zip(*np.nonzero(self.allowed)))

    def _build(self, formulation, penalty):
        agents, tasks = self.costs.shape
        slot = {pair: index for index, pair in enumerate(self.pairs)}
        x = [Binary(f"x[{a},{t}]") for a, t in self.pairs]
        by_task = [[slot[a, t] for a in range(agents) if (a, t) in slot] for t in range(tasks)]
        by_agent = [[slot[a, t] for t in range(tasks) if (a, t) in slot] for a in range(agents)]
        cost = np.array([self.costs[pair] for pair in self.pairs])
        model = Model("generalized_assignment")
        if formulation == "MILP":
            for t, members in enumerate(by_task):
                model.add_constraint(quicksum(x[i] for i in members) == 1, label=f"task[{t}]")
            for a, members in enumerate(by_agent):
                for i in members:
                    if np.any(self.requirements[a, self.pairs[i][1]] > self.capacities[a]):
                        model.add_constraint(x[i] == 0, label=f"capacity_excludes[{i}]")
                for r in range(self.capacities.shape[1]):
                    used = dot([float(self.requirements[a, self.pairs[i][1], r]) for i in members], [x[i] for i in members])
                    model.add_constraint(used <= float(self.capacities[a, r]), label=f"capacity[{a},{r}]")
            model.minimize(dot(cost.tolist(), x))
            return model

        requirements = integer_array(self.requirements, "requirements (integers for the QUBO formulation)")
        if penalty is None:
            # Any feasible assignment costs at most the sum of each task's largest cost, and
            # no selection costs less than the sum of the negative costs.
            upper = math.fsum(self.costs.max(axis=0, where=self.allowed, initial=-math.inf))
            penalty = dyadic_penalty(max(0, upper - math.fsum(np.minimum(cost, 0))))
        capacity_penalties = [binary_budget_penalty(
            [x[i] for i in members], [requirements[a, self.pairs[i][1], r] for i in members], capacity, penalty,
            name=f"capacity,{a},{r}",
        ) for a, members in enumerate(by_agent) for r, capacity in enumerate(self.capacities[a])]
        model.minimize(
            binary_energy(x, (np.arange(len(x)), cost))
            + squared_penalty(x, by_task, [np.ones(len(m)) for m in by_task], [1.0] * tasks, penalty)
            + quicksum(capacity_penalties)
        )
        return model

    def _decode(self, values, result):
        agents, tasks = self.costs.shape
        assignment, violations = {}, []
        assigned = [[] for _ in range(agents)]
        cost = []
        for t in range(tasks):
            chosen = [a for a in range(agents) if self.allowed[a, t] and values[f"x[{a},{t}]"] > 0.5]
            if len(chosen) != 1:
                violations.append(f"Task {t} is assigned to {len(chosen)} agents")
            for a in chosen:
                assigned[a].append(t)
                cost.append(self.costs[a, t])
            if chosen:
                assignment[t] = chosen[0]
        for a, members in enumerate(assigned):
            for r, capacity in enumerate(self.capacities[a]):
                requirements = self.requirements[a, members, r]
                load = math.fsum(requirements)
                if budget_exceeded(requirements, float(capacity), load):
                    violations.append(f"Agent {a} uses {load:.17g} of capacity {capacity:.17g}")
        return AssignmentSolution(math.fsum(cost), tuple(violations), result, assignment)


class QuadraticAssignment(Template):
    """Assign facilities to distinct locations minimizing flow-weighted distances.

    The cost of placing facility ``i`` at ``k`` and ``j`` at ``l`` is
    ``flows[i][j] * distances[k][l]``; ``costs[i][k]`` adds a placement cost, ``inf``
    forbidding the placement. There may be more locations than facilities. The MILP
    formulation (Kaufman-Broeckx) needs non-negative flows and distances.
    """

    formulations = ("MILP", "QUBO", "ISING")

    def __init__(self, flows, distances, *, costs=None):
        self.flows = real_array(flows, "flows", ndim=2)
        self.distances = real_array(distances, "distances", ndim=2)
        n, m = len(self.flows), len(self.distances)
        if self.flows.shape != (n, n) or self.distances.shape != (m, m):
            raise ValueError("flows and distances must be square matrices")
        if n > m:
            raise ValueError("There must be at least as many locations as facilities")
        if costs is None:
            self.costs, self.allowed = np.zeros((n, m)), np.ones((n, m), dtype=bool)
        else:
            self.costs, self.allowed = _cost_matrix(costs)
        if self.costs.shape != (n, m):
            raise ValueError("costs must be a facilities-by-locations matrix")
        missing = np.flatnonzero(~self.allowed.any(axis=1))
        if len(missing):
            raise ValueError(f"Facility {missing[0]} has no allowed location")
        self.pairs = np.argwhere(self.allowed)  # (facility, location) of each variable

    def _cost(self, location):
        location = np.asarray(location)
        return math.fsum(
            (self.flows * self.distances[np.ix_(location, location)]).ravel().tolist()
            + self.costs[np.arange(len(location)), location].tolist()
        )

    def _greedy(self):
        """Return a feasible placement, busiest facilities first at the most central free
        allowed location, or ``None`` if that gets stuck."""

        busy = np.argsort(-(np.abs(self.flows).sum(axis=0) + np.abs(self.flows).sum(axis=1)), kind="stable")
        central = np.argsort(np.abs(self.distances).sum(axis=1), kind="stable")
        location = np.empty(len(self.flows), dtype=np.int64)
        free = np.ones(len(self.distances), dtype=bool)
        for f in busy:
            options = [k for k in central if free[k] and self.allowed[f, k]]
            if not options:
                return None
            location[f] = options[0]
            free[options[0]] = False
        return location

    def _build(self, formulation, penalty):
        n, m = len(self.flows), len(self.distances)
        facility, place = self.pairs[:, 0], self.pairs[:, 1]
        x = [Binary(f"x[{i},{k}]") for i, k in self.pairs.tolist()]
        rows = [np.flatnonzero(facility == f) for f in range(n)]
        columns = [np.flatnonzero(place == k) for k in range(m)]
        slot = {tuple(pair): a for a, pair in enumerate(self.pairs.tolist())}
        targets = [np.flatnonzero(row).tolist() for row in self.flows]
        destinations = [np.flatnonzero(row).tolist() for row in self.distances]

        def interactions(i, k):
            for j in targets[i]:
                if i != j:
                    for loc in destinations[k]:
                        other = slot.get((j, loc))
                        if k != loc and other is not None:
                            yield other, float(self.flows[i, j]) * float(self.distances[k, loc])

        handling = np.diag(self.flows)[facility] * np.diag(self.distances)[place]
        fees = self.costs[facility, place]
        diagonal = handling + fees
        offset = 0.0
        if np.any((handling != 0) & (fees != 0) & (np.minimum(abs(handling), abs(fees)) <= np.spacing(abs(diagonal)))):
            exact = {(i, k): Fraction(float(self.flows[i, i])) * Fraction(float(self.distances[k, k]))
                     + Fraction(float(self.costs[i, k])) for i, k in self.pairs.tolist()}
            constant = Fraction()
            if n == m:
                for k, members in enumerate(columns):
                    keys = [tuple(self.pairs[a]) for a in members]
                    if keys:
                        base = exact[keys[0]]
                        constant += base
                        for key in keys:
                            exact[key] -= base
            for members in rows:
                keys = [tuple(self.pairs[a]) for a in members]
                base = exact[keys[0]]
                constant += base
                for key in keys:
                    exact[key] -= base
            diagonal = np.array([float(exact[tuple(pair)]) for pair in self.pairs])
            offset = float(constant)
        model = Model("quadratic_assignment")
        if formulation == "MILP":
            if (self.flows < 0).any() or (self.distances < 0).any():
                raise ValueError("The MILP formulation needs non-negative flows and distances")
            for f, members in enumerate(rows):
                model.add_constraint(quicksum(x[a] for a in members) == 1, label=f"facility[{f}]")
            for k, members in enumerate(columns):
                if len(members) > 1:
                    model.add_constraint(quicksum(x[a] for a in members) <= 1, label=f"location[{k}]")
            # w[i,k] equals x[i,k] times the interaction cost of i placed at k (Kaufman-Broeckx).
            linear = [offset, dot(diagonal.tolist(), x)]
            for a, (i, k) in enumerate(self.pairs.tolist()):
                terms = list(interactions(i, k))
                if not terms:
                    continue
                support, weights = zip(*terms)
                bound = math.fsum(weights)
                if not bound:
                    continue
                w = Continuous(f"w[{i},{k}]", 0.0)
                model.add_constraint(
                    w >= bound * x[a] + dot(weights, [x[b] for b in support]) - bound
                )
                linear.append(w)
            model.minimize(quicksum(linear))
            return model

        first, second, weights = [], [], []
        for a, (i, k) in enumerate(self.pairs.tolist()):
            for b, weight in interactions(i, k):
                first.append(a)
                second.append(b)
                weights.append(weight)
        first, second = np.asarray(first, dtype=np.intp), np.asarray(second, dtype=np.intp)
        weights = np.asarray(weights, dtype=np.float64)
        if penalty is None:
            # A feasible placement bounds the optimum (without one, every selected term at its
            # largest does); no selection is cheaper than its negative coefficients, and every
            # violated placement row or column costs the weight.
            lower = math.fsum(np.minimum(weights, 0)) + math.fsum(np.minimum(diagonal, 0))
            greedy = self._greedy()
            upper = math.fsum((self._cost(greedy), -offset)) if greedy is not None else (
                math.fsum(np.maximum(weights, 0)) + math.fsum(np.maximum(diagonal, 0))
            )
            penalty = strictly_above(upper, lower)
        energy = binary_energy(x, (np.arange(len(x)), diagonal), (first, second, weights), offset)
        energy = energy + squared_penalty(x, rows, [np.ones(len(r)) for r in rows], [1.0] * n, penalty)
        if m == n:
            energy = energy + squared_penalty(x, columns, [np.ones(len(c)) for c in columns], [1.0] * m, penalty)
        else:
            pairs = np.asarray([pair for column in columns for pair in itertools.combinations(column, 2)],
                               dtype=np.int64).reshape(-1, 2)
            a, b = pairs.T
            energy = energy + binary_energy(x, None, (a, b, np.full(len(a), penalty)))
        model.minimize(energy)
        return model

    def _decoded_placements(self, values):
        chosen = [(f, k) for f, k in self.pairs.tolist() if values[f"x[{f},{k}]"] > 0.5]
        facility, location = np.asarray(chosen, dtype=np.intp).reshape(-1, 2).T
        placed = np.bincount(facility, minlength=len(self.flows))
        used = np.bincount(location, minlength=len(self.distances))
        violations = [f"Facility {f} is placed at {placed[f]} locations" for f in np.flatnonzero(placed != 1)]
        violations += [f"Location {k} holds {used[k]} facilities" for k in np.flatnonzero(used > 1)]
        assignment = {}
        for f, k in chosen:
            assignment.setdefault(f, k)
        terms = self.flows[np.ix_(facility, facility)] * self.distances[np.ix_(location, location)]
        if violations:
            # The model has no interactions between mutually exclusive placements.
            terms = terms[(facility[:, None] == facility) == (location[:, None] == location)]
        return assignment, tuple(violations), terms.ravel(), self.costs[facility, location]

    def _decode(self, values, result):
        assignment, violations, handling, placement = self._decoded_placements(values)
        return AssignmentSolution(math.fsum(itertools.chain(handling, placement)), violations, result, assignment)
