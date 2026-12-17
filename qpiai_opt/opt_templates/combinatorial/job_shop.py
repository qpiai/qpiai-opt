"""Job-shop scheduling: classical, flexible, machine-dependent processing times and
sequence-dependent setups."""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from ...opt_modeller import Binary, Continuous, Model, quicksum
from .._base import (
    Solution,
    Template,
    _quadratized,
    binary_energy,
    finite_real,
    float_array,
    polynomial,
    squared_penalty,
    strictly_above,
)

_TOLERANCE = 1e-6


def _shortcut(local, shortest):
    """Return whether some direct changeover ``local[i, j]`` takes strictly longer than going
    through class ``k``, ``local[i, k] + shortest[k] + local[k, j]``. Near ties are decided
    exactly: the float sum can round either way, and the answer picks the exact formulation."""

    paths = local[:, :, None] + shortest[None, :, None] + local[None, :, :]  # [i, k, j]
    near = local[:, None, :] > paths * (1 - 2.0 ** -50)
    for i, k, j in zip(*np.nonzero(near)):
        if math.isinf(local[i, j]):
            return True  # a finite path beats a forbidden changeover
        if Fraction(local[i, j]) > Fraction(local[i, k]) + Fraction(shortest[k]) + Fraction(local[k, j]):
            return True
    return False
OBJECTIVES = ("makespan", "weighted_tardiness", "weighted_completion_time")


@dataclass(frozen=True)
class ScheduleSolution(Solution):
    """``schedule[j]`` lists job ``j``'s operations as ``(machine, start, end)``;
    ``objective`` is the makespan."""

    schedule: list


class _Scheduling(Template):
    """Disjunctive machine scheduling shared by the job-shop and operation-sequencing templates.

    A subclass sets ``machines`` (labels), ``times`` (per operation, ``{machine position:
    processing time}``), ``names`` (operation descriptions for messages), ``arcs``
    (``(before, after, minimum time lag)``), ``classes`` (setup class of each operation),
    ``setups`` (``[machine, class, class]`` changeover times), ``release``, ``due``,
    ``weights`` and ``objective``, then calls ``_prepare``.
    """

    formulations = ("MILP", "QUBO")

    def _prepare(self):
        count = len(self.times)
        self.successors = successors = [[] for _ in range(count)]
        indegree = np.zeros(count, dtype=np.int64)
        for a, b, lag in self.arcs:
            successors[a].append((b, lag))
            indegree[b] += 1
        order = [op for op in range(count) if indegree[op] == 0]
        for op in order:
            for b, _ in successors[op]:
                indegree[b] -= 1
                if indegree[b] == 0:
                    order.append(b)
        if len(order) != count:
            raise ValueError("The precedence relations contain a cycle")
        self.order = order
        # reach[a, b]: a precedes b through a chain of precedence relations.
        self.reach = np.zeros((count, count), dtype=bool)
        for op in reversed(order):
            for b, _ in successors[op]:
                self.reach[op] |= self.reach[b]
                self.reach[op, b] = True

        self.minimum = np.array([min(t.values()) for t in self.times])
        self.longest = np.array([max(t.values()) for t in self.times])
        self._duration = [{m: Fraction(float(t)) for m, t in choices.items()} for choices in self.times]
        self._release = [Fraction(float(t)) for t in self.release]
        self._minimum = [min(t.values()) for t in self._duration]
        shortest_duration = min((value for times in self._duration for value in times.values() if value), default=1)
        self._time_unit = (Fraction(math.ldexp(1.0, math.frexp(float(shortest_duration))[1] - 1))
                           if shortest_duration < 2**-16 else Fraction(1))
        self._head = self._release.copy()
        self._tail = [Fraction() for _ in range(count)]
        incoming = [[] for _ in range(count)]
        for a, b, lag in self.arcs:
            incoming[b].append((a, lag))
        for op in order:
            for a, lag in incoming[op]:
                self._head[op] = max(self._head[op], self._head[a] + self._minimum[a] + Fraction(float(lag)))
        for op in reversed(order):
            for b, lag in successors[op]:
                self._tail[op] = max(self._tail[op], Fraction(float(lag)) + self._minimum[b] + self._tail[b])
        self.head = np.asarray(self._head, dtype=float)
        self.tail = np.asarray(self._tail, dtype=float)
        self.sinks = [op for op in range(count) if not successors[op]]

        # Ordering every pair of operations on a machine (the disjunctive model) is exact when
        # going through an intermediate class is never faster than a direct changeover;
        # other machines are modelled by their sequence of immediate successors.
        self.sequenced = set()
        for m in range(len(self.machines)):
            shortest = np.full(len(self.setups[m]), math.inf)
            for op, t in enumerate(self.times):
                if m in t:
                    shortest[self.classes[op]] = min(shortest[self.classes[op]], t[m])
            used = np.flatnonzero(np.isfinite(shortest))
            if _shortcut(self.setups[m][np.ix_(used, used)], shortest[used]):
                self.sequenced.add(m)

        upper_value, self.greedy = self._list_schedule()
        greedy_makespan = max(start + self._duration[op][m] for op, (m, start) in self.greedy.items())
        if self.objective == "makespan":
            self._horizon = greedy_makespan  # an optimal schedule never ends later
        else:
            # A left-shifted schedule, among which some is optimal for these regular
            # objectives, chains each operation to a release date through operations,
            # lags and setups, so it ends by this time.
            step = [max([lag for _, lag in successors[op]] + [float(self.setups.max(initial=0.0))])
                    for op in range(count)]
            self._horizon = max(greedy_makespan, max(self._release) + sum(
                Fraction(float(duration)) + Fraction(float(gap)) for duration, gap in zip(self.longest, step)
            ))
        self.horizon = float(self._horizon)
        self.greedy_value = upper_value

    def _list_schedule(self):
        """Return the objective and plan of a greedy earliest-completion list schedule."""

        count = len(self.times)
        end = [Fraction() for _ in range(count)]
        free = [Fraction() for _ in self.machines]
        last = [None] * len(self.machines)
        waiting = np.zeros(count, dtype=np.int64)
        for _, b, _ in self.arcs:
            waiting[b] += 1
        ready = {op for op in range(count) if waiting[op] == 0}
        earliest = self._release.copy()
        plan = {}
        while ready:
            def start(op, m):
                setup = 0.0 if last[m] is None else self.setups[m, self.classes[last[m]], self.classes[op]]
                return max(earliest[op], free[m] + Fraction(float(setup)))

            op, m = min(((op, m) for op in ready for m in self.times[op]),
                        key=lambda pair: (start(*pair) + self._duration[pair[0]][pair[1]], pair))
            begin = start(op, m)
            plan[op] = (m, begin)
            end[op] = free[m] = begin + self._duration[op][m]
            last[m] = op
            ready.discard(op)
            for b, lag in self.successors[op]:
                earliest[b] = max(earliest[b], end[op] + Fraction(float(lag)))
                waiting[b] -= 1
                if waiting[b] == 0:
                    ready.add(b)
        return self._evaluate(plan)[0], plan

    def _objective_value(self, end):
        if self.objective == "makespan":
            return self._time_value(max(end.values(), default=Fraction()))
        if self.objective == "weighted_tardiness":
            return float(sum(Fraction(float(self.weights[op])) * max(0, end[op] - Fraction(float(self.due[op])))
                             for op in end if self.weights[op]))
        return float(sum(Fraction(float(self.weights[op])) * end[op] for op in end if self.weights[op]))

    @staticmethod
    def _time_value(value):
        rounded = float(value)
        if rounded == value:
            return rounded
        return int(value) if value.denominator == 1 else value

    def _evaluate(self, plan, sequences=None):
        """Return the objective and violations of ``{operation: (machine, start)}``.

        ``sequences`` optionally gives the processing order of each sequenced machine
        (operations starting together are otherwise ordered by end time).
        """

        violations = []
        end = {op: Fraction(start) + self._duration[op][m] for op, (m, start) in plan.items()}
        for op, (_, start) in plan.items():
            if start < self._release[op]:
                violations.append(f"{self.names[op]} starts before its release time")
        violations += [f"{self.names[op]} is not scheduled" for op in range(len(self.times)) if op not in plan]
        for a, b, lag in self.arcs:
            if a in plan and b in plan and plan[b][1] < end[a] + Fraction(float(lag)):
                violations.append(f"{self.names[b]} starts before {self.names[a]} ends" + (" and its time lag passes" if lag else ""))
        for m, machine in enumerate(self.machines):
            users = [op for op in plan if plan[op][0] == m]
            if m in self.sequenced:
                given = (sequences or {}).get(m)
                order = given if given is not None and sorted(given) == sorted(users) else \
                    sorted(users, key=lambda op: (plan[op][1], end[op], op))
                pairs = zip(order, order[1:])
            else:
                # Under the triangle inequality a valid sequence exists exactly when every
                # pair is apart by the processing and changeover time of one of its orders.
                pairs = [(a, b) if plan[a][1] <= plan[b][1] else (b, a)
                         for i, a in enumerate(users) for b in users[i + 1:]]
            for a, b in pairs:
                gap_ab = Fraction(float(self.setups[m, self.classes[a], self.classes[b]]))
                gap_ba = Fraction(float(self.setups[m, self.classes[b], self.classes[a]]))
                if plan[b][1] < end[a] + gap_ab and (m in self.sequenced or plan[a][1] < end[b] + gap_ba):
                    violations.append(f"Machine {machine!r} starts {self.names[b]} before finishing "
                                      f"{self.names[a]} and the changeover")
        return self._objective_value(end), violations

    def _build(self, formulation, penalty):
        return self._qubo(penalty) if formulation == "QUBO" else self._milp()

    def _milp(self):
        model = Model("scheduling")
        unit = self._time_unit

        def scaled(time):
            return float(time / unit)

        earliest = self._head
        latest = [self._horizon - tail - duration for tail, duration in zip(self._tail, self._minimum)]
        # Translate starts individually when absolute times would mask short time
        # differences. Form offsets before conversion to the solver's binary64 units.
        relative = math.ulp(self.horizon) >= _TOLERANCE or unit != 1
        origin = earliest if relative else [Fraction() for _ in earliest]
        # Registered even when no term uses them, so that the solver keeps them within bounds.
        label = "delay" if relative else "s"
        start = model.add_variables(Continuous(f"{label}[{op}]", scaled(earliest[op] - origin[op]),
                                               scaled(latest[op] - origin[op]))
                                    for op in range(len(self.times)))
        assigned = []
        for op, times in enumerate(self.times):
            if len(times) == 1:
                assigned.append({m: 1 for m in times})
            else:
                assigned.append({m: Binary(f"a[{op},{m}]") for m in times})
                model.add_constraint(quicksum(assigned[op].values()) == 1, label=f"assign[{op}]")
        duration = [quicksum(scaled(t - self._minimum[op]) * assigned[op][m] for m, t in times.items())
                    for op, times in enumerate(self._duration)]
        for a, b, lag in self.arcs:
            offset = self._minimum[a] + Fraction(float(lag)) + origin[a] - origin[b]
            model.add_constraint(start[b] >= start[a] + duration[a] + scaled(offset), label=f"precedence[{a},{b}]")
        for m in range(len(self.machines)):
            users = [op for op, times in enumerate(self.times) if m in times]
            if m in self.sequenced:
                self._successor_constraints(model, m, users, start, assigned, earliest, latest, origin)
                continue
            for i, p in enumerate(users):
                for q in users[i + 1:]:
                    exact_pq = self._exact_gap(m, p, q)
                    exact_qp = self._exact_gap(m, q, p)
                    gap_pq = scaled(exact_pq + origin[p] - origin[q])
                    gap_qp = scaled(exact_qp + origin[q] - origin[p])
                    # Each big-M is the most the relaxed constraint can be violated within bounds.
                    big_pq = scaled(max(latest[p] + exact_pq - earliest[q], 0))
                    big_qp = scaled(max(latest[q] + exact_qp - earliest[p], 0))
                    both = 2 - assigned[p][m] - assigned[q][m]
                    if self.reach[p, q] or self.reach[q, p]:
                        # Precedence fixes the order; only a changeover can add to it.
                        first, second, gap, big = (p, q, gap_pq, big_pq) if self.reach[p, q] else (q, p, gap_qp, big_qp)
                        if self.setups[m, self.classes[first], self.classes[second]] > 0:
                            model.add_constraint(start[second] >= start[first] + gap - big * both)
                        continue
                    # Both on machine m: z = 1 orders p first, z = 0 orders q first.
                    z = Binary(f"z[{p},{q},{m}]")
                    model.add_constraint(start[q] >= start[p] + gap_pq - big_pq * (1 - z) - big_pq * both)
                    model.add_constraint(start[p] >= start[q] + gap_qp - big_qp * z - big_qp * both)
        if self.objective == "makespan":
            # Start bounds already cap the makespan; an upper bound on C would be redundant
            # (and trips a presolve failure in SciPy's bundled HiGHS).
            lower = max(a + b for a, b in zip(earliest, self._minimum))
            shift = float(lower) if relative else 0.0
            makespan = Continuous("C", scaled(lower - Fraction(shift)))
            for op in self.sinks:
                constant = origin[op] + self._minimum[op] - Fraction(shift)
                model.add_constraint(makespan >= start[op] + duration[op] + scaled(constant), label=f"makespan[{op}]")
            model.minimize(float(unit) * makespan + shift)
        elif self.objective == "weighted_tardiness":
            tardiness = []
            for op in np.flatnonzero(self.weights):
                late = Continuous(f"T[{op}]", 0.0)
                constant = origin[op] + self._minimum[op] - Fraction(float(self.due[op]))
                model.add_constraint(late >= start[op] + duration[op] + scaled(constant), label=f"tardiness[{op}]")
                tardiness.append(float(self.weights[op]) * float(unit) * late)
            model.minimize(quicksum(tardiness))
        else:
            model.minimize(quicksum(float(self.weights[op]) * (float(unit) * (start[op] + duration[op])
                                                              + float(origin[op] + self._minimum[op]))
                                    for op in np.flatnonzero(self.weights)))
        return model

    def _successors(self, m, users):
        """Return the possible immediate-successor arcs ``(p, q)`` on machine ``m``; ``-1``
        is the machine's idle state before its first and after its last operation."""

        arcs = [(-1, q) for q in users] + [(p, -1) for p in users]
        return arcs + [(p, q) for p in users for q in users if p != q and not self.reach[q, p]]

    def _gap(self, m, p, q):
        return self.times[p][m] + float(self.setups[m, self.classes[p], self.classes[q]])

    def _exact_gap(self, m, p, q):
        return self._duration[p][m] + Fraction(float(self.setups[m, self.classes[p], self.classes[q]]))

    def _successor_constraints(self, model, m, users, start, assigned, earliest, latest, origin):
        """Sequence machine ``m`` as one chain of immediate successors."""

        y = {(p, q): Binary(f"y[{p},{q},{m}]") for p, q in self._successors(m, users)}
        for op in users:
            model.add_constraint(quicksum(v for (p, q), v in y.items() if q == op) == assigned[op][m])
            model.add_constraint(quicksum(v for (p, q), v in y.items() if p == op) == assigned[op][m])
        model.add_constraint(quicksum(v for (p, _), v in y.items() if p == -1) <= 1, label=f"chain[{m}]")
        cyclic = False
        for (p, q), v in y.items():
            if p >= 0 and q >= 0:
                exact_gap = self._exact_gap(m, p, q)
                cyclic |= exact_gap <= 0
                gap = float((exact_gap + origin[p] - origin[q]) / self._time_unit)
                big = float(max(latest[p] + exact_gap - earliest[q], 0) / self._time_unit)
                model.add_constraint(start[q] >= start[p] + gap - big * (1 - v))
        if cyclic:
            # Changeovers of zero length cannot break cycles through time; positions do.
            k = len(users)
            rank = {op: Continuous(f"r[{op},{m}]", 0.0, float(k)) for op in users}
            for (p, q), v in y.items():
                if p >= 0 and q >= 0:
                    model.add_constraint(rank[q] >= rank[p] + 1 - k * (1 - v))

    def _qubo(self, penalty):
        integral = [t for times in self.times for t in times.values()] + self.setups.ravel().tolist()
        integral += self.release.tolist() + [lag for *_, lag in self.arcs]
        if any(t != round(t) for t in integral):
            raise ValueError(
                "The QUBO formulation is time-indexed and needs integer processing, setup, "
                "release and lag times; use formulation='MILP'"
            )
        # Some optimal left-shifted schedule then has integer start times.
        horizon = math.floor(self._horizon)
        grid_dtype = object if horizon >= 2**52 else np.int64
        # x[op, m, t]: operation op starts on machine m at time t, within the window that
        # its predecessors and successors leave before the horizon.
        keys, blocks = [], {}
        for op, times in enumerate(self.times):
            for m, t in times.items():
                t = int(t)
                starts = np.arange(math.ceil(self._head[op]), math.floor(horizon - self._tail[op] - t) + 1,
                                   dtype=grid_dtype)
                blocks[op, m] = (len(keys), starts, t)
                keys += [(op, m, s) for s in starts]
        variables = [Binary(f"x[{op},{m},{s}]") for op, m, s in keys]
        linear_index, linear_value = [np.empty(0, np.int64)], [np.empty(0)]
        groups = [np.concatenate([blocks[op, m][0] + np.arange(len(blocks[op, m][1])) for m in times])
                  for op, times in enumerate(self.times)]
        first, second = [], []
        if self.objective == "makespan":
            lower = math.ceil(max(a + b for a, b in zip(self._head, self._minimum)))
            values = np.arange(lower, horizon + 1, dtype=grid_dtype)
            h_base = len(variables)
            variables += [Binary(f"h[{c}]") for c in values]
            linear_index.append(h_base + np.arange(len(values)))
            linear_value.append((values - lower).astype(float))
            groups.append(h_base + np.arange(len(values)))
            for op in self.sinks:
                # The chosen makespan h must be at least every completion time.
                for m, t in self.times[op].items():
                    base, starts, _ = blocks[op, m]
                    rows, cols = np.nonzero(starts[:, None] + int(t) > values[None, :])
                    first.append(base + rows)
                    second.append(h_base + cols)
        else:
            for op in np.flatnonzero(self.weights):
                for m, t in self.times[op].items():
                    base, starts, _ = blocks[op, m]
                    end = (starts + t).astype(float)
                    if self.objective == "weighted_tardiness":
                        end = np.maximum(end - self.due[op], 0.0)
                    linear_index.append(base + np.arange(len(starts)))
                    linear_value.append(self.weights[op] * end)
        if penalty is None:
            # The objective is non-negative and the greedy schedule bounds the optimum, so
            # any violation, costing at least the weight, is worse than the optimum.
            upper = horizon - lower if self.objective == "makespan" else self.greedy_value
            penalty = strictly_above(upper)

        for a, b, lag in self.arcs:
            # b may not start before a has finished and the lag has passed.
            for m, t in self.times[a].items():
                base_a, starts_a, _ = blocks[a, m]
                for mb in self.times[b]:
                    base_b, starts_b, _ = blocks[b, mb]
                    rows, cols = np.nonzero(starts_b[None, :] < starts_a[:, None] + int(t) + int(lag))
                    first.append(base_a + rows)
                    second.append(base_b + cols)
        cubic, degree_groups, degree_coefficients = [], [], []
        for m in range(len(self.machines)):
            users = [op for op in range(len(self.times)) if (op, m) in blocks]
            if m in self.sequenced:
                cubic += self._successor_terms(m, users, blocks, variables, degree_groups, degree_coefficients, penalty)
                continue
            for i, p in enumerate(users):
                for q in users[i + 1:]:
                    (base_p, starts_p, tp), (base_q, starts_q, tq) = blocks[p, m], blocks[q, m]
                    gap_pq = tp + int(self.setups[m, self.classes[p], self.classes[q]])
                    gap_qp = tq + int(self.setups[m, self.classes[q], self.classes[p]])
                    q_too_early = starts_q[None, :] < starts_p[:, None] + gap_pq
                    p_too_early = starts_p[:, None] < starts_q[None, :] + gap_qp
                    if self.reach[p, q]:
                        clash = q_too_early
                    elif self.reach[q, p]:
                        clash = p_too_early
                    else:
                        # A pair of starts clashes when neither order leaves time to finish the
                        # first operation and change over.
                        clash = q_too_early & p_too_early
                    rows, cols = np.nonzero(clash)
                    first.append(base_p + rows)
                    second.append(base_q + cols)
        first = np.concatenate(first or [np.empty(0, np.int64)])
        second = np.concatenate(second or [np.empty(0, np.int64)])
        energy = binary_energy(variables, (np.concatenate(linear_index), np.concatenate(linear_value)),
                               (first, second, np.full(len(first), penalty)),
                               float(lower) if self.objective == "makespan" else 0.0)
        energy = energy + squared_penalty(variables, groups, [np.ones(len(g)) for g in groups], [1.0] * len(groups), penalty)
        if cubic:
            energy = energy + polynomial(cubic) + squared_penalty(
                variables, degree_groups, degree_coefficients, [0.0] * len(degree_groups), penalty)
        model = Model("scheduling")
        model.minimize(energy)
        return _quadratized(model) if cubic else model

    def _successor_terms(self, m, users, blocks, variables, groups, coefficients, penalty):
        """Add the immediate-successor chain of machine ``m`` to a time-indexed model.

        Every operation on ``m`` has one predecessor and one successor arc (possibly the
        idle state) and at most one arc leaves the idle state; an arc ``p -> q`` with ``q``
        starting before ``p``'s processing and changeover end costs the penalty (a cubic
        term). Positive processing times rule out cycles. Appends the arc variables to
        ``variables`` and the degree equations to ``groups`` and ``coefficients``; returns the
        other penalty terms.
        """

        zero = [op for op in users if self.times[op][m] <= 0]
        if zero:
            raise ValueError(
                f"The QUBO formulation of machine {self.machines[m]!r}, whose setup times break the "
                f"triangle inequality, needs positive processing times ({self.names[zero[0]]} takes 0); "
                "use formulation='MILP'"
            )
        arcs = self._successors(m, users)
        base = len(variables)
        variables += [Binary(f"y[{p},{q},{m}]") for p, q in arcs]
        y = {arc: variables[base + k] for k, arc in enumerate(arcs)}
        x = lambda op, s: variables[blocks[op, m][0] + s]  # noqa: E731
        terms = []
        for op in users:
            on_machine = blocks[op, m][0] + np.arange(len(blocks[op, m][1]))
            for side in (1, 0):
                # Arcs into (out of) op equal the number of its starts on m.
                incident = [base + k for k, arc in enumerate(arcs) if arc[side] == op]
                groups.append(np.concatenate((incident, on_machine)).astype(np.int64))
                coefficients.append(np.concatenate((np.ones(len(incident)), -np.ones(len(on_machine)))))
        leaving = [v for (p, _), v in y.items() if p == -1]
        terms += [(penalty, (a, b)) for i, a in enumerate(leaving) for b in leaving[i + 1:]]
        for (p, q), v in y.items():
            if p < 0 or q < 0:
                continue
            gap = self._gap(m, p, q)
            starts_p, starts_q = blocks[p, m][1], blocks[q, m][1]
            rows, cols = np.nonzero(starts_q[None, :] < starts_p[:, None] + gap)
            terms += [(penalty, (v, x(p, i), x(q, j))) for i, j in zip(rows.tolist(), cols.tolist())]
        return terms

    def _plan(self, values):
        """Return ``{operation: (machine, start)}`` and the operations not on one machine."""

        plan, repeated = {}, []
        following = {}
        for name, value in values.items():
            if name.startswith("y[") and value > 0.5:
                p, q, m = (int(part) for part in name[2:-1].split(","))
                following.setdefault(m, {}).setdefault(p, q)
        sequences = {}
        for m, step in following.items():
            order, op = [], step.get(-1)
            while op is not None and op >= 0 and op not in order:
                order.append(op)
                op = step.get(op)
            sequences[m] = order
        if any(name.startswith("x[") for name in values):
            for name, value in values.items():
                if name.startswith("x[") and value > 0.5:
                    op, m, start = (int(part) for part in name[2:-1].split(","))
                    if op in plan:
                        repeated.append(op)
                    plan[op] = (m, Fraction(start))
        else:
            for op, times in enumerate(self.times):
                chosen = list(times) if len(times) == 1 else [m for m in times if values.get(f"a[{op},{m}]", 0) > 0.5]
                if len(chosen) != 1:
                    repeated.append(op)
                if chosen:
                    delay = f"delay[{op}]"
                    start = (self._head[op] + self._time_unit * Fraction(float(values[delay])) if delay in values
                             else Fraction(float(values[f"s[{op}]"])))
                    plan[op] = (chosen[0], start)
        value, violations = self._evaluate(plan, sequences)
        if not repeated and len(plan) == len(self.times) and not any(name.startswith("x[") for name in values):
            # Solver start times carry feasibility tolerances; recompute them exactly as the
            # earliest starts of the same machine assignment and order (never later, so
            # never worse for these regular objectives).
            shifted = self._left_shift(plan, sequences)
            if shifted is not None:
                exact, problems = self._evaluate(shifted, sequences)
                if not problems and (not violations or exact <= value + _TOLERANCE * abs(exact)):
                    plan, value, violations = shifted, exact, []
        violations = [f"{self.names[op]} is not on exactly one machine" for op in sorted(set(repeated))] + violations
        return plan, value, tuple(violations)

    def _left_shift(self, plan, sequences):
        """Return the earliest-start plan keeping each operation's machine and every
        machine's order, or ``None`` if those orders conflict with the precedences."""

        before = [[(a, lag) for a, b, lag in self.arcs if b == op] for op in range(len(self.times))]
        end = {op: Fraction(start) + self._duration[op][m] for op, (m, start) in plan.items()}
        for m in range(len(self.machines)):
            users = [op for op in plan if plan[op][0] == m]
            given = (sequences or {}).get(m)
            order = given if given is not None and sorted(given) == sorted(users) else                 sorted(users, key=lambda op: (plan[op][1], end[op], op))
            for a, b in zip(order, order[1:]):
                before[b].append((a, float(self.setups[m, self.classes[a], self.classes[b]])))
        waiting = [len(entries) for entries in before]
        after = [[] for _ in self.times]
        for b, entries in enumerate(before):
            for a, _ in entries:
                after[a].append(b)
        ready = [op for op in range(len(self.times)) if not waiting[op]]
        start = {}
        while ready:
            op = ready.pop()
            start[op] = max([self._release[op], *(start[a] + self._duration[a][plan[a][0]] + Fraction(float(lag))
                                                for a, lag in before[op])])
            for b in after[op]:
                waiting[b] -= 1
                if not waiting[b]:
                    ready.append(b)
        if len(start) != len(self.times):
            return None
        return {op: (plan[op][0], start[op]) for op in plan}

    def _entry(self, plan, op):
        if op not in plan:
            return None
        m, start = plan[op]
        return (self.machines[m], self._time_value(Fraction(start)),
                self._time_value(Fraction(start) + self._duration[op][m]))


def _machine_times(operation, machines, position, name):
    """Return ``{machine position: time}`` for ``(machine, time)`` or ``{machine: time}``."""

    choices = dict(operation) if hasattr(operation, "items") else dict([tuple(operation)])
    if not choices:
        raise ValueError(f"{name} has no machine")
    times = {}
    for machine, time in choices.items():
        if machine not in position:
            position[machine] = len(machines)
            machines.append(machine)
        times[position[machine]] = finite_real(time, f"processing time of {name.lower()}", nonnegative=True)
    return times


class JobShop(_Scheduling):
    """Schedule jobs, each a sequence of operations, on machines to minimize the makespan.

    ``jobs[j]`` lists job ``j``'s operations in processing order. An operation is
    ``(machine, time)`` (classical job shop) or a mapping ``{machine: time}`` of the machines
    able to process it (flexible job shop, with machine-dependent times). Machines are any
    hashable labels. A machine processes one operation at a time, without preemption.

    ``setup_times[machine][a][b]`` is the changeover a machine needs between an operation
    of job ``a`` and the operation of job ``b`` that immediately follows it (sequence-dependent
    setups). Setups satisfying the triangle inequality ``s[a][c] <= s[a][b] + p_b + s[b][c]``
    (``p_b`` being job ``b``'s shortest time on the machine) give the smaller model;
    other machines are modelled by their sequence of immediate successors.
    """

    def __init__(self, jobs, *, setup_times=None):
        self.machines, position = [], {}
        self.times, self.names, self.jobs, self.arcs, self.classes = [], [], [], [], []
        for j, job in enumerate(jobs):
            ops = []
            for o, operation in enumerate(job):
                name = f"Operation {o} of job {j}"
                self.times.append(_machine_times(operation, self.machines, position, name))
                self.names.append(name)
                self.classes.append(j)
                ops.append(len(self.times) - 1)
            if not ops:
                raise ValueError(f"Job {j} has no operations")
            self.arcs += [(a, b, 0.0) for a, b in zip(ops, ops[1:])]
            self.jobs.append(ops)
        count = len(self.jobs)
        if not count:
            raise ValueError("jobs must contain at least one job")
        self.setups = np.zeros((len(self.machines), count, count))
        for machine, matrix in (setup_times or {}).items():
            if machine not in position:
                continue  # a machine no operation uses needs no changeovers
            matrix = float_array(matrix, f"setup_times[{machine!r}]")
            if matrix.shape != (count, count) or not np.isfinite(matrix).all() or (matrix < 0).any():
                raise ValueError(f"setup_times[{machine!r}] must be a non-negative {count}x{count} matrix")
            self.setups[position[machine]] = matrix
        self.classes = np.array(self.classes, dtype=np.int64)
        self.release = np.zeros(len(self.times))
        self.due = np.zeros(len(self.times))
        self.weights = np.zeros(len(self.times))
        self.objective = "makespan"
        self._prepare()

    def _decode(self, values, result):
        plan, makespan, violations = self._plan(values)
        schedule = [[self._entry(plan, op) for op in ops] for ops in self.jobs]
        return ScheduleSolution(makespan, violations, result, schedule)
