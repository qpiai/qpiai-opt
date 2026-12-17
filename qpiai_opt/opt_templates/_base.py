"""Shared workflow of the problem templates: build a model, solve it, read the domain answer."""

from __future__ import annotations

import math
import numbers
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from heapq import nsmallest
from typing import Any

import numpy as np

from .._numeric import finite_fsum, is_finite_real
from ..opt_modeller import Binary, Model, Spin, quicksum
from ..opt_modeller.expressions import Expression, Term

FORMULATIONS = ("QUBO", "ISING", "HUBO", "LP", "MILP")
_PENALIZED = {"QUBO", "ISING", "HUBO"}


@dataclass(frozen=True)
class Solution:
    """A decoded template solution.

    ``objective`` is the domain objective of the decoded answer, not a penalized energy.
    ``violations`` lists every domain requirement the answer breaks; ``result`` is the raw
    solver result.
    """

    objective: float
    violations: tuple[str, ...]
    result: Any = field(repr=False)

    @property
    def feasible(self) -> bool:
        return not self.violations


class Template:
    """Base class of the problem templates.

    A subclass lists the ``formulations`` it builds itself (the first is the default) and
    implements ``_build(formulation, penalty)`` and ``_decode(values, result)``. Every exact
    encoding of those is offered as well: ISING from the QUBO or HUBO model, QUBO from a
    HUBO model (Rosenberg quadratization), HUBO from a QUBO model (a degree-two
    polynomial) and MILP from either (exact product linearization). ``_default`` names a
    derived encoding to use as the default instead.
    """

    formulations: tuple[str, ...] = ()
    _native: tuple[str, ...] = ()
    _default: str | None = None

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if "formulations" not in cls.__dict__:
            return
        declared = tuple(cls.formulations)
        native = tuple(name for name in declared if name != "ISING")
        derived = []
        if {"QUBO", "HUBO"} & set(native):
            derived += [name for name in ("QUBO", "ISING", "HUBO") if name not in declared]
            if not {"LP", "MILP"} & set(native):
                derived.append("MILP")
        cls._native = native
        cls.formulations = declared + tuple(derived)
        if cls._default is not None:
            cls.formulations = (cls._default, *(name for name in cls.formulations if name != cls._default))

    def to_model(self, formulation: str | None = None, *, penalty: float | None = None) -> Model:
        """Return the optimization model of this instance in the chosen representation.

        ``penalty`` overrides the constraint penalty weight of penalized (QUBO, ISING,
        HUBO, or linearized) models; by default a weight that provably keeps every optimum
        feasible is used.
        """

        formulation = self._formulation(formulation)
        source = self._source(formulation)
        if penalty is not None:
            if source not in _PENALIZED:
                raise ValueError("penalty applies only to the QUBO, ISING and HUBO formulations")
            if not is_finite_real(penalty) or penalty <= 0:
                raise ValueError("penalty must be a finite positive number")
            penalty = float(penalty)
        model = self._build(source, penalty)
        if formulation == "QUBO" and source == "HUBO":
            model = _quadratized(model)
        elif formulation == "ISING":
            model = _spin_model(_quadratized(model) if source == "HUBO" else model)
        elif formulation == "MILP" and source != "MILP":
            model = _linearized(model)
        return model

    def solve(
        self,
        *,
        formulation: str | None = None,
        mode: str = "local",
        client=None,
        allow_platform: bool = False,
        penalty: float | None = None,
        **options,
    ) -> Solution:
        """Build, solve and decode this instance.

        ``mode``, ``client``, ``allow_platform`` and ``algorithm`` behave as in
        ``qpiai_opt.opt_solvers.solve``: ``"local"`` (default), ``"platform"``, or
        ``"auto"``, which falls back to the platform on a local limit only when
        ``allow_platform=True``. Platform solves use the template's tuned solver settings
        unless ``options`` override them; other options are passed to the solver.
        """

        from ..opt_solvers import solve
        from ..opt_solvers.exceptions import LocalLimitExceeded

        if not isinstance(mode, str) or mode.lower() not in {"local", "platform", "auto"}:
            raise ValueError("mode must be 'local', 'platform', or 'auto'")
        mode = mode.lower()
        allow_platform = flag(allow_platform, "allow_platform")
        if mode != "platform" and (options.get("hardware") is not None or options.get("tier") is not None):
            raise ValueError("hardware= and tier= require mode='platform'")
        if options.get("algorithm") is None:
            options.pop("algorithm", None)
        if options.get("algorithm") is not None:
            # Gate-based algorithms run on the QUBO or Ising problem of this instance.
            if formulation is None:
                formulation = next((name for name in self.formulations if name in {"QUBO", "ISING"}), None)
                if formulation is None:
                    raise ValueError(f"{type(self).__name__} has no QUBO or ISING formulation, which "
                                     "gate-based algorithms need")
            formulation = self._formulation(formulation)
            if formulation not in {"QUBO", "ISING"}:
                raise ValueError("Gate-based algorithms solve the QUBO or ISING formulation; "
                                 f"got formulation={formulation!r}")
            from ..opt_solvers.ising import IsingProblem
            from ..opt_solvers.qubo import QUBOProblem

            model = self.to_model(formulation, penalty=penalty)

            source_objective = getattr(self, "_source_objective", None)

            def evaluate_source(values):
                if formulation == "ISING":
                    values = {name: (value + 1) // 2 for name, value in values.items()}
                values = defaultdict(int, values)
                decoded = self._decode(values, None)
                if source_objective is not None:
                    objective = source_objective(values)
                elif not decoded.feasible and not is_finite_real(decoded.objective):
                    objective = None
                else:
                    objective = Fraction(decoded.objective)
                return objective, decoded.feasible

            model._evaluate_quantum_source = evaluate_source
            problem = (QUBOProblem if formulation == "QUBO" else IsingProblem).from_model(model)
            if allow_platform:
                options["allow_platform"] = True
            return self.interpret(solve(problem, mode=mode, client=client, **options))
        formulation = self._formulation(formulation)
        model = self.to_model(formulation, penalty=penalty)

        def run(target):
            problem, settings = self._problem(formulation, model, target, dict(options), penalty)
            return solve(problem, mode=target, client=client, **settings)

        if mode != "auto":
            return self.interpret(run(mode))
        try:
            return self.interpret(run("local"))
        except LocalLimitExceeded:
            if not allow_platform:
                raise
            if client is None:
                raise ValueError("auto platform fallback requires client=Client(...)") from None
            return self.interpret(run("platform"))

    def interpret(self, result) -> Solution:
        """Decode a solver result of one of this template's models."""

        if result.problem_class in {"LP", "MILP"}:
            values = result.solution
            if values is None:
                from ..opt_solvers.result_base import _common_linear_outcome

                outcome = _common_linear_outcome(result.status, result.model_status, has_solution=False)
                reason = {
                    "infeasible": "the instance is infeasible: no solution meets all of its requirements",
                    "unbounded": "the objective is unbounded",
                    "limit_reached": "the solver stopped at a limit before finding a feasible solution; "
                    "allow more time with time_limit",
                }.get(outcome, "the instance may be infeasible or the time limit too short")
                raise RuntimeError(f"The solver returned no solution (status: {result.model_status}); {reason}")
        else:
            values = result.variable_assignment
            if values is None:
                # A gate-based run that selected no usable sample. The most likely sample it
                # was asked for is decoded to report the requirements it violates.
                quantum = getattr(result, "quantum", None)
                modal = quantum.most_likely_sample if quantum is not None and quantum.sample_selection == "most_likely" else None
                if modal is None or modal.variable_assignment is None:
                    raise RuntimeError("The quantum run observed no sample that meets the instance's requirements; "
                                       "run more shots or optimizer iterations, or solve another formulation")
                values = modal.variable_assignment
            if result.problem_class == "ISING":
                values = {name: (value + 1) // 2 for name, value in values.items()}
        # A variable no term involves may be absent from the result; any value within its
        # bounds is optimal. Decoders read 0 for it, so the models register each variable
        # they decode whose bounds exclude 0.
        decoded = self._decode(defaultdict(int, values), result)
        if (not decoded.feasible and result.problem_class in {"LP", "MILP"}
                and result.problem_class in self._native and result.info().optimality_proven):
            from ..opt_modeller.utils.exceptions import NumericalStabilityError

            raise NumericalStabilityError("The solver's optimal solution violates the source problem: "
                                          + "; ".join(decoded.violations))
        return decoded

    # Solver problems and platform settings ------------------------------------------------

    def _problem(self, formulation, model, mode, options, penalty):
        """Return the solver problem for ``model`` and the options to pass with it."""

        platform = mode == "platform"
        if formulation in {"QUBO", "ISING"}:
            from ..opt_solvers.ising import IsingProblem
            from ..opt_solvers.qubo import QUBOProblem

            if not platform:
                # A bare model is classified by its terms, so one left linear or empty by the
                # data would be solved as a MILP or LP.
                return (QUBOProblem if formulation == "QUBO" else IsingProblem).from_model(model), options
            # The platform solves Ising models as their exact QUBO equivalent.
            qubo = self.to_model("QUBO", penalty=penalty) if formulation == "ISING" else model
            settings = self._settings("QUBO", qubo)
            solver_config = options.pop("solver_config", settings["solver_config"])
            explicit_budget = "max_evaluations" in options
            budget = positive_integer(options.pop("max_evaluations", settings["max_evaluations"]), "max_evaluations")
            if isinstance(solver_config, Mapping):
                if "max_evaluations" in solver_config:
                    configured = positive_integer(solver_config["max_evaluations"], "solver_config max_evaluations")
                    if explicit_budget and budget != configured:
                        raise ValueError("max_evaluations must match solver_config['max_evaluations']")
                    budget = configured
                solver_config = {**solver_config, "max_evaluations": budget}
            problem = QUBOProblem.from_model(
                qubo,
                max_evaluations=budget,
                solver_config=solver_config,
            )
            return problem, options
        if formulation == "HUBO":
            from ..opt_solvers.hubo import HUBOProblem

            config = options.pop("solver_config", self._settings("HUBO", model)["solver_config"] if platform else None)
            return HUBOProblem.from_model(model, solver_config=config), options
        if platform and formulation in {"LP", "MILP"} and not \
                {"config", "time_limit", "mip_rel_gap", "node_limit"} & options.keys():
            options = {"config": self._settings(formulation, model)["config"], **options}
        return model, options

    def _settings(self, formulation, model):
        """Return the default platform settings for one model of this template."""

        from ._settings import platform_settings

        return platform_settings(type(self).__name__, formulation, model)

    # Subclass interface -------------------------------------------------------------------

    def _formulation(self, formulation):
        if formulation is None:
            return self.formulations[0]
        normalized = formulation.upper() if isinstance(formulation, str) else formulation
        if normalized not in self.formulations:
            supported = ", ".join(repr(name) for name in self.formulations)
            reason = "" if {"QUBO", "HUBO"} & set(self._native) else \
                " (its continuous or general-integer quantities have no exact binary encoding)"
            raise ValueError(
                f"{type(self).__name__} supports the formulations {supported}{reason}; got {formulation!r}"
            )
        return normalized

    def _source(self, formulation):
        """Return the formulation this template builds to produce ``formulation``."""

        if formulation in self._native:
            return formulation
        if formulation in {"QUBO", "ISING", "MILP"} and "QUBO" in self._native:
            return "QUBO"
        return "HUBO" if "HUBO" in self._native else "QUBO"

    def _build(self, formulation, penalty):
        raise NotImplementedError

    def _decode(self, values, result):
        raise NotImplementedError


# Model construction helpers -----------------------------------------------------------------


def binary_energy(variables, linear=None, quadratic=None, constant=0.0):
    """Return a binary quadratic expression from coefficient arrays.

    ``linear`` is ``(positions, coefficients)`` and ``quadratic`` is
    ``(first_positions, second_positions, coefficients)``, positions indexing ``variables``.
    Repeated entries add up.
    """

    identities = np.fromiter((variable.index for variable in variables), np.int64, len(variables))
    coefficients = [np.empty(0)]
    rows = [np.empty((0, 2), dtype=np.int64)]
    if linear is not None:
        positions, values = (np.asarray(part) for part in linear)
        coefficients.append(np.asarray(values, dtype=np.float64))
        rows.append(np.column_stack((identities[positions], np.full(len(positions), -1))))
    if quadratic is not None:
        first, second, values = (np.asarray(part) for part in quadratic)
        coefficients.append(np.asarray(values, dtype=np.float64))
        rows.append(np.column_stack((identities[first], identities[second])))
    return Expression._from_vectorized(
        np.concatenate(coefficients),
        np.concatenate(rows).astype(np.int64),
        constant=float(constant),
        variables={variable.index: variable for variable in variables},
    )


def polynomial(terms, constant=0.0):
    """Return an expression from ``(coefficient, factors)`` pairs of any degree."""

    return Expression(terms=[Term(coefficient, factors) for coefficient, factors in terms], constant=constant)


def squared_penalty(variables, groups, coefficients, targets, weight=1.0):
    """Return ``weight * sum_g (sum_i a_gi x_gi - b_g)**2`` for binary ``x`` as an energy.

    ``groups`` lists position arrays, ``coefficients`` matching coefficient arrays and
    ``targets`` the right-hand sides; positions inside one group must be distinct.
    """

    linear_positions, linear_values = [], []
    first, second, pair_values = [], [], []
    constant = 0.0
    for positions, values, target in zip(groups, coefficients, targets):
        positions = np.asarray(positions, dtype=np.int64)
        values = np.asarray(values, dtype=np.float64)
        linear_positions.append(positions)
        linear_values.append(weight * values * (values - 2.0 * target))
        upper_i, upper_j = np.triu_indices(len(positions), k=1)
        first.append(positions[upper_i])
        second.append(positions[upper_j])
        pair_values.append(2.0 * weight * values[upper_i] * values[upper_j])
        constant += weight * target * target
    if not linear_positions:
        return binary_energy(variables)
    return binary_energy(
        variables,
        (np.concatenate(linear_positions), np.concatenate(linear_values)),
        (np.concatenate(first), np.concatenate(second), np.concatenate(pair_values)),
        constant,
    )


def count_penalty(variables, groups, low, high, weight=1.0):
    """Return ``weight * sum_g (m_g - low)(m_g - high)`` for the counts ``m_g`` of ones.

    With ``high`` equal to ``low`` or ``low + 1`` it vanishes exactly when every count lies
    in ``[low, high]`` and is at least ``weight`` otherwise.
    """

    groups = [np.asarray(positions, dtype=np.int64) for positions in groups]
    first, second = [], []
    for positions in groups:
        upper_i, upper_j = np.triu_indices(len(positions), k=1)
        first.append(positions[upper_i])
        second.append(positions[upper_j])
    linear = np.concatenate(groups) if groups else np.empty(0, dtype=np.int64)
    pairs = np.concatenate(first) if first else np.empty(0, dtype=np.int64)
    return binary_energy(
        variables,
        (linear, np.full(len(linear), weight * (1.0 - low - high))),
        (pairs, np.concatenate(second) if second else pairs, np.full(len(pairs), 2.0 * weight)),
        weight * low * high * len(groups),
    )


def exceeds(value, limit, tolerance):
    """Return whether ``value`` is above ``limit`` by more than ``tolerance * (1 + |limit|)``,
    an allowance that holds for negative limits such as times before a zero origin."""

    return value > limit + tolerance * (1 + abs(limit))


def integer_limit(limit, loads):
    """Return ``floor(limit)`` for ``loads . x <= limit`` with non-negative integer ``loads``,
    clipped at their total, above which the limit never binds (so any finite or infinite
    limit gives an exact slack equation at the scale of the data)."""

    total = sum(int(load) for load in loads)
    return total if limit >= total else math.floor(limit)


def slack_weights(upper):
    """Return binary weights whose subset sums are exactly the integers ``0..upper``."""

    weights, power = [], 1
    while upper > 0:
        weights.append(min(power, upper))
        upper -= weights[-1]
        power *= 2
    return weights


def strictly_above(upper, lower=0.0):
    """Return a penalty weight strictly larger than the sufficiency bound ``upper - lower``.

    Use an integer increment or a power of two so the penalty fits a coarse
    binary lattice. A near-zero gap uses a floor based on the endpoints' scale.
    """

    bound = upper - lower
    if 0 <= bound < 2**53 and float(upper).is_integer() and float(lower).is_integer():
        # An integral objective range needs only one extra unit. A relative
        # margin would introduce fractional coefficients into integer models.
        return bound + 1.0
    roundoff = 1e-9 * max(abs(upper), abs(lower))
    if bound <= roundoff:
        return max(1.0, dyadic_penalty(roundoff))
    return dyadic_penalty(bound)


def dyadic_penalty(upper):
    """Choose a power of two above a nonnegative witness energy."""

    if not math.isfinite(upper) or upper < 0:
        raise ValueError("A sufficient constraint penalty requires a finite nonnegative energy bound")
    try:
        return math.ldexp(1.0, math.frexp(upper)[1])
    except OverflowError as exc:
        raise ValueError("A sufficient constraint penalty exceeds the float range") from exc


def anchored_linear_terms(terms, *, name, maximize=False):
    """Keep linear objective terms separate from the constraints on their variables."""

    high, low = Binary(f"{name}[1]"), Binary(f"{name}[0]")
    weight = dyadic_penalty(math.fsum(abs(value) for _, value in terms))
    anchor = (-weight if maximize else weight) * (1 - high + low)
    # The anchors take (1, 0). Opposite couplings also keep the objective's
    # contribution out of the original variables' spin fields.
    return anchor + quicksum(value * variable * (high - low) for variable, value in terms)


def binary_sum_rows(variables, terms, target, *, name):
    """Express a nonnegative integer sum as binary carry equations with small coefficients."""

    columns = {}
    for index, cost in terms:
        while cost:
            digit = cost & -cost
            columns.setdefault(digit.bit_length() - 1, []).append((index, 1))
            cost ^= digit
    groups, coefficients, targets = [], [], []
    carry, max_carry = [], 0
    for bit in range(max(max(columns, default=-1) + 1, target.bit_length())):
        column = columns.get(bit, [])
        incoming = column + carry
        max_carry = (max_carry + len(column)) // 2
        carry = []
        for i, weight in enumerate(slack_weights(max_carry)):
            carry.append((len(variables), weight))
            variables.append(Binary(f"c[{name},{bit},{i}]"))
        row = incoming + [(index, -2 * weight) for index, weight in carry]
        rhs = (target >> bit) & 1
        if row or rhs:
            groups.append([index for index, _ in row])
            coefficients.append([coefficient for _, coefficient in row])
            targets.append(rhs)
    if carry:
        groups.append([index for index, _ in carry])
        coefficients.append([weight for _, weight in carry])
        targets.append(0)
    return groups, coefficients, targets


def binary_budget_penalty(variables, costs, budget, weight, *, name="budget"):
    """Penalize selections whose integer costs exceed a finite budget."""

    budget = int(budget) if isinstance(budget, numbers.Integral) else float(budget)
    costs = [int(cost) if isinstance(cost, numbers.Integral) else float(cost) for cost in costs]
    excluded = np.array([i for i, cost in enumerate(costs) if cost > budget], dtype=np.int64)
    penalty = binary_energy(variables, (excluded, np.full(len(excluded), weight)))
    loads = [cost if cost <= budget else 0 for cost in costs]
    if any(cost < 0 or (not isinstance(cost, numbers.Integral) and not float(cost).is_integer()) for cost in loads):
        raise ValueError(f"{name} requires nonnegative integer costs in this formulation")
    loads = list(map(int, loads))
    divisor = max(1, math.gcd(*loads))
    costs = [cost // divisor for cost in loads]
    total = sum(costs)
    limit = math.floor(budget) // divisor
    if total <= limit:
        return penalty
    positive = [i for i, cost in enumerate(costs) if cost]
    two_lightest = nsmallest(2, (costs[i] for i in positive))
    if sum(two_lightest) > limit:
        return penalty + count_penalty(variables, [positive], 0, 1, weight)

    variables = list(variables)
    if limit >= (1 << 12) and limit // two_lightest[0] == 2:
        # At most two positive-cost selections fit. For two selections, only their
        # pairwise conflicts matter, so no large-coefficient slack is needed.
        forbidden = np.array([(i, j) for position, i in enumerate(positive)
                              for j in positive[position + 1:] if costs[i] + costs[j] > limit],
                             dtype=np.int64).reshape(-1, 2)
        penalty = penalty + binary_energy(
            variables, quadratic=(forbidden[:, 0], forbidden[:, 1], np.full(len(forbidden), weight))
        )
        groups = [[*positive, len(variables), len(variables) + 1]]
        coefficients = [np.ones(len(positive) + 2)]
        targets = [2]
        variables += [Binary(f"s[{name},{i}]") for i in range(2)]
    elif limit < (1 << 12):
        slack = slack_weights(limit)
        groups = [[*positive, *range(len(variables), len(variables) + len(slack))]]
        coefficients = [[*(costs[i] for i in positive), *slack]]
        targets = [limit]
        variables += [Binary(f"s[{name},{i}]") for i in range(len(slack))]
    else:
        terms = [(i, costs[i]) for i in positive]
        for bit in range(limit.bit_length()):
            terms.append((len(variables), 1 << bit))
            variables.append(Binary(f"s[{name},{bit}]"))
        groups, coefficients, targets = binary_sum_rows(variables, terms, limit, name=name)
    return penalty + squared_penalty(variables, groups, coefficients, targets, weight)


def _add_binary_limit_carries(model, variables, weights, upper, label, *, complement=False):
    """Encode a weighted binary sum plus slack as a digit-wise integer equality."""

    from ..opt_modeller import Integer, dot

    base = 2**20
    digits = weights
    carry = 0
    place = 0
    while upper or any(digits):
        upper, digit = divmod(upper, base)
        digits, coefficients = zip(*(divmod(weight, base) for weight in digits))
        slack = Integer(f"slack[{label},{place}]", 0, base - 1)
        outgoing = Integer(f"carry[{label},{place}]", 0, len(variables)) if upper or any(digits) else 0
        selected = dot(coefficients, variables)
        if complement:
            selected = -selected
            digit -= sum(coefficients)
        model.add_constraint(carry + selected + slack == digit + base * outgoing, label=f"{label}_{place}")
        carry = outgoing
        place += 1


def budget_exceeded(costs, budget, total):
    """Compare selected costs with the budget in the units supplied by the caller."""

    if budget == math.inf:
        return False
    if all(isinstance(value, numbers.Integral) or float(value).is_integer() for value in costs):
        return sum(map(int, costs)) > math.floor(budget)
    rounded = math.fsum(costs)
    if rounded != budget:
        return rounded > budget
    return sum((Fraction(float(value)) for value in costs), Fraction()) > Fraction(budget)


def balance_scale(amount):
    """Scale small balance rows by a power of two within the solver's matrix range."""

    if 0 < abs(amount) < 1:
        return math.ldexp(1.0, min(40, 1 - math.frexp(abs(amount))[1]))
    return 1.0


def _quadratized(model):
    """Return the exact QUBO of a binary polynomial model (shared Rosenberg products).

    The auxiliary product variables are named ``__qpiai_product_<k>``; decoding ignores them.
    """

    from ..opt_modeller import Binary, hubo_to_qubo

    if not model.constraints and model.objective is not None and model.objective.degree() <= 2:
        return model
    terms = model._to_hubo_dict(allow_rounded_offset=not model.constraints)
    reduction = hubo_to_qubo(terms, matrix_format="upper")
    variables = [Binary(name) for name in reduction.variable_names]
    keys = np.array(list(reduction.qubo), dtype=np.int64).reshape(-1, 2)
    values = np.array(list(reduction.qubo.values()), dtype=np.float64)
    diagonal = keys[:, 0] == keys[:, 1]
    energy = binary_energy(
        variables,
        (keys[diagonal, 0], values[diagonal]),
        (keys[~diagonal, 0], keys[~diagonal, 1], values[~diagonal]),
        reduction.offset if model.constraints else 0.0,
    )
    if not model.constraints:
        sign = -1 if model.sense == "MAX" else 1
        energy = energy + quicksum(sign * value for value in model.objective._constant_contributions)
    qubo = Model(model.name)
    if model.sense == "MAX":
        qubo.maximize(-energy)
    else:
        qubo.minimize(energy)
    return qubo


def _linearized(model):
    """Return an exact MILP of a binary polynomial model.

    Each product of two or more variables becomes ``p`` in ``[0, 1]``, bounded above by
    every factor when its coefficient is negative and below by ``sum - (degree - 1)`` when
    positive, so that at an optimum ``p`` equals the product.
    """

    from ..opt_modeller import Binary, Continuous

    polynomial = model._to_hubo_dict(allow_rounded_offset=not model.constraints)
    if not model.constraints:
        polynomial.pop((), None)
    x = {name: Binary(name) for name in model.hubo_variable_names}
    milp = Model(model.name)
    terms = []
    for k, (factors, coefficient) in enumerate(polynomial.items()):
        if len(factors) <= 1:
            terms.append(coefficient * x[factors[0]] if factors else coefficient)
            continue
        product = Continuous(f"__qpiai_product[{k}]", 0.0, 1.0)
        if coefficient < 0:
            for name in factors:
                milp.add_constraint(product <= x[name])
        else:
            milp.add_constraint(product >= quicksum(x[name] for name in factors) - (len(factors) - 1))
        terms.append(coefficient * product)
    if not model.constraints:
        sign = -1 if model.sense == "MAX" else 1
        terms.extend(sign * value for value in model.objective._constant_contributions)
    objective = quicksum(terms)
    if model.sense == "MAX":
        milp.maximize(-objective)
    else:
        milp.minimize(objective)
    return milp


def _spin_model(model):
    """Return the exact spin form ``x = (1 + s) / 2`` of a binary quadratic model."""

    with model._compilation_transaction():
        converted = model._to_ising({}, allow_rounded_offset=not model.constraints)
    sign = -1 if model.sense == "MAX" else 1
    spins = [Spin(name) for name in converted.variable_names]
    linear = converted.linear
    quadratic = converted.quadratic
    constants = [sign * converted.offset]
    if not model.constraints and model.objective is not None:
        # In a multilinear binary polynomial the constant spin term is the
        # expectation at independent fair bits. Retain any part below its ULP.
        powers = [(value, len(term.variables)) for term in model.objective.to_terms()
                  for value in term._coefficient_contributions]
        parts = model.objective._constant_contributions
        difference = finite_fsum([*parts, -constants[0], *(math.ldexp(value, -power) for value, power in powers)])
        excess = (sum(map(Fraction, parts), -Fraction(constants[0])) +
                  sum(Fraction(value) / (1 << power) for value, power in powers)) if difference else Fraction()
        while excess:
            limb = float(excess)
            if not limb:
                break
            constants.append(limb)
            excess -= Fraction(limb)
    energy = quicksum(
        [
            *(sign * coefficient * spins[i] for i, coefficient in linear.items()),
            *(sign * coefficient * spins[i] * spins[j] for (i, j), coefficient in quadratic.items()),
            *constants,
        ]
    )
    spin_model = Model(model.name)
    (spin_model.maximize if model.sense == "MAX" else spin_model.minimize)(energy)
    return spin_model


# Input validation -----------------------------------------------------------------------------


def float_array(values, name):
    """Return ``values`` as a float array. Complex, date and time entries are rejected, not
    truncated, and so are integers a float cannot hold exactly."""

    inexact = False
    try:
        array = np.asarray(values) if isinstance(values, np.ndarray) else np.asarray(values, dtype=object)
        kind = array.dtype.kind
        if kind in "cMm":
            raise TypeError(f"{name} is not real")
        if kind in "iu":
            items = array[np.abs(array.astype(np.float64)) >= 2**53].tolist()  # rounding starts here
        else:
            items = array.flat if kind == "O" else ()
        for item in items:
            if isinstance(item, (np.datetime64, np.timedelta64)) or (
                isinstance(item, numbers.Complex) and not isinstance(item, numbers.Real)
            ):
                raise TypeError(f"{name} is complex")
            converted = float(item)  # also rejects dates and other non-numbers
            inexact = inexact or (isinstance(item, numbers.Integral) and int(converted) != int(item))
            if isinstance(item, numbers.Number) and converted == 0 and item != 0:
                raise ValueError(f"{name} contains a nonzero number below the float range")
            if isinstance(item, numbers.Number) and math.isinf(converted) and item != converted:
                raise ValueError(f"{name} contains a finite number above the float range")
        original = array
        with np.errstate(over="ignore", under="ignore"):
            array = array.astype(np.float64)  # a copy: templates keep it, and the caller may not
        if kind == "f" and original.dtype.itemsize > array.dtype.itemsize and np.any(
            (np.isfinite(original) & ~np.isfinite(array)) | ((original != 0) & (array == 0))
        ):
            raise ValueError(f"{name} contains a number outside the float range")
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain real numbers") from exc
    if inexact:
        raise ValueError(f"{name} has an integer beyond 2**53, which a float cannot hold exactly")
    return array


def real_array(values, name, *, ndim=None, nonnegative=False, allow_infinite=False):
    """Return ``values`` as a float array after checking its shape and entries."""

    array = float_array(values, name)
    if ndim is not None and array.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}-dimensional, got shape {array.shape}")
    if np.isnan(array).any() or (not allow_infinite and np.isinf(array).any()):
        raise ValueError(f"{name} must contain finite numbers")
    if nonnegative and (array < 0).any():
        raise ValueError(f"{name} must be non-negative")
    return array


def integer_array(values, name, *, ndim=None, minimum=None):
    """Return ``values`` as an integer array, rejecting non-integral entries."""

    array = real_array(values, name, ndim=ndim)
    if not np.all(array == np.round(array)) or (np.abs(array) > 2**53).any():
        raise ValueError(f"{name} must contain integers")
    if minimum is not None and (array < minimum).any():
        raise ValueError(f"{name} must be at least {minimum}")
    return array.astype(np.int64)


def positive_integer(value, name, *, minimum=1):
    if not isinstance(value, numbers.Integral) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}")
    return int(value)


def flag(value, name):
    """Return ``value`` as a ``bool``, accepting Python and NumPy booleans."""

    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    raise TypeError(f"{name} must be True or False")


def _exact_integer(value, name):
    """Reject an integer that a float would round, as :func:`float_array` does."""

    if isinstance(value, numbers.Integral) and int(float(value)) != int(value):
        raise ValueError(f"{name} is an integer beyond 2**53, which a float cannot hold exactly")


def finite_real(value, name, *, nonnegative=False):
    if not is_finite_real(value) or (nonnegative and value < 0):
        kind = "non-negative" if nonnegative else "finite"
        raise ValueError(f"{name} must be a {kind} real number")
    _exact_integer(value, name)
    return float(value)


def graph_edges(graph, *, directed=False, weight="weight", parallel=False, with_keys=False):
    """Return ``(nodes, edges)`` from an edge list or a NetworkX-style graph (multigraphs too).

    Edges are ``(u, v)``, ``(u, v, weight)`` or ``(u, v, attributes)`` with the weight
    under ``weight`` (default 1), as in NetworkX; ``edges`` is a list of ``(i, j, weight)``
    node positions. Repeated edges are parallel edges: kept apart with ``parallel=True``
    (for models with a variable per edge) and otherwise merged by adding their weights,
    which is equivalent where only their endpoints matter. With ``with_keys=True``,
    also return the source edge identifiers. Self-loops are rejected.
    """

    original_keys = None
    if hasattr(graph, "nodes") and hasattr(graph, "edges"):
        nodes = list(graph.nodes)
        if with_keys and getattr(graph, "is_multigraph", lambda: False)():
            records = list(graph.edges(keys=True, data=weight, default=1.0))
            original_keys = [(u, v, k) for u, v, k, _ in records]
            items = [(u, v, value) for u, v, _, value in records]
        else:
            items = list(graph.edges(data=weight, default=1.0))
        directed = directed or bool(getattr(graph, "is_directed", lambda: False)())
    else:
        try:
            items = [tuple(edge) for edge in graph]
        except TypeError as exc:
            raise ValueError("graph must be an edge list or a NetworkX-style graph") from exc
        nodes = list(dict.fromkeys(node for edge in items for node in edge[:2]))
    position = {node: index for index, node in enumerate(nodes)}
    edges, merged, pairs = [], {}, []
    for edge in items:
        if len(edge) not in (2, 3):
            raise ValueError(f"Edge {edge!r} must be (u, v), (u, v, weight) or (u, v, attributes)")
        u, v = edge[0], edge[1]
        w = 1.0 if len(edge) == 2 else edge[2]
        if hasattr(w, "items"):
            w = w.get(weight, 1.0)
        if u == v:
            raise ValueError(f"Self-loop at node {u!r} is not allowed")
        if not is_finite_real(w):
            raise ValueError(f"Edge ({u!r}, {v!r}) weight must be a finite real number")
        _exact_integer(w, f"Edge ({u!r}, {v!r}) weight")
        i, j = position[u], position[v]
        key = (i, j) if directed else (min(i, j), max(i, j))
        if with_keys:
            pairs.append(key)
        if parallel or with_keys or key not in merged:
            merged[key] = len(edges)
            edges.append([i, j, [float(w)]])
        else:
            edges[merged[key]][2].append(float(w))
    # One rounding of the exact sum, so the merged weight does not depend on edge order.
    rows = [(i, j, finite_fsum(weights)) for i, j, weights in edges]
    if not with_keys:
        return nodes, rows
    if original_keys is not None:
        return nodes, rows, original_keys
    if len(set(pairs)) == len(pairs):
        return nodes, rows, [(nodes[i], nodes[j]) for i, j, _ in rows]
    ordinals = {}
    keys = []
    for pair, (i, j, _) in zip(pairs, rows):
        index = ordinals.get(pair, 0)
        keys.append((nodes[i], nodes[j], index))
        ordinals[pair] = index + 1
    return nodes, rows, keys


def distance_matrix(points, name="points"):
    """Return the Euclidean distances between the rows of ``points``. Each difference is
    scaled by its largest coordinate first, so no square overflows or underflows; a
    distance beyond the float range is an error, not an infinite (forbidden) one."""

    delta = np.abs(points[:, None, :] - points[None, :, :])
    largest = delta.max(axis=2, initial=0.0)
    if not np.isfinite(largest).all():
        raise ValueError(f"The distances between {name} exceed the float range")
    safe = np.where(largest > 0, largest, 1.0)
    distances = safe * np.sqrt(((delta / safe[..., None]) ** 2).sum(axis=2))
    if not np.isfinite(distances).all():
        raise ValueError(f"The distances between {name} exceed the float range")
    return distances


def node_values(nodes, values, name, *, default=1.0, nonnegative=False):
    """Return per-node values aligned with ``nodes`` from a mapping, adding unseen nodes."""

    if values is None:
        return nodes, np.full(len(nodes), default)
    if not hasattr(values, "items"):
        raise ValueError(f"{name} must be a mapping from node to value")
    known = set(nodes)
    nodes = nodes + [node for node in values if node not in known]
    array = real_array([values.get(node, default) for node in nodes], name, nonnegative=nonnegative)
    return nodes, array


def edge_table(graph, fields, *, directed=False):
    """Return ``(nodes, endpoints, attributes)`` of a graph with numeric edge attributes.

    ``graph`` is a NetworkX-style graph or a list of ``(u, v)`` / ``(u, v, attributes)``
    tuples. ``fields`` maps attribute names to defaults (``None`` makes one required);
    ``endpoints`` is an ``(edges, 2)`` array of node positions. Repeated edges are kept as
    parallel edges.
    """

    if hasattr(graph, "nodes") and hasattr(graph, "edges"):
        nodes = list(graph.nodes)
        items = list(graph.edges(data=True))
        directed = directed or bool(getattr(graph, "is_directed", lambda: False)())
    else:
        try:
            items = [tuple(edge) for edge in graph]
        except TypeError as exc:
            raise ValueError("graph must be an edge list or a NetworkX-style graph") from exc
        nodes = list(dict.fromkeys(node for edge in items for node in edge[:2]))
    position = {node: index for index, node in enumerate(nodes)}
    endpoints, values = [], {name: [] for name in fields}
    for edge in items:
        if len(edge) not in (2, 3) or (len(edge) == 3 and not hasattr(edge[2], "get")):
            raise ValueError(f"Edge {edge!r} must be (u, v) or (u, v, attributes)")
        u, v = edge[0], edge[1]
        attributes = edge[2] if len(edge) == 3 else {}
        if u == v:
            raise ValueError(f"Self-loop at node {u!r} is not allowed")
        endpoints.append((position[u], position[v]))
        for name, default in fields.items():
            value = attributes.get(name, default)
            if value is None:
                raise ValueError(f"Edge ({u!r}, {v!r}) has no {name!r}")
            values[name].append(value)
    arrays = {name: real_array(column, name, allow_infinite=True) if column else np.empty(0)
              for name, column in values.items()}
    for name, array in arrays.items():
        if np.isneginf(array).any():
            raise ValueError(f"Edge {name} cannot be -inf")
    return nodes, np.array(endpoints, dtype=np.int64).reshape(-1, 2), arrays
