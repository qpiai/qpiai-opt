"""Private mathematical, conversion, execution, and sampling helpers."""

from __future__ import annotations

import math
import numbers
import re
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from fractions import Fraction
from itertools import combinations
from types import SimpleNamespace
from typing import Any

import numpy as np
from scipy.optimize import minimize

from .._numeric import finite_fsum, finite_sum_products, fsum_by_key, is_finite_real
from ..opt_modeller.converters import _conversion_offset, _IsingData, _qubo_to_ising_data
from ..opt_modeller.expressions import _MAX_MULTIPLICATION_WORK
from ..opt_modeller.model import Model
from ..opt_modeller.utils.exceptions import InvalidQUBOError, ModelCompilationError
from ..opt_solvers.exceptions import APIError, AuthenticationError, _add_exception_note
from ..opt_solvers.hubo.models import HUBOProblem
from ..opt_solvers.ising import IsingProblem
from ..opt_solvers.qubo.models import QUBOProblem, _validated_qubo_problem
from .types import (
    CVaR,
    LogicalCircuitInfo,
    QuantumRun,
    QuantumSample,
    WarmStart,
    _normalize_json_value,
)

_LOCAL_EXECUTION_BACKEND = "QpiAI-QSV-Local"
_DEFAULT_EXPERIMENT_NAME = "Default Experiment"

# QPU job limits enforced by the Opt backend (services/qpu_circuits.go).
_QPU_MAX_CIRCUITS_PER_JOB = 20
_QPU_MAX_CIRCUIT_BYTES = 64 * 1024
_QPU_MAX_JOB_BYTES = 192 * 1024
_QPU_MAX_SHOTS = 100_000
_QASM_EXPONENT = re.compile(r"(?<=[(,\s+\-])([0-9]+)[eE]([+-]?[0-9]+)(?=[),;\s])")


def _quantum_types():
    try:
        from qpiai_quantum import Circuit, QpiAIQuantumAuth
        from qpiai_quantum.applications.matter.models import QubitHamiltonian
        from qpiai_quantum.simulator import StatevectorSimulator
    except ImportError as exc:  # pragma: no cover - depends on optional installation
        raise ImportError(
            "Gate-based optimization requires the optional 'qpiai-quantum' dependency. "
            "Install it with: pip install 'qpiai-opt[quantum]'"
        ) from exc
    return Circuit, QubitHamiltonian, QpiAIQuantumAuth, StatevectorSimulator


def _verify_qcloud_authentication() -> str:
    """Verify the active quantum-SDK credential without creating cloud work."""

    _, _, authentication, _ = _quantum_types()
    try:
        user = authentication.me()
    except Exception as exc:
        raise AuthenticationError(
            "QCloud authentication could not be verified. "
            "Register at https://qcloud.qpiai.tech/ to obtain a valid API key, "
            "then call QpiAIQuantumAuth.login(QCLOUD_API_KEY). "
            "If you already have a valid key, check connectivity and retry."
        ) from exc
    if not isinstance(user, dict) or any(
        not isinstance(user.get(field), str) or not user[field].strip()
        for field in ("name", "email", "api_key")
    ):
        raise AuthenticationError(
            "QCloud authentication returned an unverifiable user record. "
            "Register at https://qcloud.qpiai.tech/ to obtain a valid API key, "
            "then call QpiAIQuantumAuth.login(QCLOUD_API_KEY)."
        )
    return user["api_key"]


def _is_qubit_hamiltonian(value: Any) -> bool:
    try:
        _, qubit_hamiltonian, _, _ = _quantum_types()
    except ImportError:
        return False
    return isinstance(value, qubit_hamiltonian)


def _terms(hamiltonian: Any) -> list[tuple[list[tuple[int, str]], float]]:
    """Return canonical, accurately aggregated real Pauli terms."""

    if not _is_qubit_hamiltonian(hamiltonian):
        raise TypeError("Hamiltonian must be qpiai_quantum.QubitHamiltonian")
    raw_terms = hamiltonian.get_hamiltonian_terms()
    if not isinstance(raw_terms, (list, tuple)):
        raise ValueError("Hamiltonian terms must be a sequence")
    contributions = []
    offsets = []
    for position, raw_term in enumerate(raw_terms):
        if not isinstance(raw_term, (list, tuple)) or len(raw_term) != 2:
            raise ValueError(f"Hamiltonian term {position} must be (operators, coefficient)")
        raw_ops, coefficient = raw_term
        if not isinstance(raw_ops, (list, tuple)):
            raise ValueError(f"Hamiltonian term {position} operators must be a sequence")
        if not is_finite_real(coefficient):
            raise ValueError(f"Hamiltonian coefficient at term {position} must be finite and real")
        operators = []
        seen = set()
        for operator_position, raw_operator in enumerate(raw_ops):
            if not isinstance(raw_operator, (list, tuple)) or len(raw_operator) != 2:
                raise ValueError(
                    f"Hamiltonian operator {operator_position} in term {position} must be (qubit, Pauli)"
                )
            qubit, pauli = raw_operator
            if isinstance(qubit, bool) or not isinstance(qubit, numbers.Integral) or qubit < 0:
                raise ValueError("Hamiltonian qubit indices must be non-negative integers")
            qubit = int(qubit)
            if qubit in seen:
                raise ValueError("a Hamiltonian term cannot repeat a qubit")
            seen.add(qubit)
            if not isinstance(pauli, str) or pauli.upper() not in {"I", "X", "Y", "Z"}:
                raise ValueError(f"unsupported Pauli operator {pauli!r}")
            if pauli.upper() != "I":
                operators.append((qubit, pauli.upper()))
        if operators:
            contributions.append((tuple(sorted(operators)), float(coefficient)))
        else:
            offsets.append(float(coefficient))
    try:
        aggregated = fsum_by_key(contributions)
        if offsets:
            aggregated[()] = _conversion_offset(offsets, "Qubit Hamiltonian")
    except OverflowError as exc:
        raise ValueError("Hamiltonian coefficient aggregation overflowed") from exc
    except InvalidQUBOError as exc:
        raise ValueError(str(exc)) from exc
    return [
        (list(operators), coefficient)
        for operators, coefficient in sorted(
            aggregated.items(), key=lambda item: (len(item[0]), item[0])
        )
        if coefficient != 0.0
    ]


def _n_qubits(
    terms: Sequence[tuple[list[tuple[int, str]], float]],
    hamiltonian: Any | None = None,
) -> int:
    inferred = max((qubit for operators, _ in terms for qubit, _ in operators), default=-1) + 1
    if hamiltonian is not None:
        raw_inferred = (
            max(
                (
                    int(qubit)
                    for operators, _ in hamiltonian.get_hamiltonian_terms()
                    for qubit, _ in operators
                ),
                default=-1,
            )
            + 1
        )
        inferred = max(inferred, raw_inferred)
    explicit = getattr(hamiltonian, "n_qubits", None) if hamiltonian is not None else None
    if explicit is None:
        return inferred
    if (
        isinstance(explicit, bool)
        or not isinstance(explicit, numbers.Integral)
        or explicit < inferred
    ):
        raise ValueError("Hamiltonian n_qubits must be an integer covering every Pauli term")
    return int(explicit)


def _qubo_to_ising(problem: Any, *, allow_rounded_fields: bool = False) -> _IsingData:
    if isinstance(problem, Mapping):
        from ..opt_solvers.routing import _normalize, classify

        problem = _normalize(problem, classify(problem))
    if isinstance(problem, _IsingData):
        return problem
    if isinstance(problem, IsingProblem):
        return problem._as_minimization()
    if isinstance(problem, QUBOProblem):
        contributions = []
        for (left, right), coefficient in problem.qubo_dict.items():
            contributions.append((tuple(sorted((int(left), int(right)))), float(coefficient)))
        try:
            direct = {
                pair: coefficient
                for pair, coefficient in fsum_by_key(contributions).items()
                if coefficient != 0.0
            }
        except OverflowError as exc:
            raise ValueError("QUBO coefficient aggregation overflowed") from exc
        if problem.sense == "MAX":
            direct = {key: -value for key, value in direct.items()}
            offset = -float(problem.offset)
        else:
            offset = float(problem.offset)
        return _qubo_to_ising_data(
            direct,
            num_variables=problem.num_variables,
            constant=offset,
            variable_names=problem.variable_names,
            allow_rounded_fields=allow_rounded_fields,
        ).with_original_sense(problem.sense)
    if isinstance(problem, Model):
        detected = problem.validate()
        raise ValueError(
            f"gate-based optimization does not implicitly transform {detected} Model input; convert explicitly to QUBO or Ising first"
        )
    if _is_qubit_hamiltonian(problem):
        return convert_from_qubit_hamiltonian(problem)
    raise TypeError(
        "gate-based optimization requires explicit QUBOProblem, IsingProblem, or diagonal QubitHamiltonian input"
    )


def _pauli_terms(ising: _IsingData) -> list[tuple[list[tuple[int, str]], float]]:
    terms = []
    if ising.offset:
        terms.append(([], float(ising.offset)))
    terms.extend(
        ([(index, "Z")], -float(coefficient)) for index, coefficient in sorted(ising.linear.items())
    )
    terms.extend(
        ([(left, "Z"), (right, "Z")], float(coefficient))
        for (left, right), coefficient in sorted(ising.quadratic.items())
    )
    return terms


def convert_to_qubit_hamiltonian(problem: Any):
    """Convert QUBO/Ising input exactly under ``z = -s``."""

    _, qubit_hamiltonian, _, _ = _quantum_types()
    ising = _qubo_to_ising(problem)
    result = qubit_hamiltonian(_pauli_terms(ising))
    result.n_qubits = ising.num_variables
    result.variable_names = tuple(ising.variable_names)
    result.original_sense = ising.original_sense
    return result


def _hubo_to_qubit_hamiltonian(problem: HUBOProblem):
    """Substitute x=(1-Z)/2 exactly, retaining higher-locality Z products."""

    _, hamiltonian_type, _, _ = _quantum_types()
    names = problem.variable_names or tuple(
        sorted({name for term in problem.polynomial_dict for name in term})
    )
    indices = {name: index for index, name in enumerate(names)}
    work = sum(1 << len(term) for term in problem.polynomial_dict)
    if work > _MAX_MULTIPLICATION_WORK:
        raise ModelCompilationError(
            f"HUBO-to-Hamiltonian expansion exceeds the {_MAX_MULTIPLICATION_WORK:,} polynomial-work limit; "
            "quadratize explicitly with hubo_to_qubo() to use a two-local Hamiltonian"
        )
    sign = -1.0 if problem.sense == "MAX" else 1.0

    def contributions():
        for term, coefficient in problem.polynomial_dict.items():
            scaled = math.ldexp(sign * coefficient, -len(term))
            if coefficient != 0.0 and scaled == 0.0:
                raise ModelCompilationError(
                    "HUBO-to-Hamiltonian conversion underflowed; rescale the polynomial"
                )
            register = sorted(indices[name] for name in term)
            for size in range(len(register) + 1):
                for subset in combinations(register, size):
                    yield tuple((index, "Z") for index in subset), -scaled if size % 2 else scaled

    try:
        coefficients = fsum_by_key(contributions())
    except OverflowError as exc:
        raise ModelCompilationError(
            "HUBO-to-Hamiltonian conversion overflowed; rescale the polynomial"
        ) from exc
    hamiltonian = hamiltonian_type(
        [
            (list(operators), coefficient)
            for operators, coefficient in sorted(
                coefficients.items(), key=lambda item: (len(item[0]), item[0])
            )
            if coefficient != 0.0
        ]
    )
    hamiltonian.n_qubits = len(names)
    hamiltonian.variable_names = tuple(names)
    hamiltonian.original_sense = problem.sense
    return hamiltonian


def convert_from_qubit_hamiltonian(problem: Any) -> _IsingData:
    """Convert identity/Z/ZZ terms exactly to the SDK's Ising convention."""

    terms = _terms(problem)
    linear_contributions = []
    quadratic_contributions = []
    offsets = []
    for operators, coefficient in terms:
        if any(pauli != "Z" for _, pauli in operators):
            raise ValueError(
                "QubitHamiltonian to Ising conversion supports only identity, Z, and ZZ terms"
            )
        if not operators:
            offsets.append(coefficient)
        elif len(operators) == 1:
            linear_contributions.append((operators[0][0], -coefficient))
        elif len(operators) == 2:
            quadratic_contributions.append(
                (tuple(sorted((operators[0][0], operators[1][0]))), coefficient)
            )
        else:
            raise ValueError("Hamiltonian terms with locality above two are not Ising models")
    try:
        linear = {
            index: value
            for index, value in fsum_by_key(linear_contributions).items()
            if value != 0.0
        }
        quadratic = {
            pair: value
            for pair, value in fsum_by_key(quadratic_contributions).items()
            if value != 0.0
        }
        offset = finite_fsum(offsets) if offsets else 0.0
    except OverflowError as exc:
        raise ValueError("Hamiltonian to Ising conversion overflowed") from exc
    n_qubits = _n_qubits(terms, problem)
    names = getattr(problem, "variable_names", ())
    if names and len(names) != n_qubits:
        raise ValueError("Hamiltonian variable_names must contain one name per qubit")
    sense = getattr(problem, "original_sense", "MIN")
    return _IsingData(
        linear=linear,
        quadratic=quadratic,
        offset=offset,
        num_variables=n_qubits,
        variable_names=tuple(names),
        original_sense=sense,
    )


@dataclass(frozen=True)
class _ProblemContext:
    problem: Any
    ising: _IsingData
    problem_class: str
    optimization_source: bool
    transformed: bool
    transformations: list[dict[str, Any]] = field(default_factory=list)

    @property
    def optimization_offset(self) -> float:
        if self.problem_class != "QUBO":
            return self.ising.offset
        return -self.problem.offset if self.problem.sense == "MAX" else self.problem.offset


def _problem_context(problem: Any) -> _ProblemContext:
    if isinstance(problem, (Mapping, QUBOProblem, IsingProblem)):
        from ..opt_solvers.routing import _normalize, classify

        problem = _normalize(problem, classify(problem))
    if _is_qubit_hamiltonian(problem):
        return _ProblemContext(
            problem, convert_from_qubit_hamiltonian(problem), "QUBIT_HAMILTONIAN", False, True
        )
    if not isinstance(problem, (QUBOProblem, IsingProblem)):
        if isinstance(problem, Model):
            _qubo_to_ising(problem)
        raise TypeError("gate-based optimization requires QUBOProblem, IsingProblem, or QubitHamiltonian")
    # Variational circuit synthesis uses binary64 angles. The context retains
    # the QUBO for sample ranking, source objectives and exact residual search.
    ising = _qubo_to_ising(problem, allow_rounded_fields=True)
    if isinstance(problem, IsingProblem):
        problem_class = "ISING"
        transformed = problem._source_model is not None
    else:
        problem_class = "QUBO"
        transformed = True
    source_model = problem._source_model
    records = source_model.transformations() if source_model is not None else []
    for record in records:
        mapping = record.get("variable_mapping")
        if (
            record.get("transformation") in {"native_ising", "qubo_to_ising"}
            and record.get("stage") in {"representation_compilation", "representation_conversion"}
            and isinstance(mapping, dict)
            and all(isinstance(index, int) and not isinstance(index, bool) for index in mapping)
        ):
            record["variable_mapping"] = {str(index): name for index, name in mapping.items()}
    records = _normalize_json_value(records)
    return _ProblemContext(problem, ising, problem_class, True, transformed, records)


def _bit_to_spin(bitstring: str, n_qubits: int) -> tuple[int, ...]:
    if (
        not isinstance(bitstring, str)
        or len(bitstring) != n_qubits
        or any(character not in "01" for character in bitstring)
    ):
        raise ValueError("gate-based optimization returned an invalid computational-basis bitstring")
    return tuple(2 * int(character) - 1 for character in reversed(bitstring))


def _spin_to_bitstring(spins: Sequence[int]) -> str:
    values = tuple(spins)
    if not values or any(
        isinstance(value, bool)
        or not isinstance(value, numbers.Integral)
        or int(value) not in {-1, 1}
        for value in values
    ):
        raise ValueError("spin values must be a non-empty sequence in {-1, +1}")
    return "".join(str((1 + int(value)) // 2) for value in reversed(values))


def _optimization_coordinates(
    context: _ProblemContext,
    spins: Sequence[int],
) -> tuple[Fraction | None, list[int], dict[str, Any], bool]:
    problem = context.problem
    spins = tuple(int(value) for value in spins)
    if isinstance(problem, IsingProblem):
        assignment = problem.decode(spins)
        if problem._source_model is not None:
            objective, feasible = _evaluate_model_source(problem._source_model, assignment)
        else:
            feasible = True
            objective = Fraction(problem.offset) + sum(
                Fraction(coefficient) * spins[index] for index, coefficient in problem.linear.items()
            ) + sum(
                Fraction(coefficient) * (spins[left] * spins[right])
                for (left, right), coefficient in problem.quadratic.items()
            )
        return objective, list(spins), assignment, bool(feasible)
    bits = [int((1 + value) // 2) for value in spins]
    if isinstance(problem, QUBOProblem):
        source_model = getattr(problem, "_source_model", None)
        if source_model is not None:
            assignment = source_model.decode_qubo_sample(bits)
            objective, feasible = _evaluate_model_source(source_model, assignment)
            return objective, bits, assignment, feasible
        names = problem.variable_names or tuple(
            f"x[{index}]" for index in range(problem.num_variables)
        )
        objective = Fraction(problem.offset) + sum(
            Fraction(coefficient) for (left, right), coefficient in problem.qubo_dict.items()
            if bits[left] and bits[right]
        )
        return objective, bits, dict(zip(names, bits)), True
    raise TypeError("optimization source coordinates are unavailable")


def _evaluate_model_source(model: Model, assignment: Mapping[str, Any]) -> tuple[Fraction | None, bool]:
    evaluate = getattr(model, "_evaluate_quantum_source", None)
    if evaluate is not None:
        return evaluate(assignment)
    objective = model.objective
    values = {name: Fraction(float(value)) for name, value in assignment.items()}
    exact = sum(map(Fraction, objective._constant_contributions), Fraction()) + sum(
        sum(map(Fraction, term._coefficient_contributions), Fraction())
        * math.prod(values[variable.name] for variable in term.variables)
        for term in objective.terms
    )
    return exact, bool(model.is_feasible(assignment))


def _qubo_energy(problem: QUBOProblem, bits: Sequence[int], offset: float) -> float:
    try:
        return finite_fsum(
            [
                offset,
                *(
                    coefficient * bits[left] * bits[right]
                    for (left, right), coefficient in problem.qubo_dict.items()
                ),
            ]
        )
    except OverflowError as exc:
        raise ValueError("QUBO energy evaluation overflowed; rescale the problem") from exc


def _optimization_energy(context: _ProblemContext, bitstring: str) -> float:
    spins = _bit_to_spin(bitstring, context.ising.num_variables)
    if isinstance(context.problem, QUBOProblem):
        energy = _qubo_energy(context.problem, [(1 + spin) // 2 for spin in spins], 0.0)
        return -energy if context.problem.sense == "MAX" else energy
    return finite_fsum([
        *(coefficient * spins[i] for i, coefficient in context.ising.linear.items()),
        *(coefficient * spins[i] * spins[j] for (i, j), coefficient in context.ising.quadratic.items()),
    ])


def _validate_counts(counts: Any, n_qubits: int) -> dict[str, int]:
    if not isinstance(counts, Mapping):
        raise RuntimeError("gate-based optimization returned no measurement-count mapping")
    normalized = {}
    for bitstring, count in counts.items():
        if (
            not isinstance(bitstring, str)
            or len(bitstring) != n_qubits
            or any(character not in "01" for character in bitstring)
        ):
            raise RuntimeError("gate-based optimization returned an invalid bitstring")
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise RuntimeError("gate-based optimization returned an invalid sample count")
        if count:
            normalized[bitstring] = count
    if not normalized:
        raise RuntimeError("gate-based optimization returned no measurement samples")
    return normalized


def _aggregate_counts(
    counts: Mapping[str, int],
    energy_of: Callable[[str], float],
    aggregation: CVaR | None,
) -> float:
    total = sum(counts.values())
    if total <= 0:
        raise RuntimeError("gate-based optimization returned no measurement samples")
    population = defaultdict(int)
    for bitstring, count in counts.items():
        energy = energy_of(bitstring)
        if not is_finite_real(energy):
            raise RuntimeError("sample energy is not finite")
        population[energy] += count
    remaining = target = (Fraction(aggregation.alpha) * total
                          if aggregation is not None and aggregation.alpha != 1.0 else total)
    weighted = 0
    entries = sorted(population.items()) if target != total else population.items()
    for energy, count in entries:
        used = min(remaining, count)
        weighted += Fraction(energy) * used
        remaining -= used
        if not remaining:
            break
    exact = Fraction(weighted, target)
    value = float(exact)
    if not math.isfinite(value) or (value == 0.0 and exact):
        raise ValueError("Sample expectation is not representable; rescale sample energies")
    return value


def _samples_and_best(
    context: _ProblemContext,
    observed_counts: Mapping[str, int],
) -> tuple[list[QuantumSample], tuple[float, list[int], dict[str, Any]] | None, float | None]:
    total = sum(observed_counts.values())
    if total <= 0:
        return [], None, None
    samples = [
        _quantum_sample(context, bitstring, count, total)
        for bitstring, count in sorted(observed_counts.items())
    ]
    best_sample = _best_sample(context, samples)
    best = None
    best_generic = None
    if context.optimization_source and best_sample is not None:
        best = (best_sample.objective, best_sample.solution, best_sample.variable_assignment)
    elif best_sample is not None:
        best_generic = best_sample.internal_energy
    return samples, best, best_generic


def _quantum_sample(
    context: _ProblemContext, bitstring: str, count: int, total: int
) -> QuantumSample:
    spins = _bit_to_spin(bitstring, context.ising.num_variables)
    if isinstance(context.problem, QUBOProblem):
        internal_energy = _qubo_energy(
            context.problem, [(1 + spin) // 2 for spin in spins], context.problem.offset
        )
        if context.problem.sense == "MAX":
            internal_energy = -internal_energy
    else:
        internal_energy = float(context.ising.energy(spins))
    if not context.optimization_source:
        return QuantumSample(
            bitstring=bitstring,
            count=count,
            probability=count / total,
            internal_energy=internal_energy,
        )
    objective, solution, assignment, feasible = _optimization_coordinates(context, spins)
    return QuantumSample(
        bitstring=bitstring,
        count=count,
        probability=count / total,
        internal_energy=internal_energy,
        objective=None if objective is None else float(objective),
        exact_objective=None if objective is None else str(objective),
        feasible=feasible,
        solution=solution,
        variable_assignment=assignment,
    )


def _best_sample(
    context: _ProblemContext, samples: Sequence[QuantumSample]
) -> QuantumSample | None:
    """Best feasible source objective, or lowest energy for a generic Hamiltonian; ties
    go to the lexicographically smallest bitstring."""

    if not context.optimization_source:
        return min(
            samples, key=lambda sample: (sample.internal_energy, sample.bitstring), default=None
        )
    sign = 1 if context.ising.original_sense == "MIN" else -1
    return min(
        (sample for sample in samples if sample.feasible),
        key=lambda sample: (sign * sample._objective_for_comparison(), sample.bitstring),
        default=None,
    )


def _sample_selection(
    context: _ProblemContext,
    samples: Sequence[QuantumSample],
    final_counts: Mapping[str, int],
    selection: str,
) -> tuple[QuantumSample | None, QuantumSample | None, QuantumSample | None]:
    """Return the best observed sample, the final circuit's modal sample and the one
    ``selection`` names.

    The best sample is drawn from the accumulated candidate population; the most likely
    sample is the highest count of the final optimized circuit alone (ties go to the
    lexicographically smallest bitstring).
    """

    best = _best_sample(context, samples)
    total = sum(final_counts.values())
    most_likely = None
    if total > 0 and context.optimization_source:
        bitstring = min(final_counts, key=lambda item: (-final_counts[item], item))
        candidate = next(sample for sample in samples if sample.bitstring == bitstring)
        count = final_counts[bitstring]
        most_likely = candidate.model_copy(update={"count": count, "probability": count / total})
    return best, most_likely, best if selection == "best" else most_likely


def _basis_initial_state(circuit: Any, initial_state: Sequence[int] | None, n_qubits: int) -> None:
    if initial_state is None:
        for qubit in range(n_qubits):
            circuit.h(qubit)
        return
    if isinstance(initial_state, (str, bytes)) or not isinstance(initial_state, Sequence):
        raise TypeError("initial_state must be a binary sequence or qpiai_quantum.Circuit")
    values = list(initial_state)
    if len(values) != n_qubits or any(value not in (0, 1, False, True) for value in values):
        raise ValueError("initial_state must be a binary sequence of length num_qubits")
    for qubit, value in enumerate(values):
        if int(value):
            circuit.x(qubit)


def _compose_initial_state(circuit: Any, initial_state: Any, n_qubits: int) -> None:
    circuit_type, _, _, _ = _quantum_types()
    if isinstance(initial_state, circuit_type):
        if initial_state.num_qubits != n_qubits:
            raise ValueError("initial_state circuit has the wrong number of qubits")
        if any(
            getattr(getattr(operation, "operation_type", None), "name", None) == "MEASURE"
            for operation in initial_state.icr.evolve
        ):
            raise ValueError("initial_state circuit cannot contain measurements")
        circuit.compose(initial_state)
        return
    _basis_initial_state(circuit, initial_state, n_qubits)


def _warm_start_probabilities(
    configuration: WarmStart,
    ising: _IsingData,
) -> tuple[list[float], dict[str, Any]]:
    relaxed = configuration.relaxed_solution
    metadata: dict[str, Any]
    if relaxed is None:
        relaxation_constant = 0.0
        if ising.offset:
            try:
                math.fsum(
                    abs(value)
                    for coefficients in (ising.linear, ising.quadratic)
                    for value in coefficients.values()
                )
            except OverflowError:
                relaxation_constant = ising.offset

        def box_energy(spins: np.ndarray) -> float:
            values = [relaxation_constant]
            values.extend(coefficient * spins[index] for index, coefficient in ising.linear.items())
            values.extend(
                coefficient * spins[left] * spins[right]
                for (left, right), coefficient in ising.quadratic.items()
            )
            return finite_fsum(values)

        relaxation = minimize(
            box_energy,
            np.zeros(ising.num_variables, dtype=float),
            method="L-BFGS-B",
            bounds=[(-1.0, 1.0)] * ising.num_variables,
            options={"maxiter": 200},
        )
        if not np.all(np.isfinite(relaxation.x)) or not is_finite_real(relaxation.fun):
            raise RuntimeError("continuous warm-start relaxation returned non-finite values")
        values = [(1.0 + float(value)) / 2.0 for value in relaxation.x]
        metadata = {
            "relaxation_method": "L-BFGS-B box relaxation",
            "relaxation_global": False,
            "relaxation_success": bool(relaxation.success),
            "relaxation_objective": float(relaxation.fun),
            "relaxation_offset": ising.offset - relaxation_constant,
            "relaxation_message": str(relaxation.message),
        }
    elif isinstance(relaxed, Mapping):
        names = ising.variable_names or tuple(range(ising.num_variables))
        if set(relaxed) != set(names):
            raise ValueError("warm-start relaxed_solution mapping must cover every Ising variable")
        values = [relaxed[name] for name in names]
        metadata = {"relaxation_method": "supplied", "relaxation_global": None}
    else:
        values = list(relaxed)
        if len(values) != ising.num_variables:
            raise ValueError("warm-start relaxed_solution has the wrong length")
        metadata = {"relaxation_method": "supplied", "relaxation_global": None}
    if any(not is_finite_real(value) or not 0 <= float(value) <= 1 for value in values):
        raise ValueError("warm-start relaxed_solution values must lie in [0, 1]")
    epsilon = configuration.epsilon
    values = list(map(float, values))
    low = [max(epsilon, min(value, 1.0 - value)) for value in values]
    metadata.update(
        relaxed_solution=values,
        clipped_solution=[rare if value <= 0.5 else 1.0 - rare for value, rare in zip(values, low)],
        clipped_complement=[1.0 - rare if value <= 0.5 else rare for value, rare in zip(values, low)],
    )
    return [rare if value <= 0.5 else -rare for value, rare in zip(values, low)], metadata


def _rotation_angle(*factors: float) -> float:
    normalized = tuple(float(factor) for factor in factors)
    angle = math.prod(normalized)
    if math.isfinite(angle) and (angle != 0.0 or 0.0 in normalized):
        return angle
    exact = math.prod(Fraction.from_float(factor) for factor in normalized)
    try:
        angle = float(exact)
    except OverflowError as exc:
        raise ValueError("quantum rotation angle overflowed") from exc
    if not math.isfinite(angle):
        raise ValueError("quantum rotation angle overflowed")
    if angle == 0.0 and exact:
        raise ValueError("quantum rotation angle underflowed; rescale the problem")
    return angle


def _apply_z_evolution(circuit: Any, ising: _IsingData, gamma: float) -> None:
    for index, coefficient in sorted(ising.linear.items()):
        circuit.rz(index, _rotation_angle(gamma, coefficient, -2.0))
    for (left, right), coefficient in sorted(ising.quadratic.items()):
        circuit.rzz(left, right, _rotation_angle(gamma, coefficient, 2.0))


@dataclass
class _QPURun:
    """Native QpiAI Opt execution of one quantum optimization run on one QPU device.

    Every circuit job of the run references the same registered problem, experiment and
    device. Jobs are recorded in submission order for job identities, QuantumOS identities
    and credits; nothing is resubmitted after a failure.
    """

    client: Any
    device: Any
    problem: QUBOProblem
    experiment_name: str | None
    timeout: float
    problem_id: str | None = None
    experiment_id: str | None = None
    jobs: list[Any] = field(default_factory=list)
    metadata: list[dict[str, Any]] = field(default_factory=list)

    def run(self, circuits: Sequence[Any], shots: int) -> list[dict[str, int]]:
        # OpenQASM 2 requires the decimal point even in scientific notation. The
        # Quantum SDK can omit it when repr() selects an exponent for a rotation.
        programs = [_QASM_EXPONENT.sub(r"\1.0e\2", circuit.to_qasm()) for circuit in circuits]
        for program in programs:
            size = len(program.encode())
            if size > _QPU_MAX_CIRCUIT_BYTES:
                raise ValueError(
                    f"a circuit of this run is {size} bytes of OpenQASM; QPU jobs accept at "
                    f"most {_QPU_MAX_CIRCUIT_BYTES} bytes per circuit"
                )
        counts: list[dict[str, int]] = []
        start = 0
        while start < len(programs):
            stop = start
            batch_bytes = 0
            while (
                stop < len(programs)
                and stop - start < _QPU_MAX_CIRCUITS_PER_JOB
                and batch_bytes + len(programs[stop].encode()) <= _QPU_MAX_JOB_BYTES
            ):
                batch_bytes += len(programs[stop].encode())
                stop += 1
            counts.extend(self._run_job(circuits[start:stop], programs[start:stop], shots))
            start = stop
        return counts

    def _run_job(
        self, circuits: Sequence[Any], programs: Sequence[str], shots: int
    ) -> list[dict[str, int]]:
        from ..opt_solvers.qubo.client import QUBOSolver

        solver = QUBOSolver(client=self.client)
        if self.problem_id is None:
            self.experiment_id = self.client._select_experiment(None, self.experiment_name)
            self.problem_id = solver._create_problem(
                _validated_qubo_problem(self.problem),
                self.client.default_problem_name("QUBO", self.device.device_name),
            ).id
        try:
            submission = self.client._job_acknowledgement(
                self.client._request_object(
                    "POST",
                    "/jobs/opt",
                    json={
                        "problem_id": self.problem_id,
                        "experiment_id": self.experiment_id,
                        "compute_resource_id": self.device.id,
                        "method": "QUBO",
                        "hardware_preference": "qpu",
                        "circuits": [{"qasm": program, "shots": shots} for program in programs],
                    },
                ),
                self.problem_id,
            )
        except APIError as exc:
            if not self.jobs:
                solver._cleanup_rejected_problem(self.problem_id, exc, self.client.timeout)
            self._note(exc)
            raise
        except Exception as exc:
            self._note(
                exc,
                f"the outcome of the job submission is unknown; inspect jobs for "
                f"problem {self.problem_id} before retrying",
            )
            raise
        job_id = submission.job.id
        try:
            job = self.client.wait_for_job(job_id, timeout=self.timeout)
        except Exception as exc:
            self._note(exc, f"the run stopped at QPU job {job_id}")
            raise
        if any(completed.id == job.id for completed in self.jobs):
            error = RuntimeError(f"The platform returned QPU job {job.id} for more than one submission")
            self._note(error)
            raise error
        self.jobs.append(job)
        try:
            return self._decode(job, circuits, shots)
        except Exception as exc:
            self._note(exc, f"could not recover the results of QPU job {job.id}")
            raise

    def _decode(self, job: Any, circuits: Sequence[Any], shots: int) -> list[dict[str, int]]:
        """Return one validated count mapping per circuit from a completed QPU job."""

        if (self.problem_id is not None and job.problem_id is not None
                and not self.client._same_identifier(self.problem_id, job.problem_id)):
            raise RuntimeError(f"QPU job {job.id} reported a different problem from this run")
        if job.compute_resource_id is not None and job.compute_resource_id != self.device.id:
            raise RuntimeError(
                f"QPU job {job.id} ran on compute resource {job.compute_resource_id}, "
                f"not the selected device {self.device.device_name}"
            )
        if job.hardware is not None and job.hardware.lower() != "qpu":
            raise RuntimeError(f"QPU job {job.id} reported {job.hardware!r} hardware")
        response = self.client.extract_result(job)
        entries = response.get("circuits") if isinstance(response, Mapping) else None
        if not isinstance(entries, list) or len(entries) != len(circuits):
            raise RuntimeError(
                f"QPU job {job.id} did not return one result per submitted circuit "
                f"({len(circuits)} circuits)"
            )
        counts = []
        metadata = []
        ordered_qos_ids = job.qos_job_ids if len(job.qos_job_ids) == len(circuits) else None
        for index, (circuit, entry) in enumerate(zip(circuits, entries)):
            if not isinstance(entry, Mapping):
                raise RuntimeError(f"QPU job {job.id} returned a malformed circuit result")
            try:
                circuit_counts = _validate_counts(entry.get("counts"), circuit.num_qubits)
            except RuntimeError as exc:
                raise RuntimeError(f"QPU job {job.id}: {exc}") from None
            # Other totals mean a partial or altered run, not the sampling that was requested.
            reported_shots = entry.get("shots", shots)
            if type(reported_shots) is not int or reported_shots != shots or sum(circuit_counts.values()) != shots:
                raise RuntimeError(
                    f"QPU job {job.id} returned a circuit result whose sample counts do not "
                    f"total the {shots} shots requested"
                )
            if "qos_job_id" in entry:
                qos_job_id = entry["qos_job_id"]
                if not isinstance(qos_job_id, str) or not qos_job_id.strip():
                    raise RuntimeError(f"QPU job {job.id} returned an invalid QuantumOS job ID")
                if job.qos_job_ids and qos_job_id not in job.qos_job_ids:
                    raise RuntimeError(f"QPU job {job.id} returned a result for an unrelated QuantumOS job")
                if ordered_qos_ids is not None and qos_job_id != ordered_qos_ids[index]:
                    raise RuntimeError(
                        f"QPU job {job.id} returned the result for circuit {index + 1} out of order"
                    )
            if "run_seconds" in entry and (not is_finite_real(entry["run_seconds"]) or entry["run_seconds"] < 0):
                raise RuntimeError(f"QPU job {job.id} returned an invalid circuit runtime")
            counts.append(circuit_counts)
            metadata.append(
                {
                    "job_id": job.id,
                    **{
                        name: _json_safe(entry[name])
                        for name in ("qos_job_id", "shots", "run_seconds")
                        if name in entry
                    },
                }
            )
        self.metadata.extend(metadata)
        return counts

    def _note(self, error: BaseException, detail: str | None = None) -> None:
        completed = ", ".join(job.id for job in self.jobs) or "none"
        note = f"QPU run on problem {self.problem_id}; completed jobs: {completed}"
        _add_exception_note(error, f"{note}; {detail}" if detail else note)

    def execution(self) -> dict[str, Any]:
        """Execution metadata of the completed run, taken from its platform job records."""

        credits = [job.credits_used for job in self.jobs]
        labels = {job.hardware_label for job in self.jobs}
        allocations = {job.allocation for job in self.jobs}
        hardware = {job.hardware.lower() if job.hardware else None for job in self.jobs}
        return {
            "problem_id": self.problem_id,
            "hardware": hardware.pop() if len(hardware) == 1 else None,
            "tier": None,
            "hardware_label": labels.pop() if len(labels) == 1 else None,
            "allocation": allocations.pop() if len(allocations) == 1 else None,
            "credits_used": (
                sum(credits) if credits and all(value is not None for value in credits) else None
            ),
        }


_QPU_RUN: ContextVar[_QPURun | None] = ContextVar("qpiai_opt_qpu_run", default=None)


def _run_circuits(circuits: Sequence[Any], execution: QuantumRun, mode: str) -> list[Any]:
    """Execute mutually independent circuits; a QPU run batches them into shared jobs."""

    qpu_run = _QPU_RUN.get()
    if mode == "platform" and qpu_run is not None:
        return [SimpleNamespace(counts=counts) for counts in qpu_run.run(circuits, execution.shots)]
    return [_run_circuit(circuit, execution, mode) for circuit in circuits]


def _run_circuit(circuit: Any, execution: QuantumRun, mode: str):
    _, _, _, simulator_type = _quantum_types()
    qpu_run = _QPU_RUN.get()
    if mode == "platform" and qpu_run is not None:
        return SimpleNamespace(counts=qpu_run.run([circuit], execution.shots)[0])
    if mode == "local":
        return simulator_type().run(
            circuit,
            shots=execution.shots,
            seed=execution.seed,
            name=execution.experiment_name,
        )
    if mode == "platform":
        kwargs: dict[str, Any] = {
            "shots": execution.shots,
            "device_name": execution.device_name,
            "experiment_name": _execution_experiment_name(execution),
        }
        if execution.timeout is not None:
            kwargs["timeout"] = execution.timeout
        return circuit.run(**kwargs)
    raise ValueError("mode must be 'local' or 'platform' for gate-based optimization algorithms")


def _execution_backend(execution: QuantumRun, mode: str) -> str:
    if mode == "local":
        return _LOCAL_EXECUTION_BACKEND
    if mode == "platform":
        return execution.device_name
    raise ValueError("mode must be 'local' or 'platform' for gate-based optimization algorithms")


def _execution_experiment_name(execution: QuantumRun) -> str:
    return execution.experiment_name or _DEFAULT_EXPERIMENT_NAME


def _raw_execution_metadata(raw: Any) -> tuple[str | None, dict[str, Any] | None]:
    job_id = getattr(raw, "job_id", None)
    if job_id is not None:
        job_id = str(job_id)
    metadata = None
    for name in ("job_metadata", "qpu_metadata", "metadata"):
        candidate = getattr(raw, name, None)
        if isinstance(candidate, Mapping):
            metadata = _json_safe(dict(candidate))
            break
        if hasattr(candidate, "model_dump"):
            metadata = _json_safe(candidate.model_dump())
            break
    return job_id, metadata


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "isoformat"):
        try:
            return value.isoformat()
        except (TypeError, ValueError):
            pass
    return str(value)


def _circuit_info(circuit: Any) -> LogicalCircuitInfo:
    listing = circuit.list_gates()
    gate_counts = listing.get("gate_counts", listing)
    return LogicalCircuitInfo(
        depth=int(circuit.depth()),
        size=int(circuit.size()),
        gate_counts={str(name): int(count) for name, count in gate_counts.items()},
        num_qubits=int(circuit.num_qubits),
    )


def _optimize(
    objective: Callable[[np.ndarray], float],
    initial_point: np.ndarray,
    optimizer: str | Callable,
    max_iterations: int,
    *,
    seed: int | None,
) -> tuple[np.ndarray, float, dict[str, Any]]:
    custom_optimizer = callable(optimizer)
    if custom_optimizer:
        result = optimizer(objective, initial_point.copy(), max_iterations)
        if not isinstance(result, Sequence) or len(result) not in {2, 3}:
            raise ValueError(
                "custom optimizer must return (parameters, value) or (parameters, value, info)"
            )
        try:
            raw_parameters = list(result[0])
        except TypeError:
            raise ValueError("custom optimizer parameters must be a finite real sequence") from None
        if len(raw_parameters) != len(initial_point) or any(
            not is_finite_real(item) for item in raw_parameters
        ):
            raise ValueError("custom optimizer parameters must match the finite initial vector")
        parameters = np.asarray([float(item) for item in raw_parameters], dtype=float)
        value = result[1]
        info = {} if len(result) == 2 else result[2]
        if not isinstance(info, Mapping):
            raise ValueError("custom optimizer info must be a mapping")
        info = dict(info)
        info.setdefault("history", [])
        info.setdefault("param_history", [])
        info.setdefault("nfev", None)
        info.setdefault("nit", None)
    else:
        from qpiai_quantum.algorithms.utils.optimizers import (
            cobyla_optimize,
            nelder_mead_optimize,
            powell_optimize,
            spsa_optimize,
        )

        normalized = optimizer.lower().replace("-", "_")
        functions = {
            "cobyla": cobyla_optimize,
            "nelder_mead": nelder_mead_optimize,
            "powell": powell_optimize,
            "spsa": spsa_optimize,
        }
        if normalized not in functions:
            raise ValueError(
                "optimizer must be 'cobyla', 'spsa', 'nelder_mead', 'powell', or callable"
            )
        parameters, value, info = functions[normalized](
            objective=objective,
            initial_point=initial_point.copy(),
            maxiter=max_iterations,
            **({"seed": seed} if normalized == "spsa" else {}),
        )
        parameters = np.asarray(parameters, dtype=float)
        info = dict(info)
    if (
        parameters.ndim != 1
        or len(parameters) != len(initial_point)
        or not np.all(np.isfinite(parameters))
    ):
        raise RuntimeError("optimizer returned an invalid parameter vector")
    if not is_finite_real(value):
        raise RuntimeError("optimizer returned a non-finite objective")
    error = ValueError if custom_optimizer else RuntimeError
    for name in ("nfev", "nit"):
        count = info.get(name)
        if count is not None and (
            isinstance(count, bool) or not isinstance(count, numbers.Integral) or count < 0
        ):
            raise error(f"optimizer returned an invalid {name} count")
    history = info.get("history", [])
    if not isinstance(history, (list, tuple)) or any(not is_finite_real(item) for item in history):
        raise error("optimizer returned an invalid objective history")
    parameter_history = info.get("param_history", [])
    if not isinstance(parameter_history, (list, tuple)):
        raise error("optimizer returned an invalid parameter history")
    normalized_history = []
    for historical_parameters in parameter_history:
        if isinstance(historical_parameters, (str, bytes, Mapping)):
            raise error("optimizer returned an invalid parameter history")
        try:
            historical_parameters = list(historical_parameters)
        except TypeError:
            raise error("optimizer returned an invalid parameter history") from None
        if len(historical_parameters) != len(initial_point) or any(
            not is_finite_real(item) for item in historical_parameters
        ):
            raise error("optimizer returned an invalid parameter history")
        normalized_history.append([float(item) for item in historical_parameters])
    info["history"] = [float(item) for item in history]
    info["param_history"] = normalized_history
    return parameters, float(value), info


PauliString = tuple[tuple[int, str], ...]
PauliOperator = tuple[PauliString, ...]


def _apply_pauli_evolution(circuit: Any, pauli: PauliString, angle: float) -> None:
    if not pauli:
        return
    qubits = [qubit for qubit, _ in pauli]
    for qubit, operator in pauli:
        if operator == "X":
            circuit.h(qubit)
        elif operator == "Y":
            circuit.sdg(qubit)
            circuit.h(qubit)
        elif operator != "Z":
            raise ValueError(f"unsupported Pauli operator {operator!r}")
    target = qubits[-1]
    for qubit in qubits[:-1]:
        circuit.cx(qubit, target)
    circuit.rz(target, _rotation_angle(angle, 2.0))
    for qubit in reversed(qubits[:-1]):
        circuit.cx(qubit, target)
    for qubit, operator in reversed(pauli):
        if operator == "X":
            circuit.h(qubit)
        elif operator == "Y":
            circuit.h(qubit)
            circuit.s(qubit)


def _apply_operator_evolution(circuit: Any, operator: PauliOperator, angle: float) -> None:
    for pauli in operator:
        _apply_pauli_evolution(circuit, pauli, angle)


_PAULI_PRODUCT = {
    ("I", "I"): (1, "I"),
    ("I", "X"): (1, "X"),
    ("I", "Y"): (1, "Y"),
    ("I", "Z"): (1, "Z"),
    ("X", "I"): (1, "X"),
    ("Y", "I"): (1, "Y"),
    ("Z", "I"): (1, "Z"),
    ("X", "X"): (1, "I"),
    ("Y", "Y"): (1, "I"),
    ("Z", "Z"): (1, "I"),
    ("X", "Y"): (1j, "Z"),
    ("Y", "X"): (-1j, "Z"),
    ("Y", "Z"): (1j, "X"),
    ("Z", "Y"): (-1j, "X"),
    ("Z", "X"): (1j, "Y"),
    ("X", "Z"): (-1j, "Y"),
}


def _pauli_product(left: PauliString, right: PauliString) -> tuple[complex, PauliString]:
    left_map = dict(left)
    right_map = dict(right)
    phase = 1 + 0j
    product = []
    for qubit in sorted(set(left_map) | set(right_map)):
        factor, pauli = _PAULI_PRODUCT[(left_map.get(qubit, "I"), right_map.get(qubit, "I"))]
        phase *= factor
        if pauli != "I":
            product.append((qubit, pauli))
    return phase, tuple(product)


def _commutator_gradient_terms(
    hamiltonian_terms: Sequence[tuple[list[tuple[int, str]], float]],
    operator: PauliOperator,
) -> list[tuple[list[tuple[int, str]], float]]:
    contributions = []
    for hamiltonian_pauli, coefficient in hamiltonian_terms:
        hamiltonian_pauli = tuple(hamiltonian_pauli)
        for mixer_pauli in operator:
            forward_phase, product = _pauli_product(hamiltonian_pauli, mixer_pauli)
            reverse_phase, _ = _pauli_product(mixer_pauli, hamiltonian_pauli)
            gradient_coefficient = -1j * coefficient * (forward_phase - reverse_phase)
            if abs(gradient_coefficient.imag) > 1e-12:
                raise RuntimeError("internal Pauli commutator produced a non-Hermitian gradient")
            if gradient_coefficient.real:
                contributions.append((product, float(gradient_coefficient.real)))
    try:
        aggregated = fsum_by_key(contributions)
    except OverflowError as exc:
        raise ValueError("ADAPT-QAOA gradient coefficient aggregation overflowed") from exc
    return [
        (list(pauli), coefficient)
        for pauli, coefficient in sorted(aggregated.items())
        if coefficient != 0.0
    ]


def _statevector_expectation(
    statevector: Sequence[complex],
    terms: Sequence[tuple[list[tuple[int, str]], float]],
) -> float:
    try:
        state = np.asarray(statevector, dtype=complex).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise RuntimeError("simulator returned an invalid statevector") from exc
    if state.size == 0 or state.size & (state.size - 1):
        raise RuntimeError("simulator returned an invalid statevector")
    if not np.all(np.isfinite(state.real)) or not np.all(np.isfinite(state.imag)):
        raise RuntimeError("simulator returned a non-finite statevector")
    norm = float(np.vdot(state, state).real)
    if not math.isclose(norm, 1.0, rel_tol=1e-10, abs_tol=1e-12):
        raise RuntimeError("simulator returned a non-normalized statevector")
    n_qubits = int(math.log2(state.size))
    contributions = []
    for operators, coefficient in terms:
        if all(pauli == "I" for _, pauli in operators):
            contributions.append((coefficient, 1.0))
            continue
        evolved = state.copy()
        for qubit, pauli in operators:
            shape = (2 ** (n_qubits - qubit - 1), 2, 2**qubit)
            tensor = evolved.reshape(shape)
            if pauli == "X":
                tensor = tensor[:, [1, 0], :]
            elif pauli == "Y":
                rotated = np.empty_like(tensor)
                rotated[:, 0, :] = -1j * tensor[:, 1, :]
                rotated[:, 1, :] = 1j * tensor[:, 0, :]
                tensor = rotated
            elif pauli == "Z":
                tensor[:, 1, :] *= -1
            evolved = tensor.reshape(-1)
        expectation = float(np.vdot(state, evolved).real) / norm
        contributions.append((coefficient, min(1.0, max(-1.0, expectation))))
    return finite_sum_products(contributions)


def _group_pauli_terms(
    terms: Sequence[tuple[list[tuple[int, str]], float]],
) -> list[tuple[dict[int, str], list[tuple[list[tuple[int, str]], float]]]]:
    groups = []
    for operators, coefficient in terms:
        if not operators:
            groups.append(({}, [(operators, coefficient)]))
            continue
        for basis, group_terms in groups:
            if basis and all(
                qubit not in basis or basis[qubit] == pauli for qubit, pauli in operators
            ):
                basis.update(operators)
                group_terms.append((operators, coefficient))
                break
        else:
            groups.append((dict(operators), [(operators, coefficient)]))
    return groups


def _measured_pauli_values(counts: Mapping[str, int], masks: set[int]) -> dict[int, float]:
    total = sum(counts.values())
    samples = [(int(bits, 2), count) for bits, count in counts.items()]
    values = {}
    for mask in masks:
        odd = sum(count for bits, count in samples if (bits & mask).bit_count() % 2)
        values[mask] = (total - 2 * odd) / total
    return values


def _measure_pauli_terms(
    circuit_builder: Callable[[], Any],
    term_sets: Sequence[Sequence[tuple[list[tuple[int, str]], float]]],
    execution: QuantumRun,
    mode: str,
    n_qubits: int,
) -> tuple[list[float], list[str], list[dict[str, Any]]]:
    """Estimate each Pauli sum on the same prepared state.

    Every basis circuit depends only on that state, so all of them run as one independent
    batch.
    """

    if mode == "local":
        raw = _run_circuit(circuit_builder(), execution, mode)
        statevector = getattr(raw, "statevector", None)
        if statevector is None:
            raise RuntimeError("local simulator did not return a statevector")
        return (
            [_statevector_expectation(statevector, terms) if terms else 0.0 for terms in term_sets],
            [],
            [],
        )
    circuits = []
    plans = []
    circuit_by_rotations = {}
    masks_by_circuit: list[set[int]] = []
    for terms in term_sets:
        plan = []
        for basis, group_terms in _group_pauli_terms(terms):
            if not basis:
                plan.extend((None, 0, coefficient) for _, coefficient in group_terms)
                continue
            # Unrotated qubits are already measured in Z. All sums can share the
            # measurements of a given basis on the same prepared state.
            rotations = tuple(sorted((qubit, pauli) for qubit, pauli in basis.items() if pauli != "Z"))
            index = circuit_by_rotations.get(rotations)
            if index is None:
                circuit = circuit_builder()
                for qubit, pauli in rotations:
                    if pauli == "Y":
                        circuit.sdg(qubit)
                    circuit.h(qubit)
                circuit.measure_all()
                index = len(circuits)
                circuit_by_rotations[rotations] = index
                circuits.append(circuit)
                masks_by_circuit.append(set())
            for operators, coefficient in group_terms:
                mask = sum(1 << qubit for qubit, _ in operators)
                masks_by_circuit[index].add(mask)
                plan.append((index, mask, coefficient))
        plans.append(plan)
    raws = _run_circuits(circuits, execution, mode)
    job_ids = []
    qpu_metadata = []
    measurements = []
    for raw, masks in zip(raws, masks_by_circuit, strict=True):
        counts = _validate_counts(dict(raw.counts or {}), n_qubits)
        measurements.append(_measured_pauli_values(counts, masks))
        job_id, metadata = _raw_execution_metadata(raw)
        if job_id:
            job_ids.append(job_id)
        if metadata:
            qpu_metadata.append(metadata)
    values = []
    for plan in plans:
        contributions = (
            (coefficient, 1.0 if index is None else measurements[index][mask])
            for index, mask, coefficient in plan
        )
        values.append(finite_sum_products(contributions))
    return values, job_ids, qpu_metadata


__all__ = [
    "PauliOperator",
    "PauliString",
    "_aggregate_counts",
    "_apply_operator_evolution",
    "_apply_z_evolution",
    "_basis_initial_state",
    "_bit_to_spin",
    "_circuit_info",
    "_commutator_gradient_terms",
    "_compose_initial_state",
    "_is_qubit_hamiltonian",
    "_measure_pauli_terms",
    "_n_qubits",
    "_optimization_coordinates",
    "_optimize",
    "_pauli_terms",
    "_problem_context",
    "_quantum_types",
    "_qubo_to_ising",
    "_raw_execution_metadata",
    "_rotation_angle",
    "_run_circuit",
    "_samples_and_best",
    "_spin_to_bitstring",
    "_terms",
    "_validate_counts",
    "_warm_start_probabilities",
    "convert_from_qubit_hamiltonian",
    "convert_to_qubit_hamiltonian",
]
