"""Public orchestration helpers for gate-based optimization."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

import numpy as np

from ..opt_modeller.converters import ising_to_qubo
from ..opt_solvers.exceptions import CapabilityError
from ..opt_solvers.qubo.models import QUBOProblem
from ..opt_solvers.result_base import _validated_result_update
from ._shared import (
    _QPU_MAX_SHOTS,
    _QPU_RUN,
    _circuit_info,
    _is_qubit_hamiltonian,
    _pauli_terms,
    _problem_context,
    _QPURun,
    _quantum_types,
)
from .algorithms import ADAPTQAOA, QAOA, VQE, RecursiveQAOA, SamplingVQE
from .types import (
    CVaR,
    QuantumDiagnostics,
    QuantumResult,
    QuantumRun,
    QuantumSample,
    QuantumSolveInfo,
    WarmStart,
    XYMixer,
)


def build_circuit(
    problem: Any,
    *,
    algorithm: Any,
    parameters: Sequence[float] | None = None,
    measurements: bool = False,
):
    """Build an inspectable logical circuit without executing it."""

    if isinstance(algorithm, (ADAPTQAOA, RecursiveQAOA)):
        raise ValueError(
            f"{type(algorithm).__name__} has no static circuit before its adaptive run completes"
        )
    if not isinstance(algorithm, (QAOA, VQE, SamplingVQE)):
        raise TypeError("algorithm must be QAOA, VQE, or SamplingVQE")
    if not isinstance(measurements, bool):
        raise TypeError("measurements must be a boolean")
    if parameters is None:
        parameters = algorithm.initial_point
    if parameters is None:
        raise ValueError(
            "parameters are required because qpiai_quantum circuits use numeric angles"
        )
    return algorithm.build_circuit(problem, parameters, measurements=measurements)


def _vqe_report(problem: Any, algorithm: VQE) -> dict[str, Any]:
    hamiltonian, terms, n_qubits, _ = algorithm._input(problem)
    diagonal = not any(pauli in {"X", "Y"} for operators, _ in terms for _, pauli in operators)
    if isinstance(algorithm, SamplingVQE) and not diagonal:
        raise ValueError("SamplingVQE requires a diagonal computational-basis Hamiltonian")
    solver = algorithm._solver(hamiltonian, n_qubits)
    ansatz = algorithm._ansatz_template(solver, n_qubits)
    parameter_count = solver._parameter_count(ansatz)
    if algorithm.initial_point is not None and len(algorithm.initial_point) != parameter_count:
        raise ValueError(
            f"initial_point must contain exactly {parameter_count} finite real numbers"
        )
    circuit = solver._build_circuit(
        ansatz,
        np.zeros(parameter_count, dtype=float),
        measure=False,
    )
    return {
        "algorithm": type(algorithm).__name__,
        "compatible": True,
        "qubits": n_qubits,
        "hamiltonian_terms": len(terms),
        "linear_terms": sum(len(operators) == 1 for operators, _ in terms),
        "quadratic_terms": sum(len(operators) == 2 for operators, _ in terms),
        "max_locality": max((len(operators) for operators, _ in terms), default=0),
        "diagonal": diagonal,
        "parameter_count": parameter_count,
        "ansatz": algorithm.ansatz if isinstance(algorithm.ansatz, str) else "custom",
        "optimizer": algorithm.optimizer.lower().replace("-", "_"),
        "logical_circuit": _circuit_info(circuit).model_dump(mode="json"),
        **(
            {
                "aggregation": (
                    algorithm.aggregation.alpha if algorithm.aggregation else "expectation"
                )
            }
            if isinstance(algorithm, SamplingVQE)
            else {}
        ),
    }


def algorithm_report(problem: Any, algorithm: Any) -> dict[str, Any]:
    """Return deterministic pre-execution quantum structure and compatibility."""

    if isinstance(algorithm, RecursiveQAOA):
        context = _problem_context(problem)
        if not context.optimization_source:
            raise ValueError("RecursiveQAOA requires explicit optimization QUBO or Ising input")
        if context.ising.num_variables < 1:
            raise ValueError("RecursiveQAOA requires at least one qubit")
        return {
            "algorithm": "RecursiveQAOA",
            "compatible": True,
            "qubits": context.ising.num_variables,
            "hamiltonian_terms": len(_pauli_terms(context.ising)),
            "linear_terms": len(context.ising.linear),
            "quadratic_terms": len(context.ising.quadratic),
            "max_locality": 2 if context.ising.quadratic else 1 if context.ising.linear else 0,
            "diagonal": True,
            "min_variables": algorithm.min_variables,
            "eliminations_per_step": algorithm.eliminations_per_step,
            "inner_qaoa": algorithm_report(problem, algorithm.qaoa),
            "logical_circuit": None,
        }
    if isinstance(algorithm, ADAPTQAOA):
        context = _problem_context(problem)
        if context.ising.num_variables < 1:
            raise ValueError("ADAPTQAOA requires at least one qubit")
        pool = algorithm._pool(context.ising.num_variables)
        return {
            "algorithm": "ADAPTQAOA",
            "compatible": True,
            "qubits": context.ising.num_variables,
            "hamiltonian_terms": len(_pauli_terms(context.ising)),
            "linear_terms": len(context.ising.linear),
            "quadratic_terms": len(context.ising.quadratic),
            "max_locality": 2 if context.ising.quadratic else 1 if context.ising.linear else 0,
            "diagonal": True,
            "operator_pool": algorithm.operator_pool
            if isinstance(algorithm.operator_pool, str)
            else "custom",
            "operator_pool_size": len(pool),
            "max_layers": algorithm.max_layers,
            "gradient_tolerance": algorithm.gradient_tolerance,
            "selection_gamma": algorithm.selection_gamma,
            "logical_circuit": None,
        }
    if isinstance(algorithm, QAOA):
        context = _problem_context(problem)
        ising = context.ising
        if ising.num_variables < 1:
            raise ValueError("QAOA requires at least one qubit")
        parameter_count = algorithm.parameter_count(ising)
        if algorithm.initial_point is not None and len(algorithm.initial_point) != parameter_count:
            raise ValueError(
                f"initial_point must contain exactly {parameter_count} finite real numbers"
            )
        if algorithm.warm_start is not None:
            relaxed = algorithm.warm_start.relaxed_solution
            if isinstance(relaxed, Mapping):
                names = ising.variable_names or tuple(range(ising.num_variables))
                if set(relaxed) != set(names):
                    raise ValueError(
                        "warm-start relaxed_solution mapping must cover every Ising variable"
                    )
            elif relaxed is not None and len(relaxed) != ising.num_variables:
                raise ValueError("warm-start relaxed_solution has the wrong length")
        if isinstance(algorithm.mixer, XYMixer) and any(
            qubit >= ising.num_variables for edge in algorithm.mixer.edges() for qubit in edge
        ):
            raise ValueError("XYMixer references a qubit outside the problem register")
        if algorithm.initial_state is not None:
            circuit_type, _, _, _ = _quantum_types()
            if isinstance(algorithm.initial_state, circuit_type):
                if algorithm.initial_state.num_qubits != ising.num_variables:
                    raise ValueError("initial_state circuit has the wrong number of qubits")
                if any(
                    getattr(getattr(operation, "operation_type", None), "name", None) == "MEASURE"
                    for operation in algorithm.initial_state.icr.evolve
                ):
                    raise ValueError("initial_state circuit cannot contain measurements")
            elif isinstance(algorithm.initial_state, (str, bytes)) or not isinstance(algorithm.initial_state, Sequence):
                raise TypeError("initial_state must be a binary sequence or qpiai_quantum.Circuit")
            elif len(algorithm.initial_state) != ising.num_variables:
                raise ValueError("initial_state must be a binary sequence of length num_qubits")
        report = {
            "algorithm": "QAOA",
            "compatible": True,
            "qubits": ising.num_variables,
            "hamiltonian_terms": len(_pauli_terms(ising)),
            "linear_terms": len(ising.linear),
            "quadratic_terms": len(ising.quadratic),
            "max_locality": 2 if ising.quadratic else 1 if ising.linear else 0,
            "diagonal": True,
            "parameter_count": parameter_count,
            "reps": algorithm.reps,
            "parameterization": algorithm.parameterization,
            "mixer": (
                "warm_start"
                if algorithm.warm_start is not None
                else "xy"
                if isinstance(algorithm.mixer, XYMixer)
                else "custom"
                if callable(algorithm.mixer)
                else "x"
            ),
            "aggregation": algorithm.aggregation.alpha if algorithm.aggregation else "expectation",
            "warm_start": algorithm.warm_start.epsilon if algorithm.warm_start else None,
            "initial_state": algorithm.initial_state is not None
            or algorithm.warm_start is not None,
        }
        if callable(algorithm.mixer) and not isinstance(algorithm.mixer, XYMixer):
            report["logical_circuit"] = None
        else:
            circuit_algorithm = algorithm
            if algorithm.warm_start is not None:
                circuit_algorithm = replace(
                    algorithm,
                    warm_start=WarmStart(
                        epsilon=algorithm.warm_start.epsilon,
                        relaxed_solution=[0.5] * ising.num_variables,
                    ),
                )
            circuit = circuit_algorithm.build_circuit(
                problem,
                np.zeros(parameter_count, dtype=float),
                measurements=False,
            )
            report["logical_circuit"] = _circuit_info(circuit).model_dump(mode="json")
        return report
    if isinstance(algorithm, (VQE, SamplingVQE)):
        return _vqe_report(problem, algorithm)
    raise TypeError("unsupported quantum algorithm")


def _qpu_problem(problem: Any) -> QUBOProblem:
    """Return the QUBO a QPU run is recorded against: the source QUBO, or the exact QUBO
    of an Ising model or of a Z/ZZ Hamiltonian, with variable i on qubit i."""

    from ..opt_solvers.routing import classify

    problem_class = classify(problem)
    if problem_class not in {"QUBO", "ISING", "QUBIT_HAMILTONIAN"}:
        raise CapabilityError(
            problem_class,
            requested_mode="platform",
            available_providers={"qpiai-opt-qpu": ("QUBO", "ISING", "Z and ZZ Hamiltonians")},
            reason="QpiAI Platform records QPU jobs against a QUBO; this problem class has no direct QPU route",
        )
    try:
        context = _problem_context(problem)
    except ValueError as exc:
        if not _is_qubit_hamiltonian(problem):
            raise
        raise CapabilityError(
            "QUBIT_HAMILTONIAN",
            requested_mode="platform",
            available_providers={"qpiai-opt-qpu": ("QUBO", "ISING", "Z and ZZ Hamiltonians")},
            reason=(
                "QpiAI Platform records every QPU job against a QUBO, and this Hamiltonian "
                f"has no exact QUBO form ({exc})"
            ),
        ) from exc
    if isinstance(context.problem, QUBOProblem):
        qubo = context.problem
    else:
        ising = context.ising
        converted = ising_to_qubo(
            ising.linear,
            ising.quadratic,
            constant=ising.offset,
            matrix_format="upper",
            num_variables=ising.num_variables,
            variable_names=ising.variable_names or None,
        )
        qubo = QUBOProblem(
            num_variables=ising.num_variables,
            qubo_dict=converted.qubo,
            matrix_format="upper",
            offset=converted.offset,
            variable_names=ising.variable_names or None,
            sense="MIN",
        )
    if not qubo.qubo_dict:
        raise ValueError(
            "QpiAI Platform requires at least one nonzero QUBO coefficient; "
            "solve zero-energy problems locally"
        )
    return qubo


def _qpu_device(client: Any, device_name: str) -> Any:
    devices = client.list_solvers(hardware="qpu")
    wanted = device_name.casefold()
    matches = [
        device
        for device in devices
        if wanted in {(device.device_name or "").casefold(), (device.backend_name or "").casefold()}
    ]
    if not matches:
        available = ", ".join(
            sorted(device.device_name or device.backend_name for device in devices)
        )
        raise ValueError(
            f"{device_name!r} is not a QPU device on QpiAI Platform "
            f"(in service now: {available or 'none'}). Simulators run without hardware='qpu', "
            "with mode='platform' and QpiAIQuantumAuth.login(...)"
        )
    if len(matches) > 1:
        raise ValueError(
            f"{device_name!r} names several QPU devices; use the exact device_name from "
            "client.list_solvers(hardware='qpu')"
        )
    return matches[0]


def run_algorithm(
    problem: Any,
    algorithm: Any,
    *,
    mode: str,
    execution: QuantumRun | None,
    client: Any = None,
    hardware: str | None = None,
    tier: str | None = None,
) -> QuantumResult:
    """Execute one supported quantum algorithm through the canonical solve route."""

    if mode == "auto":
        raise ValueError(
            "mode='auto' is not supported for gate-based optimization algorithms; choose 'local' or 'platform'"
        )
    if not isinstance(algorithm, (QAOA, VQE, SamplingVQE, RecursiveQAOA, ADAPTQAOA)):
        raise TypeError("algorithm must be QAOA, VQE, SamplingVQE, RecursiveQAOA, or ADAPTQAOA")
    if hardware is not None:
        if not isinstance(hardware, str):
            raise TypeError("hardware must be 'qpu' or 'auto' for gate-based optimization")
        hardware = hardware.strip().lower()
        if hardware in {"cpu", "gpu"}:
            raise ValueError(
                f"hardware={hardware!r} selects a classical solver; quantum algorithms run on "
                "hardware='qpu' or on a simulator"
            )
        if hardware not in {"qpu", "auto"}:
            raise ValueError(
                f"hardware must be 'qpu' or 'auto' for gate-based optimization, not {hardware!r}"
            )
    if tier is not None and not (isinstance(tier, str) and tier.strip().lower() == "auto"):
        raise ValueError(
            "tier= selects a classical solver tier; QPU and simulator runs have no tier"
        )
    if hardware != "qpu":
        if client is not None:
            raise ValueError(
                "client= authenticates QpiAI Opt for hardware='qpu'; simulators authenticate "
                "with QpiAIQuantumAuth.login(...)"
            )
        return algorithm.run(problem, execution=execution, mode=mode)

    from ..opt_solvers.client import Client

    if mode != "platform":
        raise ValueError("hardware='qpu' runs on QpiAI Platform; add mode='platform'")
    if client is None:
        raise ValueError("hardware='qpu' runs on QpiAI Opt and needs client=Client(api_key=...)")
    if not isinstance(client, Client):
        raise TypeError("client must be a qpiai_opt Client")
    if execution is None:
        execution = QuantumRun()
    elif not isinstance(execution, QuantumRun):
        raise TypeError("execution must be QuantumRun")
    else:
        execution = QuantumRun.model_validate(execution)
    if execution.device_name is None:
        raise ValueError(
            "hardware='qpu' needs the device named explicitly, for example "
            "QuantumRun(device_name='qpiai-indus-1'); client.list_solvers(hardware='qpu') "
            "lists the devices"
        )
    if execution.seed is not None:
        raise ValueError("QuantumRun.seed applies only to local execution")
    if execution.shots > _QPU_MAX_SHOTS:
        raise ValueError(f"QPU jobs accept at most {_QPU_MAX_SHOTS} shots per circuit")
    timeout = 5400.0 if execution.timeout is None else Client.validate_timeout(execution.timeout, "timeout")
    qubo = _qpu_problem(problem)
    device = _qpu_device(client, execution.device_name)
    execution = execution.model_copy(
        update={"device_name": device.device_name or device.backend_name}
    )
    run = _QPURun(
        client=client,
        device=device,
        problem=qubo,
        experiment_name=execution.experiment_name,
        timeout=timeout,
    )
    scope = _QPU_RUN.set(run)
    try:
        result = algorithm.run(problem, execution=execution, mode="platform")
    finally:
        _QPU_RUN.reset(scope)
    try:
        quantum = result.quantum.model_dump()
        quantum.update(
            job_ids=[job.id for job in run.jobs],
            qos_job_ids=[qos_job_id for job in run.jobs for qos_job_id in job.qos_job_ids],
            qpu_metadata=run.metadata,
        )
        return _validated_result_update(result, quantum=quantum, **run.execution())
    except (TypeError, ValueError) as exc:
        run._note(exc, "could not validate the completed quantum result")
        raise


__all__ = [
    "ADAPTQAOA",
    "CVaR",
    "QAOA",
    "QuantumDiagnostics",
    "QuantumResult",
    "QuantumRun",
    "QuantumSample",
    "QuantumSolveInfo",
    "RecursiveQAOA",
    "SamplingVQE",
    "VQE",
    "WarmStart",
    "XYMixer",
    "build_circuit",
]
