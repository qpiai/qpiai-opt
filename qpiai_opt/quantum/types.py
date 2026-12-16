"""Validated public configuration and result types for gate-based optimization."""

from __future__ import annotations

import itertools
import math
import numbers
import re
from collections.abc import Mapping, Sequence
from fractions import Fraction
from types import MappingProxyType
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    WithJsonSchema,
    field_serializer,
    field_validator,
    model_validator,
)
from typing_extensions import TypeAliasType

from .._numeric import is_finite_real
from .._validation import _STRIP_WHITESPACE, _padded_token
from ..opt_solvers.result_base import SolveInfo, TimedSolveResult

_JsonValue = TypeAliasType(
    "_JsonValue",
    None | bool | int | float | str | list["_JsonValue"] | dict[str, "_JsonValue"],
)


class _FrozenMapping(Mapping):
    __slots__ = ("_data",)

    def __init__(self, value: Mapping):
        object.__setattr__(self, "_data", MappingProxyType(dict(value)))

    def __setattr__(self, name, value):
        raise TypeError("frozen mapping does not support item assignment")

    def __delattr__(self, name):
        raise TypeError("frozen mapping does not support item deletion")

    def __getitem__(self, key):
        return self._data[key]

    def __iter__(self):
        return iter(self._data)

    def __len__(self):
        return len(self._data)

    def __eq__(self, other):
        return isinstance(other, Mapping) and dict(self) == dict(other)

    def __repr__(self):
        return repr(self._data)

    def __reduce__(self):
        return type(self), (dict(self),)


def _normalize_json_value(value: Any, containers: set[int] | None = None) -> _JsonValue:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("metadata numbers must be finite")
        return value
    if not isinstance(value, (Mapping, list, tuple)):
        raise ValueError("metadata must contain only JSON-compatible values")
    containers = set() if containers is None else containers
    identity = id(value)
    if identity in containers:
        raise ValueError("metadata cannot contain circular containers")
    containers.add(identity)
    try:
        if isinstance(value, Mapping):
            if any(not isinstance(key, str) for key in value):
                raise ValueError("metadata object keys must be strings")
            return {key: _normalize_json_value(item, containers) for key, item in value.items()}
        return [_normalize_json_value(item, containers) for item in value]
    finally:
        containers.remove(identity)


_NonblankText = Annotated[str, Field(pattern="[^" + _STRIP_WHITESPACE[1:])]


class QuantumRun(BaseModel):
    """Execution settings shared by all gate-based optimization algorithms."""

    shots: int = Field(default=1024, strict=True, gt=0)
    experiment_name: _NonblankText | None = None
    timeout: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    seed: int | None = Field(default=None, strict=True, ge=0, le=2**32 - 1)
    device_name: _NonblankText | None = None
    sample_selection: Annotated[
        Literal["best", "most_likely"],
        WithJsonSchema({"type": "string", "pattern": _padded_token(
            "[Bb][Ee][Ss][Tt]|[Mm][Oo][Ss][Tt][_-][Ll][Ii][Kk\u212a][Ee][Ll][Yy]"
        )}, mode="validation"),
    ] = "best"

    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    @field_validator("sample_selection", mode="before")
    @classmethod
    def validate_sample_selection(cls, value):
        normalized = value.strip().lower().replace("-", "_") if isinstance(value, str) else None
        if normalized not in {"best", "most_likely"}:
            raise ValueError("sample_selection must be 'best' or 'most_likely'")
        return normalized

    @field_validator("experiment_name", mode="before")
    @classmethod
    def validate_experiment_name(cls, value):
        if value is None:
            return value
        if not isinstance(value, str) or not value.strip():
            raise ValueError("experiment_name must be a non-empty string or None")
        return value.strip()

    @field_validator("device_name", mode="before")
    @classmethod
    def validate_device_name(cls, value):
        if value is None:
            return value
        if not isinstance(value, str) or not value.strip():
            raise ValueError("device_name must be a non-empty string or None")
        return value.strip()

    @field_validator("timeout", mode="before")
    @classmethod
    def validate_timeout(cls, value):
        if value is None:
            return value
        if not is_finite_real(value) or float(value) <= 0:
            raise ValueError("timeout must be a finite positive real number or None")
        return float(value)


class CVaR(BaseModel):
    """Lower-tail conditional-value-at-risk aggregation for minimization."""

    alpha: float = Field(default=1.0, gt=0, le=1, allow_inf_nan=False)

    model_config = ConfigDict(extra="forbid", frozen=True)

    @field_validator("alpha", mode="before")
    @classmethod
    def validate_alpha(cls, value):
        if not is_finite_real(value):
            raise ValueError("alpha must be a finite number in (0, 1]")
        return float(value)

    def aggregate(self, distribution: Mapping[float, float]) -> float:
        """Return the mean over the lowest-energy probability mass ``alpha``."""

        if not isinstance(distribution, Mapping) or not distribution:
            raise ValueError("cannot aggregate an empty sample distribution")
        entries = []
        for energy, probability in distribution.items():
            if not is_finite_real(energy) or not is_finite_real(probability):
                raise ValueError("sample energies and probabilities must be finite")
            probability = float(probability)
            if probability < 0:
                raise ValueError("sample probabilities must be non-negative")
            entries.append((float(energy), probability))
        try:
            mass_total = math.fsum(probability for _, probability in entries)
        except OverflowError as exc:
            raise ValueError("sample probabilities must sum to one") from exc
        if not math.isclose(mass_total, 1.0, rel_tol=1e-10, abs_tol=1e-12):
            raise ValueError("sample probabilities must sum to one")
        exact_entries = [
            (energy, Fraction.from_float(probability)) for energy, probability in entries
        ]
        exact_mass_total = sum((probability for _, probability in exact_entries), Fraction())
        tail_mass = Fraction.from_float(self.alpha) * exact_mass_total
        remaining = tail_mass
        selected = []
        positive_entries = sorted(
            (energy, probability) for energy, probability in exact_entries if probability
        )
        for position, (energy, probability) in enumerate(positive_entries):
            if probability >= remaining or position == len(positive_entries) - 1:
                selected.append((energy, remaining))
                remaining = Fraction()
                break
            selected.append((energy, probability))
            remaining -= probability
        if remaining > 0.0:
            raise ValueError("sample distribution does not contain the requested probability mass")
        if len(selected) == 1:
            return selected[0][0]
        exact = (
            sum(
                (Fraction.from_float(energy) * mass for energy, mass in selected),
                start=Fraction(),
            )
            / tail_mass
        )
        aggregate = float(exact)
        if aggregate == 0.0 and exact:
            raise ValueError("CVaR aggregate underflowed; rescale sample energies")
        return aggregate


class WarmStart(BaseModel):
    """Continuous-relaxation state and tilted-mixer settings for QAOA."""

    epsilon: float = Field(default=0.25, ge=0, le=0.5, allow_inf_nan=False)
    relaxed_solution: Mapping[Any, float] | Sequence[float] | None = None

    model_config = ConfigDict(extra="forbid", frozen=True, arbitrary_types_allowed=True)

    @field_validator("epsilon", mode="before")
    @classmethod
    def validate_epsilon(cls, value):
        if not is_finite_real(value):
            raise ValueError("epsilon must be a finite number in [0, 0.5]")
        return float(value)

    @field_validator("relaxed_solution", mode="before")
    @classmethod
    def validate_relaxed_solution_container(cls, value):
        if value is None:
            return value
        if isinstance(value, Mapping):
            if any(
                not is_finite_real(item) or not 0 <= float(item) <= 1 for item in value.values()
            ):
                raise ValueError("relaxed_solution values must lie in [0, 1]")
            if all(
                isinstance(key, numbers.Integral) and not isinstance(key, bool) for key in value
            ):
                if set(value) != set(range(len(value))):
                    raise ValueError("relaxed_solution indices must cover [0, number of values)")
                return tuple(float(value[index]) for index in range(len(value)))
            if any(not isinstance(key, str) or not key for key in value):
                raise ValueError(
                    "relaxed_solution keys must be names or consecutive integer indices"
                )
            return {key: float(item) for key, item in value.items()}
        if isinstance(value, (str, bytes)):
            raise TypeError("relaxed_solution must be a mapping, a sequence, or None")
        try:
            values = list(value)
        except TypeError:
            raise TypeError("relaxed_solution must be a mapping, a sequence, or None") from None
        if any(not is_finite_real(item) or not 0 <= float(item) <= 1 for item in values):
            raise ValueError("relaxed_solution values must lie in [0, 1]")
        return tuple(float(item) for item in values)

    @field_validator("relaxed_solution", mode="after")
    @classmethod
    def freeze_relaxed_solution(cls, value):
        if isinstance(value, Mapping):
            return _FrozenMapping(value)
        return None if value is None else tuple(value)

    @field_serializer("relaxed_solution")
    def serialize_relaxed_solution(self, value):
        return dict(value) if isinstance(value, Mapping) else value


class XYMixer(BaseModel):
    """Product-form XY mixer preserving each configured group's Hamming weight."""

    groups: tuple[tuple[int, ...], ...]
    topology: Literal["ring", "full"] = "ring"

    model_config = ConfigDict(extra="forbid", frozen=True)

    @field_validator("groups", mode="before")
    @classmethod
    def validate_groups(cls, value):
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
            raise TypeError("groups must be a sequence of qubit-index sequences")
        groups = []
        occupied = set()
        for raw_group in value:
            if isinstance(raw_group, (str, bytes)) or not isinstance(raw_group, Sequence):
                raise TypeError("each XY mixer group must be a sequence")
            group = tuple(raw_group)
            if len(group) < 2:
                raise ValueError("each XY mixer group must contain at least two qubits")
            if any(isinstance(q, bool) or not isinstance(q, int) or q < 0 for q in group):
                raise ValueError("XY mixer qubits must be non-negative integers")
            if len(set(group)) != len(group):
                raise ValueError("an XY mixer group cannot repeat a qubit")
            overlap = occupied.intersection(group)
            if overlap:
                raise ValueError("XY mixer groups must be disjoint")
            occupied.update(group)
            groups.append(group)
        if not groups:
            raise ValueError("groups must contain at least one XY mixer group")
        return tuple(groups)

    @field_validator("topology", mode="before")
    @classmethod
    def normalize_topology(cls, value):
        if not isinstance(value, str):
            raise TypeError("topology must be 'ring' or 'full'")
        return value.lower()

    def edges(self) -> tuple[tuple[int, int], ...]:
        """Return the stable ordered exchange generators used by the mixer."""

        edges = []
        for group in self.groups:
            candidates = (
                zip(group, group[1:] + group[:1])
                if self.topology == "ring"
                else itertools.combinations(group, 2)
            )
            for left, right in candidates:
                pair = tuple(sorted((left, right)))
                if pair not in edges:
                    edges.append(pair)
        return tuple(edges)


def _parse_exact_objective(value):
    if not isinstance(value, str) or re.fullmatch(r"-?[0-9]+(?:/[1-9][0-9]*)?", value) is None:
        raise ValueError("exact_objective must be an integer or rational string")
    return Fraction(value)


class QuantumSample(BaseModel):
    """One computational-basis candidate observed during optimization."""

    bitstring: str
    count: int = Field(strict=True, gt=0)
    probability: float = Field(ge=0, le=1, allow_inf_nan=False)
    internal_energy: float
    objective: float | None = None
    exact_objective: str | None = Field(
        default=None, description="Exact source objective used to rank measured solutions."
    )
    feasible: bool | None = None
    solution: list[int | float] | None = None
    variable_assignment: dict[str, int | float] | None = None

    model_config = ConfigDict(extra="forbid", frozen=True)

    @model_validator(mode="after")
    def validate_exact_objective(self):
        if self.exact_objective is not None:
            try:
                matches = float(_parse_exact_objective(self.exact_objective)) == self.objective
            except OverflowError:
                matches = False
            if not matches:
                raise ValueError("objective must be the float representation of exact_objective")
        return self

    def _objective_for_comparison(self):
        return Fraction(self.exact_objective) if self.exact_objective is not None else self.objective

    @field_validator("bitstring", mode="before")
    @classmethod
    def validate_bitstring(cls, value):
        if (
            not isinstance(value, str)
            or not value
            or any(character not in "01" for character in value)
        ):
            raise ValueError("bitstring must be a non-empty binary string")
        return value

    @field_validator("internal_energy", "objective", mode="before")
    @classmethod
    def validate_finite_values(cls, value, info):
        if value is None and info.field_name == "objective":
            return value
        if not is_finite_real(value):
            raise ValueError(f"{info.field_name} must be finite")
        return float(value)

    @field_validator("probability", mode="before")
    @classmethod
    def validate_probability(cls, value):
        if not is_finite_real(value) or not 0 <= float(value) <= 1:
            raise ValueError("probability must be a finite number in [0, 1]")
        return float(value)

    @field_validator("solution", mode="before")
    @classmethod
    def validate_solution(cls, value):
        if value is None:
            return value
        if not isinstance(value, (list, tuple)) or any(not is_finite_real(item) for item in value):
            raise ValueError("solution must contain finite numbers")
        return [int(item) if float(item).is_integer() else float(item) for item in value]

    @field_validator("variable_assignment", mode="before")
    @classmethod
    def validate_assignment(cls, value):
        if value is None:
            return value
        if not isinstance(value, Mapping) or any(
            not isinstance(name, str) or not name for name in value
        ):
            raise ValueError("variable_assignment must map non-empty names to finite numbers")
        normalized = {}
        for name, item in value.items():
            if not is_finite_real(item):
                raise ValueError("variable_assignment values must be finite")
            normalized[name] = int(item) if float(item).is_integer() else float(item)
        return normalized


class LogicalCircuitInfo(BaseModel):
    """Logical, pre-routing circuit metrics."""

    depth: int = Field(strict=True, ge=0)
    size: int = Field(strict=True, ge=0)
    gate_counts: dict[str, Annotated[int, Field(strict=True, ge=0)]]
    num_qubits: int | None = Field(default=None, strict=True, ge=0)

    model_config = ConfigDict(extra="forbid", frozen=True)

    @field_validator("gate_counts", mode="before")
    @classmethod
    def validate_gate_counts(cls, value):
        if not isinstance(value, Mapping):
            raise ValueError("gate_counts must be a gate-name-to-count mapping")
        normalized = {}
        for name, count in value.items():
            if not isinstance(name, str) or not name:
                raise ValueError("gate_counts keys must be non-empty strings")
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise ValueError("gate_counts values must be non-negative integers")
            normalized[name] = count
        return normalized


class QuantumDiagnostics(BaseModel):
    """Execution and optimizer diagnostics for gate-based optimization."""

    algorithm: Literal["QAOA", "VQE", "SamplingVQE", "ADAPTQAOA", "RecursiveQAOA"]
    backend: str
    shots: int = Field(strict=True, gt=0)
    optimizer: str | None = None
    evaluations: int | None = Field(default=None, strict=True, ge=0)
    iterations: int | None = Field(default=None, strict=True, ge=0)
    optimized_parameters: list[float] = Field(default_factory=list)
    objective_history: list[float] = Field(default_factory=list)
    parameter_history: list[list[float]] = Field(default_factory=list)
    counts: dict[str, int] = Field(default_factory=dict)
    candidates: list[QuantumSample] = Field(default_factory=list)
    sample_selection: Literal["best", "most_likely"] = "best"
    sense: Literal["MIN", "MAX"] | None = None
    best_sample: QuantumSample | None = None
    most_likely_sample: QuantumSample | None = None
    job_ids: list[str] = Field(default_factory=list)
    qos_job_ids: list[str] = Field(default_factory=list)
    logical_circuit: LogicalCircuitInfo | None = None
    qpu_metadata: list[dict[str, _JsonValue]] = Field(default_factory=list)
    transformations: list[dict[str, _JsonValue]] = Field(default_factory=list)
    algorithm_metadata: dict[str, _JsonValue] = Field(default_factory=dict)

    model_config = ConfigDict(extra="forbid")

    @field_validator("backend", "optimizer", mode="before")
    @classmethod
    def validate_text(cls, value, info):
        if value is None and info.field_name == "optimizer":
            return value
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{info.field_name} must be a non-empty string")
        return value.strip()

    @field_validator("optimized_parameters", "objective_history", mode="before")
    @classmethod
    def validate_finite_sequences(cls, value, info):
        if not isinstance(value, (list, tuple)) or any(not is_finite_real(item) for item in value):
            raise ValueError(f"{info.field_name} must contain finite numbers")
        return [float(item) for item in value]

    @field_validator("parameter_history", mode="before")
    @classmethod
    def validate_parameter_history(cls, value):
        if not isinstance(value, (list, tuple)):
            raise ValueError("parameter_history must be a sequence")
        normalized = []
        for parameters in value:
            if not isinstance(parameters, (list, tuple)) or any(
                not is_finite_real(item) for item in parameters
            ):
                raise ValueError("parameter_history must contain finite parameter sequences")
            normalized.append([float(item) for item in parameters])
        return normalized

    @field_validator("counts", mode="before")
    @classmethod
    def validate_counts(cls, value):
        if not isinstance(value, Mapping):
            raise ValueError("counts must be a bitstring-to-count mapping")
        normalized = {}
        for bitstring, count in value.items():
            if (
                not isinstance(bitstring, str)
                or not bitstring
                or any(c not in "01" for c in bitstring)
            ):
                raise ValueError("counts keys must be non-empty binary strings")
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise ValueError("counts values must be non-negative integers")
            if count:
                normalized[bitstring] = count
        return normalized

    @field_validator("job_ids", "qos_job_ids", mode="before")
    @classmethod
    def validate_job_ids(cls, value, info):
        if not isinstance(value, (list, tuple)) or any(
            not isinstance(item, str) or not item.strip() for item in value
        ):
            raise ValueError(f"{info.field_name} must contain non-empty strings")
        return [item.strip() for item in value]

    @field_validator("qpu_metadata", "transformations", "algorithm_metadata", mode="before")
    @classmethod
    def validate_metadata(cls, value):
        return _normalize_json_value(value)

    @model_validator(mode="after")
    def validate_samples(self):
        best, likely = self.best_sample, self.most_likely_sample
        if self.algorithm == "RecursiveQAOA" and (likely is not None or self.sample_selection == "most_likely"):
            raise ValueError("RecursiveQAOA has no final full-register sample distribution")
        directions = {
            record["original_sense"]
            for record in self.transformations
            if record.get("transformation") in {"qubo_to_ising", "ising_to_qubit_hamiltonian"}
            and record.get("original_sense") in ("MIN", "MAX")
        }
        if len(directions) > 1 or directions and self.sense is not None and self.sense not in directions:
            raise ValueError("sense must agree with the recorded objective direction")
        sense = self.sense or next(iter(directions), None)
        if sense is None and any(sample.exact_objective is not None for sample in self.candidates):
            raise ValueError("exact source objectives require an objective direction")
        if self.sense is None:
            self.sense = sense
        observed = {sample.bitstring: sample for sample in self.candidates}
        if len(observed) != len(self.candidates):
            raise ValueError("candidates must contain one sample per observed bitstring")
        population = sum(sample.count for sample in self.candidates)
        measured = sum(self.counts.values())
        single_circuit = self.algorithm in {"QAOA", "VQE", "SamplingVQE", "ADAPTQAOA"}
        if single_circuit and self.counts and measured != self.shots:
            raise ValueError("final counts must total the requested shots")
        if single_circuit and self.sense is not None and not self.counts:
            raise ValueError("an optimization result requires the final measurement counts")
        if single_circuit and population % self.shots:
            raise ValueError("candidate counts must contain whole measured circuits")
        if self.algorithm in {"QAOA", "SamplingVQE", "ADAPTQAOA"} and self.counts:
            evaluations = len(self.objective_history)
            if population != (evaluations + 1) * self.shots:
                raise ValueError("candidates must include exactly one circuit per objective evaluation and the final circuit")
            if self.evaluations is not None and self.evaluations != evaluations and any(
                sample.exact_objective is not None for sample in self.candidates
            ):
                raise ValueError("evaluations must equal the number of recorded objective evaluations")
        if self.algorithm == "RecursiveQAOA" and self.sense is not None and (
            measured != population or measured % self.shots
        ):
            raise ValueError("RecursiveQAOA counts must include all accumulated shots")
        for sample in self.candidates:
            if not math.isclose(sample.probability, sample.count / population, rel_tol=1e-12):
                raise ValueError("candidate probability must equal its fraction of accumulated observations")
        if (self.candidates or self.sense is not None) and any(
            bitstring not in observed or observed[bitstring].count < count
            for bitstring, count in self.counts.items()
        ):
            raise ValueError("final counts must be included in the accumulated candidates")
        if len({len(bitstring) for bitstring in (*observed, *self.counts)}) > 1:
            raise ValueError("measured bitstrings must have the same register width")
        if single_circuit and self.logical_circuit is not None and self.counts:
            width = self.logical_circuit.num_qubits
            if width is None:
                width = self.logical_circuit.gate_counts.get("measure")
            if width is not None and len(next(iter(self.counts))) != width:
                raise ValueError("measured bitstrings must match the circuit's register width")
        if best is not None and best.feasible is False:
            raise ValueError("best_sample must be feasible")
        if best is not None and best != observed.get(best.bitstring):
            raise ValueError("best_sample must be one of the candidates")
        if self.candidates and (sense is not None or (best is not None and best.objective is None)):
            # The best feasible source objective, or the lowest energy of a generic
            # Hamiltonian; ties go to the smallest bitstring.
            sign = -1 if sense == "MAX" else 1
            ranked = [sample for sample in self.candidates if sample.feasible] if sense else self.candidates
            if any((sample.objective if sense else sample.internal_energy) is None for sample in ranked):
                raise ValueError("feasible candidates must have a source objective")
            expected = min(
                ranked,
                key=lambda sample: (sign * sample._objective_for_comparison() if sense else sample.internal_energy,
                                    sample.bitstring),
                default=None,
            )
            if best != expected:
                raise ValueError("best_sample must be the best candidate for the source objective")
        if likely is None and single_circuit and self.counts and self.sense is not None:
            raise ValueError("final counts require a most_likely_sample")
        if likely is not None:
            # The modal outcome of the final circuit; ties go to the smallest bitstring.
            modal = min(self.counts, key=lambda bitstring: (-self.counts[bitstring], bitstring), default=None)
            if (
                likely.bitstring != modal
                or likely.count != self.counts[modal]
                or not math.isclose(likely.probability, likely.count / measured, rel_tol=1e-12)
            ):
                raise ValueError("most_likely_sample must be the most frequent outcome in counts")
            candidate = observed.get(likely.bitstring)
            decoded = ("internal_energy", "objective", "exact_objective", "feasible", "solution", "variable_assignment")
            if candidate is not None and any(getattr(candidate, name) != getattr(likely, name) for name in decoded):
                raise ValueError("most_likely_sample must decode like the candidate with its bitstring")
        return self


def _selection_guarantee(problem_class: str, usable: bool, quantum: QuantumDiagnostics) -> str:
    """Return the guarantee a result with this sample selection establishes."""

    if not usable:
        return "unknown" if problem_class == "QUBIT_HAMILTONIAN" else "none"
    if quantum.sample_selection == "most_likely" and (
        quantum.best_sample is None
        or quantum.most_likely_sample._objective_for_comparison() != quantum.best_sample._objective_for_comparison()
    ):
        return "feasible_only"
    return "best_found"


def _coordinates(sample: QuantumSample | None) -> tuple:
    """Return the objective, solution and assignment a feasible sample supplies as a result."""

    if sample is None or not sample.feasible:
        return None, None, None
    return sample.objective, sample.solution, sample.variable_assignment


class QuantumSolveInfo(SolveInfo):
    """Common interpretation of a completed quantum algorithm result."""

    problem_class: Literal["QUBO", "ISING", "QUBIT_HAMILTONIAN"]
    execution_mode: Literal["local", "platform"]
    termination: Literal["completed", "limit_reached", "failed"]
    optimality_proven: Literal[False] = False
    guarantee: Literal["best_found", "feasible_only", "none", "unknown"]
    transformed: bool

    @model_validator(mode="after")
    def validate_semantics(self):
        if self.problem_class == "QUBIT_HAMILTONIAN" and self.has_usable_solution:
            raise ValueError(
                "a generic Hamiltonian result cannot claim a source optimization solution"
            )
        return self


class QuantumResult(TimedSolveResult):
    """Typed result for gate-based optimization algorithms."""

    problem_class: Literal["QUBO", "ISING", "QUBIT_HAMILTONIAN"]
    execution_mode: Literal["local", "platform"]
    objective: float | None = None
    variable_assignment: dict[str, int | float] | None = None
    eigenvalue: float | None = None
    quantum: QuantumDiagnostics
    solve_info: QuantumSolveInfo | None = None

    solution: list[int | float] | None = None

    model_config = ConfigDict(extra="forbid")

    @field_validator("objective", "eigenvalue", mode="before")
    @classmethod
    def validate_optional_number(cls, value, info):
        if value is None:
            return value
        if not is_finite_real(value):
            raise ValueError(f"{info.field_name} must be finite")
        return float(value)

    @field_validator("solution", mode="before")
    @classmethod
    def validate_solution(cls, value):
        if value is None:
            return value
        if not isinstance(value, (list, tuple)) or any(not is_finite_real(item) for item in value):
            raise ValueError("solution must contain finite numbers")
        return [int(item) if float(item).is_integer() else float(item) for item in value]

    @field_validator("variable_assignment", mode="before")
    @classmethod
    def validate_assignment(cls, value):
        if value is None:
            return value
        if not isinstance(value, Mapping) or any(
            not isinstance(name, str) or not name for name in value
        ):
            raise ValueError("variable_assignment must map non-empty names to finite numbers")
        normalized = {}
        for name, item in value.items():
            if not is_finite_real(item):
                raise ValueError("variable_assignment values must be finite")
            normalized[name] = int(item) if float(item).is_integer() else float(item)
        return normalized

    @model_validator(mode="before")
    @classmethod
    def restore_released_selection(cls, data):
        # Results saved by 0.0.9 predate the sample summaries. Their solution is the best
        # observed feasible candidate, so it becomes best_sample again.
        quantum = data.get("quantum") if isinstance(data, Mapping) else None
        if not isinstance(quantum, Mapping) or {"best_sample", "most_likely_sample", "sample_selection", "sense"} & quantum.keys():
            return data
        selected = [
            candidate
            for candidate in quantum.get("candidates") or ()
            if isinstance(candidate, Mapping)
            and candidate.get("feasible") is True
            and data.get("solution") is not None
            and candidate.get("solution") == data.get("solution")
            and candidate.get("objective") == data.get("objective")
        ]
        restored = dict(quantum)
        if selected:
            restored["best_sample"] = min(selected, key=lambda candidate: str(candidate.get("bitstring")))
        counts = quantum.get("counts")
        if data.get("problem_class") in ("QUBO", "ISING") and quantum.get("algorithm") in (
            "QAOA", "VQE", "SamplingVQE", "ADAPTQAOA"
        ) and (
            isinstance(counts, Mapping) and counts and all(
                isinstance(bits, str) and type(count) is int and count > 0 for bits, count in counts.items()
            )
        ):
            modal = min(counts, key=lambda bits: (-counts[bits], bits))
            for candidate in quantum.get("candidates") or ():
                if isinstance(candidate, Mapping) and candidate.get("bitstring") == modal:
                    restored["most_likely_sample"] = {
                        **candidate, "count": counts[modal], "probability": counts[modal] / sum(counts.values())
                    }
                    break
        return {**data, "quantum": restored}

    @model_validator(mode="after")
    def validate_result_semantics(self):
        optimization = self.problem_class in {"QUBO", "ISING"}
        supplied = (self.objective, self.solution, self.variable_assignment)
        if (
            optimization
            and any(item is not None for item in supplied)
            and not all(item is not None for item in supplied)
        ):
            raise ValueError(
                "optimization objective, solution, and assignment must be supplied together"
            )
        if optimization and self.eigenvalue is not None:
            raise ValueError("optimization results cannot contain a generic eigenvalue")
        if self.problem_class == "QUBO" and self.solution is not None:
            if any(value not in (0, 1) for value in self.solution):
                raise ValueError("QUBO solution must contain only binary values")
        if self.problem_class == "ISING" and self.solution is not None:
            if any(value not in (-1, 1) for value in self.solution):
                raise ValueError("Ising solution must contain only -1 and +1 spin values")
        if self.problem_class == "QUBIT_HAMILTONIAN":
            if any(item is not None for item in supplied):
                raise ValueError(
                    "generic Hamiltonian results cannot contain a source objective or assignment"
                )
            if self.eigenvalue is None:
                raise ValueError("a generic Hamiltonian result requires an eigenvalue estimate")
        quantum = self.quantum
        if self.execution_mode == "local" and (
            quantum.job_ids or quantum.qos_job_ids
            or any({"job_id", "qos_job_id", "problem_id", "credits_used"} & item.keys()
                   for item in quantum.qpu_metadata)
        ):
            raise ValueError("local quantum results cannot carry remote execution identities")
        if not optimization and (
            quantum.sample_selection != "best" or quantum.most_likely_sample is not None or quantum.sense is not None
        ):
            raise ValueError("a generic Hamiltonian result cannot specify source objective or modal sample selection")
        if optimization:
            if (
                quantum.algorithm != "RecursiveQAOA"
                and quantum.counts
                and quantum.most_likely_sample is None
                and any(sample.exact_objective is not None for sample in quantum.candidates)
            ):
                raise ValueError("final counts require a most_likely_sample")
            for sample in quantum.candidates:
                bits = [int(bit) for bit in reversed(sample.bitstring)]
                expected = bits if self.problem_class == "QUBO" else [2 * bit - 1 for bit in bits]
                if sample.solution != expected:
                    raise ValueError("candidate solution must agree with the measured bitstring")
        if optimization and quantum.sample_selection == "most_likely":
            if supplied != _coordinates(quantum.most_likely_sample):
                raise ValueError("the solution must be the most likely sample when it is feasible, and absent otherwise")
        elif optimization and supplied != _coordinates(quantum.best_sample):
            # Only RecursiveQAOA's exact residual candidate, found outside the sampled
            # population, can differ from the best sample, and only by beating it.
            residual = quantum.algorithm_metadata.get("residual_candidate")
            bitstring = residual.get("bitstring") if isinstance(residual, dict) else None
            residual_solution = None
            if isinstance(bitstring, str) and bitstring and set(bitstring) <= {"0", "1"}:
                bits = [int(bit) for bit in reversed(bitstring)]
                residual_solution = bits if self.problem_class == "QUBO" else [2 * bit - 1 for bit in bits]
            best, sign = quantum.best_sample, -1 if quantum.sense == "MAX" else 1
            observed = quantum.candidates[0] if quantum.candidates else None
            recorded_assignment = residual.get("variable_assignment") if isinstance(residual, dict) else None
            quality = self.objective
            residual_exact = residual.get("exact_objective") if isinstance(residual, dict) else None
            if residual_exact is not None:
                try:
                    quality = _parse_exact_objective(residual_exact)
                    if float(quality) != self.objective:
                        raise ValueError("residual candidate objectives disagree")
                except (OverflowError, TypeError, ValueError, ZeroDivisionError) as exc:
                    raise ValueError("invalid exact objective for the residual candidate") from exc
            if (
                self.solution is None
                or quantum.algorithm != "RecursiveQAOA"
                or not isinstance(residual, dict)
                or residual.get("feasible") is not True
                or residual.get("objective") != self.objective
                or self.solution != residual_solution
                or not self.variable_assignment
                or (residual_exact is not None and "variable_assignment" not in residual)
                or (
                    "variable_assignment" in residual and recorded_assignment != self.variable_assignment
                )
                or (
                    observed is not None and (
                        len(bitstring) != len(observed.bitstring)
                        or (
                            observed.variable_assignment is not None
                            and observed.variable_assignment.keys() != self.variable_assignment.keys()
                        )
                    )
                )
                or any(sample.solution == self.solution for sample in quantum.candidates)
                or (
                    quantum.sense is not None
                    and best is not None
                    and (sign * quality, bitstring) >= (sign * best._objective_for_comparison(), best.bitstring)
                )
            ):
                raise ValueError(
                    "the solution must be the best sample or RecursiveQAOA's residual candidate"
                )
        info = self.solve_info
        if info is not None and (
            info.problem_class != self.problem_class
            or info.execution_mode != self.execution_mode
            or info.has_usable_solution != (self.objective is not None)
            or info.source_objective != self.objective
            or info.guarantee != _selection_guarantee(self.problem_class, self.objective is not None, quantum)
        ):
            raise ValueError("solve_info must describe this result and its sample selection")
        return self

    @property
    def counts(self) -> dict[str, int]:
        return self.quantum.counts

    @property
    def parameters(self) -> list[float]:
        return self.quantum.optimized_parameters

    @property
    def history(self) -> list[float]:
        return self.quantum.objective_history

    def info(self) -> QuantumSolveInfo:
        if self.solve_info is None:
            raise RuntimeError("gate-based optimization solve information is unavailable")
        return self.solve_info.model_copy(deep=True)


__all__ = [
    "CVaR",
    "LogicalCircuitInfo",
    "QuantumDiagnostics",
    "QuantumResult",
    "QuantumRun",
    "QuantumSample",
    "QuantumSolveInfo",
    "WarmStart",
    "XYMixer",
]
