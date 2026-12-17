"""Serializable settings for the built-in gate-based optimization algorithms."""

from __future__ import annotations

from threading import TIMEOUT_MAX
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    WithJsonSchema,
    field_validator,
    model_validator,
)

from .._validation import _padded_token
from ..quantum._shared import _QPU_MAX_SHOTS
from ..quantum.algorithms import (
    _SUPPORTED_OPTIMIZERS,
    ADAPTQAOA,
    QAOA,
    VQE,
    RecursiveQAOA,
    SamplingVQE,
)
from ..quantum.types import CVaR, QuantumRun, WarmStart, XYMixer
from .automation import _InspectRequest, _PlatformRouting
from .client import Client

_PositiveInt = Annotated[int, Field(gt=0)]
_PositiveFloat = Annotated[float, Field(gt=0, allow_inf_nan=False)]
_FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]
_QubitIndex = Annotated[int, Field(ge=0)]
_Pauli = Annotated[str, Field(pattern="^[XxYyZz]$")]
_PauliEntry = Annotated[tuple[_QubitIndex, _Pauli], Field(strict=False)]
_PauliString = Annotated[list[_PauliEntry], Field(min_length=1)]
_CustomPool = Annotated[list[_PauliString], Field(min_length=1)]


def _token_pattern(*names):
    return "|".join("".join(f"[{c.lower()}{c.upper()}]" if c.isalpha()
                            else "[_-]" if c == "_" else c for c in name) for name in names)


_Optimizer = Annotated[str, Field(pattern=f"^(?:{_token_pattern(*sorted(_SUPPORTED_OPTIMIZERS))})$")]
_Parameterization = Annotated[str, Field(pattern=f"^(?:{_token_pattern('standard', 'multi_angle')})$")]
_Ansatz = Annotated[str, Field(pattern=f"^(?:{_token_pattern('standard', 'hardware_efficient', 'two_local')})$")]
_Pool = Annotated[str, Field(pattern=f"^(?:{_token_pattern('single', 'multi')})$")]
_Hardware = _padded_token(_token_pattern("auto", "cpu", "gpu", "qpu"))
_QuantumHardware = _padded_token(_token_pattern("auto", "qpu"))
_QPU = _padded_token(_token_pattern("qpu"))
_Platform = f"^(?:{_token_pattern('platform')})$"
_Local = f"^(?:{_token_pattern('local')})$"
_AutoTier = _padded_token(_token_pattern("auto"))
_Best = _padded_token(_token_pattern("best"))
_ClassicalOptions = ("time_limit", "mip_rel_gap", "node_limit", "num_reads", "num_sweeps", "seed")
_Null = {"type": "null"}


class _AlgorithmOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class _QAOAOptions(_AlgorithmOptions):
    reps: _PositiveInt = 1
    parameterization: _Parameterization = "standard"
    optimizer: _Optimizer = "cobyla"
    max_iterations: _PositiveInt = 100
    aggregation: CVaR | None = None


class _QAOARequest(_QAOAOptions):
    name: Literal["QAOA"]
    initial_point: list[_FiniteFloat] | None = None
    warm_start: WarmStart | None = None
    mixer: XYMixer | None = None
    initial_state: list[Annotated[int, Field(ge=0, le=1)]] | None = None

    model_config = ConfigDict(json_schema_extra={"allOf": [
        {
            "if": {"required": ["mixer"], "properties": {"mixer": {"type": "object"}}},
            "then": {"required": ["initial_state"], "properties": {"initial_state": {"type": "array"}}},
        },
        {
            "if": {"required": ["warm_start"], "properties": {"warm_start": {"type": "object"}}},
            "then": {"properties": {"initial_state": _Null, "mixer": _Null}},
        },
    ]})


class _VQEOptions(_AlgorithmOptions):
    ansatz: _Ansatz = "standard"
    optimizer: _Optimizer = "cobyla"
    max_iterations: _PositiveInt = 100
    initial_point: list[_FiniteFloat] | None = None


class _VQERequest(_VQEOptions):
    name: Literal["VQE"]


class _SamplingVQERequest(_VQEOptions):
    name: Literal["SamplingVQE"]
    aggregation: CVaR | None = None


class _ADAPTQAOARequest(_AlgorithmOptions):
    name: Literal["ADAPTQAOA"]
    operator_pool: _Pool | _CustomPool = "single"
    optimizer: _Optimizer = "nelder_mead"
    max_iterations: _PositiveInt = 100
    max_layers: _PositiveInt = 10
    gradient_tolerance: _PositiveFloat = 1e-3
    selection_gamma: _PositiveFloat = 0.01


class _RecursiveQAOARequest(_AlgorithmOptions):
    name: Literal["RecursiveQAOA"]
    qaoa: _QAOAOptions = Field(default_factory=_QAOAOptions)
    min_variables: int = Field(default=10, gt=0, le=20)
    eliminations_per_step: _PositiveInt = 1


_AlgorithmRequest = Annotated[
    _QAOARequest | _VQERequest | _SamplingVQERequest | _ADAPTQAOARequest | _RecursiveQAOARequest,
    Field(discriminator="name"),
]
_algorithm_adapter = TypeAdapter(_AlgorithmRequest)
_algorithms = {algorithm.__name__: algorithm for algorithm in (QAOA, VQE, SamplingVQE, ADAPTQAOA, RecursiveQAOA)}


def _build_algorithm(request):
    options = dict(request)
    name = options.pop("name")
    if name == "RecursiveQAOA":
        options["qaoa"] = QAOA(**dict(options["qaoa"]))
    return _algorithms[name](**options)


def _algorithm_from_request(value):
    return _build_algorithm(_algorithm_adapter.validate_python(value))


class _SolveRequest(_PlatformRouting, _InspectRequest):
    mode: str = Field(default="local", pattern=f"^(?:{_token_pattern('local', 'platform', 'auto')})$")
    allow_platform: bool = False
    time_limit: _PositiveFloat | None = None
    mip_rel_gap: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    node_limit: _PositiveInt | None = None
    num_reads: _PositiveInt | None = None
    num_sweeps: _PositiveInt | None = None
    seed: int | None = Field(default=None, ge=0, le=2**32 - 1)
    hardware: Annotated[
        Literal["auto", "cpu", "gpu", "qpu"] | None,
        WithJsonSchema({"anyOf": [{"type": "string", "pattern": _Hardware}, _Null]}),
    ] = Field(default=None, description="Hardware category. Choose 'qpu' for a native QPU solve on the platform.")
    algorithm: _AlgorithmRequest | None = None
    execution: QuantumRun | None = None

    model_config = ConfigDict(extra="forbid", json_schema_extra={"allOf": [
        {
            "if": {"required": ["mode"], "properties": {"mode": {"pattern": _Platform}}},
            "else": {"properties": {"hardware": _Null, "tier": _Null}},
        },
        {
            "if": {"required": ["algorithm"]},
            "then": {
                "properties": {
                    "algorithm": {"type": "object"},
                    "mode": {"anyOf": [{"pattern": _Local}, {"pattern": _Platform}]},
                    "allow_platform": {"const": False},
                    "hardware": {"anyOf": [{"type": "string", "pattern": _QuantumHardware}, _Null]},
                    "tier": {"anyOf": [{"type": "string", "pattern": _AutoTier}, _Null]},
                    **dict.fromkeys(_ClassicalOptions, _Null),
                },
                "allOf": [
                    {
                        "if": {"required": ["mode"], "properties": {"mode": {"pattern": _Platform}}},
                        "then": {
                            "required": ["execution"],
                            "properties": {"execution": {
                                "type": "object",
                                "required": ["device_name"],
                                "properties": {"device_name": {"type": "string"}, "seed": _Null},
                            }},
                        },
                        "else": {"properties": {"execution": {
                            "properties": {"device_name": _Null, "timeout": _Null},
                        }}},
                    },
                    {
                        "if": {"required": ["hardware"], "properties": {"hardware": {"type": "string", "pattern": _QPU}}},
                        "then": {"properties": {"execution": {
                            "properties": {"shots": {"maximum": _QPU_MAX_SHOTS},
                                           "timeout": {"exclusiveMaximum": TIMEOUT_MAX}},
                        }}},
                    },
                    {
                        "if": {"properties": {"algorithm": {"properties": {"name": {"const": "RecursiveQAOA"}}}}},
                        "then": {"properties": {"execution": {"properties": {"sample_selection": {"pattern": _Best}}}}},
                    },
                ],
            },
            "else": {"not": {"required": ["execution"]}, "properties": {"hardware": {"not": {"type": "string", "pattern": _QPU}}}},
        },
    ]})

    @field_validator("mode", mode="before")
    @classmethod
    def normalize_mode(cls, value):
        return value.lower() if isinstance(value, str) else value

    @model_validator(mode="after")
    def validate_routing(self):
        if self.mode != "platform" and (self.hardware is not None or self.tier is not None):
            raise ValueError("hardware and tier require mode 'platform'")
        if self.algorithm is None:
            if "algorithm" in self.model_fields_set or "execution" in self.model_fields_set or self.hardware == "qpu":
                raise ValueError("execution and hardware='qpu' require a gate-based algorithm")
            return self
        if self.allow_platform or self.mode == "auto":
            raise ValueError("choose mode 'local' or 'platform' explicitly for a quantum algorithm")
        if self.hardware in {"cpu", "gpu"} or (self.tier is not None and self.tier.strip().lower() != "auto"):
            raise ValueError("a quantum algorithm cannot select classical hardware or a solver tier")
        if any(getattr(self, name) is not None for name in _ClassicalOptions):
            raise ValueError("place quantum execution settings in execution")
        execution = self.execution or QuantumRun()
        if self.mode == "platform":
            if execution.device_name is None:
                raise ValueError("quantum platform execution requires execution.device_name")
            if execution.seed is not None:
                raise ValueError("execution.seed applies only to local execution")
        elif execution.device_name is not None or execution.timeout is not None:
            raise ValueError("execution.device_name and execution.timeout apply only to platform execution")
        if self.hardware == "qpu":
            if execution.shots > _QPU_MAX_SHOTS:
                raise ValueError(f"QPU jobs accept at most {_QPU_MAX_SHOTS} shots per circuit")
            if execution.timeout is not None:
                Client.validate_timeout(execution.timeout, "execution.timeout")
        if self.algorithm.name == "RecursiveQAOA" and execution.sample_selection != "best":
            raise ValueError("RecursiveQAOA supports sample_selection='best'")
        _build_algorithm(self.algorithm)
        return self
