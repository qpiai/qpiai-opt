# Gate-based optimization

Install the optional integration with `pip install "qpiai-opt[quantum]"`. All supported optimization-facing objects are imported from `qpiai_opt.quantum`; `Circuit`, `QubitHamiltonian`, and `QpiAIQuantumAuth` are re-exported from `qpiai-quantum==0.8.0`.

The [gate-based optimization API reference](api-quantum.md) lists constructors, parameters, methods, result fields, and validation rules.

## Choose where circuits run

A gate-based solve runs in one of three places, and each has its own credential:

| Where the circuits run | Call | Credential |
|---|---|---|
| In-process simulator | `solve(..., mode="local", algorithm=..., execution=QuantumRun(...))` | QCloud API key |
| QPU on QpiAI Opt | `solve(..., mode="platform", client=client, hardware="qpu", algorithm=..., execution=QuantumRun(device_name=...))` | Opt API key |
| QCloud simulator | `solve(..., mode="platform", algorithm=..., execution=QuantumRun(device_name=...))` | QCloud API key |

On every route, `solve()` blocks until the run finishes, because one variational run executes many circuits. `submit()`, `status()`, `result()`, and `cancel()` do not support gate-based runs.

### Local simulator

Obtain a free QCloud API key at [QpiAI QCloud](https://qcloud.qpiai.tech/). The login code reads it from the application's `QPIAI_QCLOUD_API_KEY` environment variable. This explicit Python lookup is independent of the Opt `Client` credential; the two keys are not interchangeable.

```python
import os

from qpiai_opt.opt_modeller import Binary, Model
from qpiai_opt.opt_solvers import solve
from qpiai_opt.opt_solvers.qubo import QUBOProblem
from qpiai_opt.quantum import QAOA, QpiAIQuantumAuth, QuantumRun

left, right = Binary("left"), Binary("right")
model = Model("quantum_selection")
model.minimize(-3 * left - 2 * right + 4 * left * right)
qubo = QUBOProblem.from_model(model)

QpiAIQuantumAuth.login(api_key=os.environ["QPIAI_QCLOUD_API_KEY"])

result = solve(
    qubo,
    algorithm=QAOA(reps=2),
    execution=QuantumRun(shots=1024, seed=7),
)
```

`mode="local"` uses the QpiAI Quantum SDK's in-process statevector simulator. Gate-based optimization calls reject `mode="auto"`, so local limits never trigger unrequested paid execution. `QuantumRun.timeout` and `QuantumRun.device_name` are platform-only, and `QuantumRun.seed` is local-only; the seed controls local sampling and seeded SPSA calls.

Every local gate-based optimization solve verifies the active QCloud credential online before computation, including direct algorithm `run()` calls. An internet connection is required; stored login state does not replace fresh verification. Authentication failures stop execution. Circuit construction, inspection, and validation remain credential-free.

### QPU execution on QpiAI Opt

A physical QPU runs through QpiAI Opt with the Opt `Client` alone; no QCloud login is involved. Name the device explicitly; the SDK never picks one:

```python
import os

from qpiai_opt.opt_solvers import Client, solve
from qpiai_opt.quantum import QAOA, QuantumRun

client = Client(api_key=os.environ["QPIAI_OPT_API_KEY"])

for device in client.list_solvers(hardware="qpu"):
    print(device.device_name, device.backend_name, device.credits_per_second)

result = solve(
    qubo,
    mode="platform",
    client=client,
    hardware="qpu",
    algorithm=QAOA(reps=2),
    execution=QuantumRun(device_name="qpiai-indus-1", shots=4096),
)
print(result.hardware, result.hardware_label, result.credits_used)
```

`list_solvers(hardware="qpu")` returns only the devices the platform lists as in service, so a device under maintenance is absent. The device name matches a listed `device_name` or `backend_name`, ignoring case; an unknown or ambiguous name is rejected before anything is submitted, and every circuit of the run goes to that one device. QPU execution needs `mode="platform"`, `client=`, `hardware="qpu"`, an `algorithm=`, and `QuantumRun(device_name=...)`; a classical `tier=` or `hardware="cpu"`/`"gpu"` with an algorithm is rejected, and so is a resource ID in place of the device name.

The platform records QPU jobs against a QUBO problem. The run registers its problem once, at its first circuit job: a QUBO as given, and an Ising model or an identity/Z/ZZ `QubitHamiltonian` as its exact QUBO, with variable `i` on qubit `i`. A Hamiltonian with X, Y, or higher-order terms has no exact QUBO form and raises `CapabilityError`, and a problem whose coefficients are all zero raises `ValueError`. Each circuit is serialized with `Circuit.to_qasm()` as OpenQASM 2.0 and measured qubit `i` into classical bit `i`. Count keys are decoded with qubit 0 as the rightmost character, as in local simulation.

A variational step depends on the result before it, so each objective evaluation is its own platform job. Circuits that depend only on one prepared state, such as the gradient measurements of one ADAPT-QAOA selection step, share jobs: up to 20 circuits, 64 KiB of OpenQASM per circuit, and 192 KiB per job, the limits the platform enforces. `shots` may not exceed 100,000 per circuit. `QuantumRun.timeout` bounds the wait for each circuit job (default 5,400 seconds); exceeding it raises `TimeoutError` without cancelling the job.

A rejected submission keeps the platform's `APIError`, including maintenance and credit rejections. A failed or cancelled circuit job raises `JobFailedError` or `JobCancelledError`. Malformed or incomplete measurements raise `RuntimeError`, including results that the platform returns in a different order from the submitted circuits. These errors carry a note with the run's problem ID and the circuit jobs that completed. Nothing is resubmitted automatically, and no partial result is returned.

The result reports what the platform recorded for the run's jobs: `result.problem_id`, `hardware` (`"qpu"`), `hardware_label`, `allocation`, and `credits_used`, the sum of the credits charged for every circuit job, or `None` when any job lacks a reported charge. `tier` is `None` because QPU jobs have no solver tier. `result.quantum.job_ids` lists the Opt job IDs, `result.quantum.qos_job_ids` the IDs of the device jobs that those Opt jobs started, and `result.quantum.qpu_metadata` one entry per circuit with its Opt job ID and any `qos_job_id`, `shots`, and `run_seconds` the platform returned. Local and QCloud-simulator results leave the platform execution fields `None`.

### QCloud simulators

Remote simulation runs through QCloud under the QCloud login and needs the simulator named explicitly; there is no default device:

```python
result = solve(
    qubo,
    mode="platform",
    algorithm=QAOA(reps=3, optimizer="spsa", max_iterations=150),
    execution=QuantumRun(
        shots=4096,
        device_name="QpiAI-QSV-Simulator",
    ),
)
```

The device name is checked against the QpiAI Quantum SDK's device registry for the logged-in account before execution. A physical device on this route is rejected with a pointer to the QPU syntax above, because QPU jobs run through QpiAI Opt. `QpiAI-QSV-Local` is rejected in platform mode; local execution uses `mode="local"` without `device_name`. `QpiAIQuantumAuth.list_compute_resources(display=False)` lists the account's QCloud resources without executing circuits. `result.quantum.backend` records the device. Jobs are recorded in the account's `Default Experiment`; to use another existing experiment, pass its name as `QuantumRun(experiment_name=...)`.

## QAOA

The quantum approximate optimization algorithm was introduced by [Farhi, Goldstone, and Gutmann](https://arxiv.org/abs/1411.4028). The following conventions define this SDK's implementation.

`QAOA` accepts explicit QUBO, Ising, and exactly convertible identity/Z/ZZ `QubitHamiltonian` inputs. It does not implicitly transform `Model`, LP, MILP, QP, or HUBO input; convert first so penalties, auxiliaries, transformations, and qubit count remain visible.

Standard parameterization uses exactly `2 * reps` values ordered as `gamma[0:reps]` followed by `beta[0:reps]`. With $s=2x-1$ and computational Pauli eigenvalue $z=1-2x=-s$, the SDK maps

```latex
$$
E(s)=c+\sum_i h_i s_i+\sum_{i<j}J_{ij}s_i s_j
\quad\longrightarrow\quad
H=cI-\sum_i h_i Z_i+\sum_{i<j}J_{ij}Z_iZ_j.
$$
```

For $U_C(\gamma)=e^{-i\gamma H}$ and $U_M(\beta)=e^{-i\beta\sum_iX_i}$, each layer applies `RZ(-2 * gamma * h_i)`, `RZZ(2 * gamma * J_ij)`, and `RX(2 * beta)`. The constant contributes only a global phase and is retained in sampled energy evaluation rather than emitted as a gate.

```python
algorithm = QAOA(
    reps=2,
    parameterization="standard",
    optimizer="cobyla",
    max_iterations=100,
)
```

The supported named optimizers are `"cobyla"`, `"spsa"`, `"nelder_mead"`, and `"powell"`; these call the pinned QpiAI Quantum SDK implementations. A QAOA custom optimizer receives `(objective, initial_parameters, max_iterations)` and returns `(parameters, value)` or `(parameters, value, info)`.

### Multi-angle QAOA

`parameterization="multi_angle"` gives every cost generator and mixer generator an independent angle in each layer. The stable order is, per layer: increasing-qubit Z fields, lexicographically ordered ZZ couplings, then increasing-qubit X or warm-start generators; an `XYMixer` instead uses its stable edge order. Each XY exchange generator shares one angle across its paired XX and YY rotations.

```python
algorithm = QAOA(reps=2, parameterization="multi_angle")
```

### CVaR

The [CVaR aggregation approach of Barkoutsos et al.](https://arxiv.org/abs/1907.04769) replaces the sampled mean with a lower-tail objective.

`CVaR(alpha=alpha)` averages the lowest canonical minimization-energy probability mass of size $\alpha$, including a fractional boundary bucket when needed. `alpha=1` is ordinary expectation aggregation. CVaR applies to QAOA, SamplingVQE, and the QAOA stages inside RecursiveQAOA. Generic estimator VQE does not expose it, and ADAPT-QAOA retains the expected-energy objective required by its commutator-gradient selection rule.

```python
from qpiai_opt.quantum import CVaR

algorithm = QAOA(aggregation=CVaR(alpha=0.25))
```

### Warm start

Warm-start QAOA prepares the variational state from a continuous relaxation; see [Egger, Marecek, and Woerner](https://arxiv.org/abs/2009.10095).

`WarmStart` accepts a relaxed binary vector in $[0,1]^n$ or computes a bounded continuous relaxation with SciPy L-BFGS-B. That default relaxation is local and nonconvex; diagnostics report its method, objective, status, and `relaxation_global=False`. Values are clipped to $[\epsilon,1-\epsilon]$, then qubit $i$ is prepared with $R_Y(\theta_i)$ where $\theta_i=2\arcsin\sqrt{c_i}$.

The implemented tilted mixer is $H_M=\sum_i(\sin\theta_i X_i+\cos\theta_i Z_i)$, which differs from the negative-Hamiltonian convention in the warm-start literature only by $\beta\mapsto-\beta$. Its circuit sequence is `RY(-theta_i)`, `RZ(2 * beta_i)`, `RY(theta_i)`. For $c_i>1/2$, the circuit applies the same operations with $1-c_i$ between X gates, which gives the same state and mixer and keeps probabilities near one accurate. The prepared state is an eigenstate of this mixer, and `epsilon=0.5` gives the uniform superposition and X mixer of standard QAOA.

```python
from qpiai_opt.quantum import WarmStart

algorithm = QAOA(
    reps=2,
    parameterization="multi_angle",
    warm_start=WarmStart(epsilon=0.25),
    aggregation=CVaR(alpha=0.2),
)
```

Warm start cannot be combined with an explicit initial state, `XYMixer`, or custom mixer because those choices define conflicting preparation or mixing semantics.

### Fixed-Hamming-weight and one-hot mixing

`XYMixer` applies an ordered product of XX and YY exchange rotations on each disjoint group. Every exchange preserves that group's Hamming weight, so a one-hot initial state remains one-hot. `topology="ring"` and `topology="full"` are supported. Rotations on overlapping edges do not all commute; the mixer unitary follows the specified product order.

```python
from qpiai_opt.quantum import XYMixer

algorithm = QAOA(
    initial_state=[1, 0, 0, 0],
    mixer=XYMixer(groups=[[0, 1, 2, 3]], topology="ring"),
)
```

Groups must be disjoint and contain at least two valid qubit indices. The SDK validates the supplied basis-state length and values but does not infer arbitrary source constraints or synthesize mixers for them. A custom initial-state `Circuit` may be supplied without measurements. A custom mixer callable receives `(circuit, beta, layer)` and must mutate that same circuit; it may return `None` or the same circuit. Custom mixers use standard shared-angle parameterization because their independent generator count cannot be inferred safely.

## VQE and SamplingVQE

`VQE` uses `qpiai_quantum.VQESolver` for ansatz construction, Pauli grouping, basis-rotation measurement, and variational optimization. Built-in ansätze are `"standard"`, `"hardware_efficient"`, and `"two_local"`; a `Circuit` or callable ansatz is also accepted. In a custom ansatz, the optimizer adjusts only the gate angles marked with `qpiai_quantum.algorithms.opt.parameterize`; unmarked angles stay fixed, and an ansatz with no marked angle is rejected. Locally, VQE evaluates each energy exactly from the simulator statevector, and `QuantumRun.shots` sets the size of the final measured distribution. On the platform, every energy is estimated from measured samples with `QuantumRun.shots` shots per circuit.

```python
from qpiai_opt.quantum import QubitHamiltonian, VQE

hamiltonian = QubitHamiltonian(
    [
        ([(0, "Z")], -1.0),
        ([(1, "X")], 0.7),
        ([(0, "X"), (1, "X")], 0.2),
    ]
)
result = solve(hamiltonian, algorithm=VQE(ansatz="hardware_efficient"))
```

VQE on a generic `QubitHamiltonian` returns an eigenvalue estimate. For QUBO or Ising input, it converts through the canonical Hamiltonian map, evaluates measured bitstrings using source-model metadata when present, and returns the best observed source-feasible candidate. The variational energy is recorded in `result.quantum.algorithm_metadata["variational_energy"]`; the top-level `eigenvalue` field is reserved for generic Hamiltonian results.

`SamplingVQE` uses the same QpiAI Quantum SDK ansatz machinery but optimizes expectation or CVaR from computational-basis samples. It accepts explicit QUBO, Ising, and diagonal Pauli Hamiltonians of any locality. It rejects every X or Y term because a basis sample does not define that term's objective value.

```python
from qpiai_opt.quantum import SamplingVQE

result = solve(
    qubo,
    algorithm=SamplingVQE(
        ansatz="hardware_efficient",
        optimizer="spsa",
        aggregation=CVaR(alpha=0.25),
    ),
)
```

## Recursive QAOA

RecursiveQAOA needs a compatible native local runtime for its exact residual solve; a missing runtime prevents the algorithm from starting, before any circuit submission. Local and QCloud-simulator runs use the QCloud credential for that solve, and no Opt `Client` is required, including for a zero-stage local run that consists entirely of the exact residual. A QPU run through QpiAI Opt solves its residual under the Opt `Client`'s key, with no QCloud login.

`RecursiveQAOA` repeatedly solves the current Ising problem, estimates pair correlations from the final optimized-stage samples, selects the strongest disjoint relations $s_i=r s_j$, substitutes them exactly, and records the complete reconstruction chain. It ranks correlations by their integer counts, resolving exact ties by the original indices of the eliminated and retained variables. It continues through zero correlations rather than stopping with an oversized residual. Reduction stops only when the residual is at or below `min_variables` and satisfies the local exact solver's limits on active variables and enumeration work; it may therefore reduce below the requested threshold. That solver finds the exact residual optimum before the full source assignment is reconstructed. When a residual coefficient rounds in binary64, the SDK enumerates the residual in exact integer arithmetic under the same limits, and raises `ValueError` if the residual exceeds them.

```python
from qpiai_opt.quantum import RecursiveQAOA

result = solve(
    qubo,
    algorithm=RecursiveQAOA(
        qaoa=QAOA(reps=1, optimizer="spsa"),
        min_variables=10,
        eliminations_per_step=1,
    ),
)
```

The inner QAOA must use its default initial state, X mixer, and stage-local initial parameters because register size changes after every reduction. Multi-angle parameterization and CVaR remain valid. The exact residual solve does not prove the original optimum because the preceding correlation relations are heuristic; the final guarantee remains `best_found`.

If the initial problem already satisfies the exact-residual threshold, local execution performs no QAOA stage and diagnostics name the `qpiai-opt` exact Ising backend explicitly. A zero-stage platform request is rejected because it would execute no circuits. Lower `min_variables` when a QAOA reduction stage is intended.

## ADAPT-QAOA

`ADAPTQAOA` implements the iterative mechanism of [Zhu et al.](https://arxiv.org/abs/2005.10258). At layer $k$, it appends a trial cost evolution with `selection_gamma` (default `0.01`), evaluates each component $-i\langle\psi|e^{i\gamma H}[H,A_j]e^{-i\gamma H}|\psi\rangle$, stops when the Euclidean gradient norm is below `gradient_tolerance`, otherwise appends the largest-magnitude operator, and jointly optimizes every accumulated cost and mixer angle. A sampled gradient step shares measurements across operators that use the same basis on the prepared state.

The `"single"` pool contains each $X_i$, each $Y_i$, $\sum_iX_i$, and $\sum_iY_i$. The `"multi"` pool adds every two-qubit Pauli product $B_iC_j$ for $B,C\in\{X,Y,Z\}$ and $i<j$. A custom pool is a sequence of Pauli strings such as `[[(0, "X"), (1, "Y")], [(2, "Z")]]`. The local selector evaluates commutator expectations exactly from the QpiAI Quantum SDK statevector simulator; platform selection groups compatible Pauli measurements and estimates them from measured samples.

```python
from qpiai_opt.quantum import ADAPTQAOA

result = solve(
    qubo,
    algorithm=ADAPTQAOA(
        operator_pool="single",
        optimizer="nelder_mead",
        max_layers=10,
        gradient_tolerance=1e-3,
    ),
)
```

ADAPT-QAOA and RecursiveQAOA have no single static pre-run circuit. Their final/stage circuit metrics and adaptive metadata are available only after execution.

## Hamiltonian conversion and circuit inspection

`convert(problem, "QUBIT_HAMILTONIAN")` accepts QUBO or Ising input and preserves isolated variables through explicit Hamiltonian metadata. Reverse conversion to Ising accepts only real identity, Z, and ZZ terms; X, Y, repeated-qubit terms, locality above two, nonfinite coefficients, and malformed operators fail explicitly.

```python
from qpiai_opt.opt_solvers import convert, inspect

ising = convert(qubo, "ISING")
hamiltonian = convert(ising, "QUBIT_HAMILTONIAN")
restored = convert(hamiltonian, "ISING")
report = inspect(ising, algorithm=QAOA(reps=2))
```

`build_circuit()` constructs only a numeric logical circuit. It never authenticates, executes, or submits a job. Explicit parameters or an algorithm `initial_point` are required because the supplied circuit type is numeric rather than symbolically bindable.

```python
from qpiai_opt.quantum import build_circuit

circuit = build_circuit(
    qubo,
    algorithm=QAOA(reps=2),
    parameters=[0.1, 0.2, 0.3, 0.4],
)
print(circuit.depth())
print(circuit.size())
print(circuit.list_gates())
print(circuit.to_qasm())
circuit.show()
```

`inspect(problem, algorithm=...)` reports qubits, Hamiltonian term counts and locality, diagonal status, compatibility, parameter count, mixer, aggregation, ansatz or adaptive-pool settings, and logical circuit metrics when a static circuit exists. This includes a zero-bound numeric ansatz circuit for VQE and SamplingVQE inspection. Circuit depth, size, and gate counts are logical pre-routing metrics, not native physical-QPU metrics.

## Results and automation

Gate-based optimization algorithms return the Pydantic `QuantumResult` type. Optimization-origin results use normal `objective`, `solution`, and `variable_assignment` fields when the selected sample is source-feasible; QUBO solutions are binary and Ising solutions are spins. `result.info()` returns `QuantumSolveInfo`; heuristic methods always report `optimality_proven=False` and never upgrade a sample to a proof.

### Sample selection

`QuantumRun(sample_selection=...)` chooses which measured sample becomes the result. It changes nothing about sampling, shots, parameters, the optimizer, or convergence.

- `"best"` (default) takes the best source objective, in its MIN/MAX direction, among the source-feasible samples observed across the whole run, variational and final measurements alike. RecursiveQAOA also compares its reconstructed exact-residual candidate, which was solved rather than sampled. The chosen sample need not be the modal final bitstring or the sample with lowest compiled penalty energy.
- `"most_likely"` takes the bitstring measured most often by the final optimized circuit, from that circuit's distribution alone. Its frequency is an empirical count over the final shots, not the exact state probability.

```python
result = solve(
    qubo,
    algorithm=QAOA(reps=2),
    execution=QuantumRun(shots=4096, seed=7, sample_selection="most_likely"),
)
print(result.quantum.most_likely_sample)
print(result.quantum.best_sample)
```

Both candidates are reported whatever the selection, as `QuantumSample` objects: `best_sample` counts and probabilities refer to the accumulated candidate population, and `most_likely_sample` counts and probabilities to the final circuit's distribution. Ties go to the lexicographically smallest bitstring. `best_sample` is `None` when no feasible sample was observed, which does not prove the problem infeasible. When the most likely sample violates a source constraint, `solution`, `objective`, and `variable_assignment` are `None` while `most_likely_sample` keeps the modal bitstring, its objective, and `feasible=False`; the SDK does not fall back to another sample. The guarantee in `result.info()` is `best_found` for a best-observed solution or a most likely sample that ties it, `feasible_only` for a feasible most likely sample that is worse, and `none` when no usable solution was selected.

`"most_likely"` applies to QUBO and Ising inputs. RecursiveQAOA measures only reduced problems and has no final full-register distribution, and a `QubitHamiltonian` input has no source solution to select, so both raise `CapabilityError` for it; their `most_likely_sample` is `None`.

`result.quantum` is a validated `QuantumDiagnostics` object containing the backend, shots, optimizer evaluations and iterations, optimized parameters, objective and parameter histories, counts, accumulated `QuantumSample` candidates, the best and most likely samples, job identifiers and execution metadata when returned, logical circuit metrics, explicit representation transformations, and algorithm-specific metadata. Candidate probabilities describe the observations represented by that diagnostics object. For QAOA, VQE, SamplingVQE, and ADAPT-QAOA, `quantum.counts` is the final circuit distribution. For RecursiveQAOA it aggregates full-register samples reconstructed from every QAOA stage; the exact residual candidate is recorded separately in `algorithm_metadata` because it was not sampled.

Optimizer histories contain variational or aggregate energies. Their constants, minimizing sign, and compiled penalties can differ from the restored source objective. RecursiveQAOA histories also span different reduced problems. The [algorithm metadata reference](api-quantum.md#algorithm-metadata) defines the energy offsets, reduction records, and diagnostic fields for each algorithm.

```python
diagnostics = result.quantum
print(result.objective, result.variable_assignment)
print(diagnostics.optimized_parameters)
print(diagnostics.counts)
print(result.info().model_dump(mode="json"))
```

`schemas()` includes `quantum_run`, `quantum_cvar`, `quantum_warm_start`, `quantum_xy_mixer`, `quantum_sample`, `quantum_logical_circuit`, `quantum_diagnostics`, `quantum_result`, and `quantum_solve_info`. The `solve_result` union includes `QuantumResult` for result validation across execution routes. Credentials, authentication state, and circuit implementations remain in the executing application. Gate-based optimization uses blocking `solve()`; optimization `submit`, `status`, `result`, and `cancel` manage platform jobs for calls without `algorithm`.

Gate-based optimization results use the common `solver_time_s` and `compute_time_s` fields. Here the solver duration is elapsed time in the SDK's variational/adaptive algorithm, including its circuit evaluations; compute time also includes input preparation and result construction. This is a multi-circuit workflow, so the common `job_id` field is `None`: the circuit jobs are listed in `quantum.job_ids`, which hold QCloud job IDs for QCloud simulation and Opt job IDs for QPU runs. `problem_id` is the problem a QPU run registered, and `None` otherwise. `solve_info` retains `QuantumSolveInfo` in ordinary Python and JSON dumps.

`model.compile(target="ISING")` returns the native `IsingProblem` accepted by gate-based optimization routing and retains source decoding. `model.to_ising_dict()` and `convert(problem, "ISING")` return the equivalent mathematical dictionary; gate-based optimization circuit construction and execution accept that documented dictionary form too. `convert(hubo_problem, "QUBIT_HAMILTONIAN")` preserves higher-locality Z products. QAOA-family algorithms still require identity/Z/ZZ inputs; SamplingVQE supports diagonal higher-locality terms, while generic VQE also supports X/Y terms. Hamiltonian IR preserves real Pauli terms, register size, names, and source-sense metadata.
