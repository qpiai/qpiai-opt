# Automation and agent workflows

Start here when a script, service, or agent has to solve an optimization problem with QpiAI Opt. The guide goes from a stated problem to a checked answer and names the page to open at each step. Those pages define every signature, option, and field.

## Rules

1. Local solving is free. `mode="platform"`, `submit()`, `allow_platform=True`, and runs on a QPU or QCloud simulator can consume credits. Use them only when the caller has authorized the cost.
2. Let the caller choose the QPU, QCloud simulator, hardware, or solver tier. If none was chosen, solve locally.
3. Ask for missing data. Do not invent bounds, coefficients, capacities, or penalty weights.
4. Check every result before using it. A returned solution can be infeasible, and a feasible one is not necessarily optimal.
5. Submit a platform job once. After a timeout or a lost connection, look for the existing job before submitting again.
6. Read API keys from the environment or a secret store. Keep them out of code, logs, saved models, and results.

## Set up

Python 3.11–3.14 is required. Install the package and confirm the version; this guide applies to 1.1.1 and later.

```bash
python -m pip install qpiai-opt
python -c "from importlib.metadata import version; print(version('qpiai-opt'))"
```

| Work | Credential |
| --- | --- |
| Building, inspecting, converting, and checking models | None |
| Local solving, platform jobs, and QPU runs | Opt API key from [QpiAI Opt](https://opt.qpiai.tech/), passed to `Client(api_key=...)` |
| Gate-based algorithms on the local simulator or a QCloud simulator | QCloud API key from [QpiAI QCloud](https://qcloud.qpiai.tech/), passed to `QpiAIQuantumAuth.login(api_key=...)` |

Registration and both keys are free. The SDK does not read environment variables itself. The examples use `QPIAI_OPT_API_KEY` and `QPIAI_QCLOUD_API_KEY`. Local solving needs an internet connection because the key is verified before each solve.

## Procedure

### 1. State the problem

Write down the decisions, the domain and bounds of each one, the objective and whether it is minimized or maximized, every constraint, and the units. Then settle what the caller needs: a proven optimum or a good feasible solution, and by when.

### 2. Choose a template or build a model

Look for the problem in the [template catalogue](docs/templates.md#catalogue) first. It covers 57 problems, including routing, scheduling, assignment, packing, network flow, and partitioning. A template takes the problem data, builds a correct model, and returns the answer in the terms of the problem.

If no template fits, build a `Model` and let its structure decide the class:

| Problem | Class | Guide |
| --- | --- | --- |
| Linear objective and constraints, continuous variables | LP | [LP and MILP](docs/milp-modeller.md) |
| The same with integer or binary variables, logical conditions, or SOS constraints | MILP | [LP and MILP](docs/milp-modeller.md) |
| Convex quadratic objective, continuous variables, linear constraints | QP | [QP](docs/qp-modeller.md) |
| Quadratic objective in binary variables | QUBO | [QUBO](docs/qubo-modeller.md) |
| Polynomial of degree three or higher in binary variables | HUBO | [HUBO](docs/hubo-modeller.md) |
| Fields and pair couplings between spins | Ising | [Ising](docs/ising-modeller.md) |

Prefer LP or MILP when the problem can be written that way, since those solvers can prove optimality. Use QUBO, HUBO, or Ising when the problem is naturally a polynomial in binary or spin variables, or when the caller wants annealing or a gate-based algorithm. An existing `.lp` or `.mps` file, plain or gzip, can be passed to `solve()` as a path.

Mixed-integer quadratic, quadratically constrained, conic, and general nonlinear problems are not supported. Report that, or reformulate with the caller's agreement, for example with a [piecewise-linear approximation](docs/piecewise-linear.md).

### 3. Inspect the model

```python
from qpiai_opt.opt_modeller import Integer, Model
from qpiai_opt.opt_solvers import LOCAL_LIMITS, inspect

chairs = Integer("chairs", 0, 40)
tables = Integer("tables", 0, 20)

model = Model("workshop")
model.maximize(45 * chairs + 80 * tables)
model.add_constraint(5 * chairs + 20 * tables <= 400, label="wood")
model.add_constraint(10 * chairs + 15 * tables <= 450, label="labour")

report = inspect(model)
print(report["problem_class"])  # "MILP"
print(report["metrics"]["variables"])  # 2
print(LOCAL_LIMITS["MILP"]["variables"])  # 20000
```

`inspect()` validates the model and raises on invalid input. Confirm that `problem_class` is the class you intended, and compare the [`metrics`](docs/api-solvers.md#inspection-metrics) with [`LOCAL_LIMITS`](docs/local-solving.md#structural-limits). Inspection does not test whether a feasible solution exists. `print(model.summary())` lists the objective, domains, and constraints for comparison with the problem statement.

### 4. Choose where to run

| Run on | Call | Can consume credits |
| --- | --- | --- |
| Local solver (default) | `solve(problem, client=client)` | No |
| Local solver, then the platform if a local limit is exceeded | `solve(problem, mode="auto", allow_platform=True, client=client)` | Yes |
| QpiAI Platform | `solve(problem, mode="platform", client=client)` | Yes |
| Local quantum simulator | `solve(problem, algorithm=algorithm, execution=QuantumRun(...))` | No |
| QPU | `solve(problem, mode="platform", client=client, hardware="qpu", algorithm=algorithm, execution=QuantumRun(device_name=...))` | Yes |
| QCloud simulator | `solve(problem, mode="platform", algorithm=algorithm, execution=QuantumRun(device_name=...))` | Yes |

A template's `solve()` method takes the same keywords. QP runs only on the local solver. Time limits, annealing reads, seeds, and platform hardware are described under [local options](docs/local-solving.md#local-options) and [platform hardware and tier](docs/local-solving.md#platform-hardware-and-tier). An option that does not apply to the problem class raises an error.

Gate-based algorithms accept QUBO and Ising problems and Hamiltonians, and need the `quantum` extra. Read [Gate-based optimization](docs/quantum-optimization.md) before using one.

### 5. Solve and check

```python
import os

from qpiai_opt.opt_solvers import Client, feasibility, solve

client = Client(api_key=os.environ["QPIAI_OPT_API_KEY"])
result = solve(model, client=client)
info = result.info()

if info.has_usable_solution:
    if result.problem_class in {"LP", "MILP", "QP"}:
        values = result.solution
    else:
        values = result.variable_assignment
    check = feasibility(model, values)
    print(check["feasible"])  # True
    print(check["objective"])  # 2200.0
    print(values)  # {"chairs": 24.0, "tables": 14.0}
    print(info.guarantee)  # "global_optimum"
else:
    print(info.termination)
```

`feasibility()` evaluates the original constraints and objective independently of the solver. Use the fields of `info` to decide what may be claimed:

| Result | Report |
| --- | --- |
| `has_usable_solution` is `False` | No solution. Give `termination`, such as `"infeasible"`, `"unbounded"`, or `"limit_reached"`. |
| `optimality_proven` is `True` | Optimal solution. |
| `has_usable_solution` is `True` and `optimality_proven` is not | Best solution found. Do not call it optimal. |

With a template, check `solution.feasible` and `solution.violations`, then read `solution.result.info()` in the same way. `solve()` on a template raises `RuntimeError` when there is no solution to decode.

### 6. Return the answer

Give the decisions by name, the objective with its unit, whether optimality was proven, and the problem class and execution mode. For platform work, add `job_id`, `problem_id`, and `credits_used`. `result.model_dump(mode="json")` is the complete record, and `type(result).model_validate(record)` restores it. The [result contract](docs/local-solving.md#completed-result-contract) defines every field.

## Run a platform job without waiting

`solve(..., mode="platform")` waits for the result. To submit now and collect later, use the four job operations. They do not support gate-based algorithms.

```python
import time

from qpiai_opt.opt_solvers import result, status, submit

job = submit(model, client=client)
job_id = job["job_id"]  # store this with job["problem_id"] and the model

while (state := status(client, job_id))["status"] in {"pending", "running"}:
    time.sleep(10)

if state["status"] == "completed":
    platform_result = result(client, job_id, problem=model)
else:
    print(state["status"], state["error"])
```

Pass the same `problem` to `result()` that was submitted. It maps the platform's answer back to the variable names and objective of the model, and raises `ValueError` if the problem differs from the one registered for the job. Without `problem`, `result()` returns the raw payload. `cancel(client, job_id)` requests cancellation, and `status()` shows when the job has stopped. The references for [`submit`](docs/api-solvers.md#function-submit), [`status`](docs/api-solvers.md#function-status), [`result`](docs/api-solvers.md#function-result), and [`cancel`](docs/api-solvers.md#function-cancel) list the returned fields and errors.

## Pass models between processes

Models and problems serialize to a versioned JSON document, the [canonical IR](docs/model-ir.md). `schemas()` returns JSON schemas for requests, problems, and results, which suit tool definitions and request validation.

```python
from qpiai_opt.opt_modeller import from_ir, to_ir
from qpiai_opt.opt_solvers import solve

request = {"problem_ir": to_ir(model), "mode": "local", "time_limit": 30}

problem = from_ir(request["problem_ir"])
options = {key: value for key, value in request.items() if key != "problem_ir"}
received = solve(problem, client=client, **options)
```

Validate the request against `schemas()["solve_request"]` before decoding it. The schema rejects unknown fields. For a native QPU solve, set `mode="platform"` and `hardware="qpu"`. Pass the algorithm name and its settings in `algorithm`, such as `{"name": "QAOA", "reps": 2}`. In `execution`, set `device_name` to a device listed by `client.list_solvers(hardware="qpu")` and set `sample_selection` if needed. The receiving process supplies its authenticated Opt `Client`. For the full field list, see [Request fields](docs/api-solvers.md#request-fields).

## Failure handling

| Failure | Action |
| --- | --- |
| `ValueError`, `TypeError`, `pydantic.ValidationError`, or a [modelling exception](docs/exceptions.md#modeller-exceptions) | Correct the input named in the message. Do not retry unchanged. |
| `LocalLimitExceeded` | Read `observed` and `limits`. Reduce the model, or ask whether the platform may be used. |
| `CapabilityError` | Choose one of `compatible_alternatives` that the caller's instructions allow. |
| `AuthenticationError` | Correct the key or the connection. Do not switch to another route. |
| Timeout or connection error during `submit()` or a platform `solve()` | The job may exist. Find it with `client.list_problem_jobs(problem_id)`, using the problem ID in the exception note, or with `client.list_jobs()`. Submit again only if there is none. |
| `TimeoutError` while waiting for a job | The job is still running. Keep its ID and check `status()` later. |
| `JobFailedError` or `JobCancelledError` | There is no solution. Report the job ID and the platform's message. |
| `APIError` about a plan, tier, credits, or a device under maintenance | Report the message. Do not move the job to another tier or device without the caller's decision. |
| An error during a QPU run | Completed circuit jobs may have been charged. Report the problem ID and job IDs from the exception note. |

An infeasible LP or MILP is a result, not an exception: `info.termination` is `"infeasible"`. Review the constraints with the caller instead of relaxing them. See [platform retry policy](docs/platform-client.md#failure-and-retry-policy) and the [exception reference](docs/exceptions.md).

## Where to look

Open a page when the task needs it. In the published site, [llms.txt](https://opt-docs.qpiai.tech/llms.txt) lists all pages in Markdown.

| When the task is to | Read |
| --- | --- |
| Solve a known problem type | [Problem templates](docs/templates.md), then the class in the [combinatorial](docs/api-templates.md) or [industrial](docs/api-templates-industrial.md) reference |
| Build arrays of variables, update data, or solve a model repeatedly | [Modelling workflows](docs/modelling-workflows.md) |
| Look up a variable, constraint, or `Model` method | [Modeller API](docs/api-modeller.md) |
| Set solver options or read a result | [Local solving and routing](docs/local-solving.md), [solver API](docs/api-solvers.md) |
| Configure a platform solver | [QUBO](docs/qubo-solver.md), [HUBO](docs/hubo-solver.md), or [MILP](docs/milp-solver.md) solver guide |
| Manage jobs, workspaces, or credits | [Platform client](docs/platform-client.md) |
| Run QAOA, VQE, or another gate-based algorithm | [Gate-based optimization](docs/quantum-optimization.md), [API](docs/api-quantum.md) |
| Convert between QUBO, HUBO, Ising, MILP, and OMMX | [Conversion routes](docs/api-solvers.md#conversion-routes) |
| Read or write LP, MPS, or another package's format | [Interoperability](docs/interoperability.md), [representation utilities](docs/api-formats.md) |
| Find where a name is imported from | [Public API index](docs/public-api.md) |

## Before returning a result

- The model matches the problem statement: sense, domains, bounds, units, and every constraint.
- `feasibility()` or `solution.feasible` is `True` for the values being returned.
- The answer is called optimal only if `optimality_proven` is `True`.
- Any credits used were authorized, and the job IDs are in the report.
- No API key appears in the output.
