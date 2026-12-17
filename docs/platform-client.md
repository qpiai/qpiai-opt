# Platform client

`qpiai_opt.opt_solvers.Client` is the authenticated interface to QpiAI Opt Platform records and job execution. Use it for discovery, scheduling, monitoring, storage, or administrative problem and job operations.

Direct solver constructors accept either their normal `api_key` arguments or an initialized `Client` instance. Arbitrary client-like objects are not part of the public contract.

## Construction

Register for a free Opt API key at [QpiAI Opt](https://opt.qpiai.tech/), then supply it to `Client` from your application's secret store.

```python
import os

from qpiai_opt.opt_solvers import Client

client = Client(
    api_key=os.environ["QPIAI_OPT_API_KEY"],
    experiment_name="Default Experiment",
    base_url="https://opt-server.qpiai.tech/api",
    timeout=60,
)
```

| Argument | Meaning |
| --- | --- |
| `api_key` | Required non-empty API key. Regular requests send it as `X-Secret-Token`. |
| `experiment_id` | Optional client-wide experiment ID. It takes precedence over a name. |
| `experiment_name` | Client-wide exact experiment name. Defaults to `Default Experiment`. |
| `base_url` | HTTP(S) platform API root. Queries and fragments are rejected. |
| `timeout` | Default positive finite timeout for each HTTP request, in seconds. |
| `session` | Optional `requests.Session` for custom connection pooling or transport configuration. |

When a caller supplies a `requests.Session`, the caller owns its lifecycle. The current `Client` has no context-manager or `close()` method and does not close a supplied session. A client-created session is retained for the `Client` object's lifetime.

Construction validates local configuration without contacting the platform. API keys are stripped and must be nonempty; this check does not prove that a key is accepted. Entity IDs used in URL paths are stripped strings containing only ASCII letters, digits, `.`, `_`, `-`, or `~`, and cannot be `.` or `..`. Names, roles, email selectors, and search values use the nonempty-string rule rather than this path-ID grammar. The server enforces role, membership, and account permissions.

## Authentication and account operations

```python
verification = client.verify_api_key()
user = client.me()
token_record = client.get_api_key()
```

| Method | Return |
| --- | --- |
| `verify_api_key(api_key=None)` | Raw verification dictionary from the platform. The optional key is verified without changing `client.api_key`. |
| `me(timeout=None)` | Authenticated-user dictionary. The SDK removes the subscription plan's price fields (`amount`, `currency_prices`, `gst_amount`, `price_per_seat`, `price_per_seat_currency_prices`, `total_prices`) from the returned copy. |
| `get_api_key()` | Raw access-token record. |
| `regenerate_api_key()` | Raw new-token record. |
| `health()` | Checks authenticated `/users/me` with a five-second request timeout; returns `True` for a successful HTTP status or `False` on request/API failure. |

Token-returning dictionaries can contain secret material. Do not log, commit, or attach them to exception telemetry.

Methods returning JSON records validate the response's required object or array shape. Object endpoints reject arrays and scalars, list endpoints reject objects, and invalid JSON raises `APIError` with the HTTP status when available. A missing nested object, such as the storage record of an upload, also raises `APIError`.

## Organizations and collaboration

The API key authorizes the operations below according to the caller's role. Creating an organization and listing all organizations are not available through the client.

### Organization and invitations

| Method | Return |
|---|---|
| `get_organization(organization_id)` | `Organization`, including `.users` when supplied |
| `update_organization(organization_id, name=...)`, `delete_organization(organization_id)` | confirmation dictionary; server role checks apply |
| `invite_member(organization_id, email=..., role=...)` | invitation result dictionary |
| `invite_members(organization_id, users)` | bulk result; nonempty list of `{email, role}` |
| `list_invitations(organization_id)` | `list[Invitation]` |
| `cancel_invitation(invitation_id)` | confirmation dictionary |
| `update_member_role(organization_id, user_id, role=...)` | confirmation dictionary |
| `can_invite_members(organization_id)` | seat/permission dictionary |
| `get_organization_statistics(organization_id)` | statistics dictionary |
| `get_organization_compute_resources(organization_id)` | `list[ComputeResource]` |

Identifiers, email, and role must be nonempty strings. Valid roles and authorization remain server policy.

Bulk invitations require an actual nonempty list of dictionaries, each containing exactly `email` and `role`. Unknown fields are rejected. All entries are validated before the invitation request. A successful response is the server's acknowledgement dictionary; the client does not infer a per-member outcome beyond that payload.

### Workspaces

| Method | Return / behaviour |
|---|---|
| `create_workspace(organization_id, name=..., description="")` | `Workspace`; the authenticated user is sent as the required owner |
| `get_workspace`, `update_workspace`, `delete_workspace` | `Workspace`, `Workspace`, confirmation dictionary |
| `list_workspaces(organization_id, page=1, page_size=10)` | Pagination response with `.workspaces` and `.pagination` |
| `list_my_workspaces(page=1, page_size=10, search=None)` | Pagination response with `.workspaces`, `.pagination`, and optional `.summary` |
| `list_workspace_members(id)` | `list[UserSummary]` |
| `add_workspace_member(id, user_id=... \| email=...)` | exactly one selector is required |
| `add_workspace_members(id, emails)` | bulk result for a nonempty email list |
| `remove_workspace_member(id, user_id)` | confirmation dictionary |

Bulk workspace membership accepts an actual nonempty `list[str]` of nonempty stripped email selectors. Single-member workspace and project calls require exactly one of `user_id` or `email`; supplying both, neither, or an empty supplied value fails validation.

### Projects and experiments

| Method | Return / behaviour |
|---|---|
| `create_project(workspace_id, name=..., description="")` | `Project`; server assigns authenticated owner |
| `get_project`, `update_project`, `delete_project` | `Project`, `Project`, confirmation dictionary |
| `list_projects(workspace_id, page=1, page_size=10, search=None)` | Pagination response with `.projects` and `.pagination` |
| `list_my_projects(page=1, page_size=10)` | Pagination response with `.projects` and `.pagination` |
| `list_project_members`, `add_project_member`, `remove_project_member` | member list / confirmation; add accepts exactly one of user ID or email |
| `create_experiment(project_id, name=..., description="")` | `Experiment`; the authenticated user is sent as the required owner |
| `get_experiment`, `update_experiment`, `delete_experiment` | `Experiment`, `Experiment`, confirmation dictionary |
| `list_experiments(project_id, page=1, page_size=10, search=None)` | Pagination response with `.experiments` and `.pagination` |
| `list_my_experiments(page=1, page_size=10)` | Pagination response with `.experiments` and `.pagination` |
| `list_workspace_experiments(workspace_id, page=1, page_size=10)` | Pagination response with `.experiments` and `.pagination` |
| `list_experiment_members`, `add_experiment_member`, `remove_experiment_member` | member list / confirmation; experiment add uses user ID |
| `associate_compute_resource(experiment_id, compute_resource_id)` | confirmation dictionary |

Pagination values are strict positive integers. Optional search strings must be nonempty when provided. Entity identifiers are exposed as `id`.

Create/update `description` accepts any string, including the default `""`. Updates to workspaces, projects, and experiments send both `name` and `description`; omitting `description` therefore requests the empty string rather than retaining the previous description. These updates fetch the current typed record first, merge the returned update payload, and return the validated record. The merge does not make the operation atomic against concurrent server changes.

Collection records use `None` for optional data that a list operation does not supply. In particular, membership summaries can omit `status` and `organization_id`, and experiments returned by `list_my_experiments()` can omit `workspace_id`. Supplied text remains validated as nonempty.

## Experiment selection

Every submitted job requires an experiment ID. Selection order is:

1. `experiment_id` passed to the operation;
2. `experiment_name` passed to the operation;
3. client-wide `experiment_id`;
4. client-wide `experiment_name`;
5. exact `Default Experiment`.

```python
experiment_id = client.resolve_experiment("Benchmarks")
```

`resolve_experiment()` requests an exact name within the authenticated organization. The experiment must already exist; an unknown name raises `APIError`. Use `create_experiment()` to create one. Successful resolutions are cached by name on the client. A missing `experiment_id` in the lookup response raises `APIError`.

## Problems

```python
problem = client.create_problem(
    {
        "name": "External problem",
        "method": "QUBO",
        "qubo_dict": {"0,0": -1.0},
        "num_variables": 1,
        "max_evaluations": 1000,
    }
)

same_problem = client.get_problem(problem.id)
page = client.list_problems(page=1, page_size=20)
updated = client.update_problem(problem.id, {"name": "Renamed problem"})
confirmation = client.delete_problem(problem.id)
```

`create_problem()` requires a dictionary with non-empty `name` and `method`. Method-specific payload fields are passed to the platform, which requires a positive `max_evaluations` for QUBO problems. High-level solvers should be preferred for QUBO/HUBO/MILP creation because they validate and serialize those fields.

Returns:

- `create_problem()`, `get_problem()`, and `update_problem()` return `Problem`;
- `list_problems()` returns a pagination response containing `.problems` and `.pagination`;
- `delete_problem()` returns the platform confirmation dictionary.

Page and page size are strict positive integers.

## Advanced solver discovery and resource pinning

```python
resources = client.list_solvers(method="QUBO", active_only=True)
resource = client.get_solver(resources[0].id)
```

`list_solvers()` returns `list[ComputeResource]`. `method` filters by problem class, such as `"QUBO"`, `"HUBO"`, or `"MILP"`. `hardware="qpu"` returns the quantum devices; pass a device's `device_name` to `QuantumRun(device_name=...)` for [QPU execution](quantum-optimization.md#qpu-execution-on-qpiai-opt). The platform lists only devices that are in service, so a device under maintenance is absent and an empty list is a normal answer. CPU and GPU are solver tiers rather than separate resources, so `hardware="cpu"` and `"gpu"` are rejected here; choose them with `hardware=` when solving.

```python
for device in client.list_solvers(hardware="qpu"):
    print(device.device_name, device.backend_name, device.credits_per_second)
```

`active_only=True` retains resources whose status is `"active"` ignoring case. Resource availability and allocation can change between discovery and submission; a discovered record is not a reservation.

Most applications should skip this section and omit `compute_resource_id`. The platform selects an eligible resource from the submitted problem method. A compute-resource ID is an opaque platform UUID for a particular solver deployment; it is useful only when an advanced workflow must pin that specific deployment.

## Job submission and scheduling

High-level solvers package the class-specific payload. Direct submission is available when a problem already exists:

```python
submission = client.submit_job(
    problem.id,
    method="QUBO",
    experiment_name="Benchmarks",
)

pinned_submission = client.submit_job(
    problem.id,
    method="QUBO",
    experiment_name="Benchmarks",
    compute_resource_id=resource.id,
)

scheduled = client.schedule_job(
    problem.id,
    "2030-01-01T09:30:00+05:30",
    method="QUBO",
)
```

`hardware` (`"auto"`, `"cpu"`, or `"gpu"`) and `tier` (`"auto"` or a tier name such as `"T1"`) restrict where the platform runs a classical job; both default to the platform's own routing, and `"auto"` sends no restriction. A tier runs on one kind of hardware, so `tier="T5"` alone also fixes the hardware, and a `hardware` that does not match the tier is rejected. The platform decides whether the account may use the requested hardware or tier and rejects the job with `APIError` otherwise; the SDK never switches to another tier or retries. Tier names are not case-sensitive.

```python
gpu_submission = client.submit_job(problem.id, method="QUBO", hardware="gpu")
tier_submission = client.submit_job(problem.id, method="QUBO", tier="T2")
```

`scheduled_at` is an ISO 8601 string with an explicit timezone (a trailing `Z` is accepted) or a timezone-aware `datetime`. `schedule_job()` uses the dedicated scheduling endpoint, which requires the time to be at least 10 minutes in the future; an earlier time is rejected before the request. `schedule_job()` accepts the same `hardware` and `tier` arguments. Direct `submit_job(..., scheduled_at=...)` sets the platform scheduling fields; its time must be in the future, which is checked before the request.

Both methods return an acknowledgement with `.message`, optional `.expected_run_at`, and the new `.job`:

- `.message`: acknowledgement text;
- `.expected_run_at`: optional `datetime` parsed from the platform response;
- `.job`: the created `Job`.

Submission is nonblocking; the response contains the job state supplied by the platform.

`pinned_submission` places the discovered resource ID in the job request. Use an ID returned for the same `method`; omit it to let the platform choose.

## Reading and filtering jobs

```python
job = client.get_job(submission.job.id)

user_jobs = client.list_jobs(
    page=1,
    page_size=20,
    status="running",
    compute_resource_id=resource.id,
)
problem_jobs = client.list_problem_jobs(problem.id, page=1, page_size=20)
experiment_jobs = client.list_experiment_jobs(
    experiment_name="Benchmarks",
    page=1,
    page_size=20,
)
```

`get_job()` returns `Job`. List methods return a pagination response containing `.jobs`, `.pagination`, and optional aggregate execution/credit totals. `status` accepts `JobStatus.PENDING`, `RUNNING`, `COMPLETED`, `FAILED`, or `CANCELLED`, or the corresponding strings in any case. Each matches the platform's raw state of that name, so `"pending"` lists jobs awaiting dispatch now; `"scheduled"` lists jobs waiting for their scheduled time and `"cancel_requested"` jobs whose cancellation is in progress, which `normalized_status` reports as pending and running. Surrounding whitespace is ignored; `"unknown"` and other values are rejected. `compute_resource_id` must be a UUID.

`list_jobs()` also filters by `method` (such as `"QUBO"`), `tier` (such as `"T5"`; QPU jobs carry the tier `"QPU"`), and `search`, which matches part of a job's name or ID. The platform applies every filter before paging, and a page with no matches is empty:

```python
gpu_runs = client.list_jobs(method="QUBO", tier="T5", status="completed")
portfolio_runs = client.list_jobs(search="portfolio")
```

Job-list `period` filters use job creation time: `daily` starts at the current UTC day's boundary, `weekly` starts seven days before the request, and `monthly` starts one calendar month before the request. Omit `period` for all dates. The SDK ignores case and surrounding whitespace and rejects other values. `compute_resource_id` filters `list_jobs()` and `list_experiment_jobs()`. Each endpoint supports only its own filters, and the SDK rejects the others rather than ignore them: `list_problem_jobs()` accepts `page`, `page_size`, `period`, and `status`; `list_experiment_jobs()` adds `compute_resource_id`; only `list_jobs()` takes `method`, `tier`, and `search`. Job lists have no hardware filter.

## Credit usage and allocations

Platform usage charges are based on compute time (`compute_time_s`), not solver time (`solver_time_s`). Credit usage reports contain the service-recorded charges.

Credit information is read-only account information. A completed or retrieved `Job` exposes `credits_used` and `credits_reserved` when the platform supplies them. `ComputeResource.credits_per_second` is the resource's `usage_rate` in credits per billed second of job execution time: QPU jobs bill at this rate, and a classical job bills at its solver tier's own rate when the platform sets one for that tier, otherwise at this rate. Solver-tier rates are not available to API keys. Period reports and current allocations are available through the same authenticated client:

```python
job = client.get_job(submission.job.id)
job_credits = job.credits_used

usage = client.get_user_credit_usage(period="monthly")
usage_summary = (usage.used_credits, len(usage.jobs))

quota_balances = {
    quota.compute_resource_id: quota.remaining_credits
    for quota in client.get_user_quotas()
}
```

The methods are:

| Method | Return | Scope |
|---|---|---|
| `get_user_credit_usage(user_id=None, period="monthly", by_resource=False)` | `CreditUsage` or `CreditUsageByResource` | One user's usage |
| `get_workspace_credit_usage(workspace_id, period="monthly", by_resource=False)` | `CreditUsage` or `CreditUsageByResource` | A workspace the caller may access |
| `get_organization_credit_usage(organization_id=None, period="monthly", by_resource=False)` | `CreditUsage` or `CreditUsageByResource` | An organization the caller may access |
| `get_user_quotas(user_id=None)` | `list[CreditQuota]` | Per-resource user allocations |
| `get_workspace_quotas(workspace_id)` | `list[CreditQuota]` | Per-resource workspace allocations |
| `get_organization_quotas(organization_id=None)` | `list[CreditQuota]` | Per-resource organization allocations |

`period` accepts `daily`, `weekly`, `monthly`, or `yearly`. Set `by_resource=True` to receive one `CreditResourceUsage` record per compute resource; the SDK checks that those records add up to the report total. `CreditUsage.jobs` contains typed job identifiers, statuses, resource names, execution times, and credits used when present.

For a quota, `capacity_credits` is the platform's enforceable allocation (`total_credits` for an organization quota, otherwise `allocated_credits`) and `remaining_credits` is that capacity minus `used_credits`. `remaining_credits` reports the balance before reservations. The platform also accounts for `reserved_credits` when deciding whether a new job can run. A quota with inconsistent values is rejected rather than presented as a misleading balance. Access to another user, workspace, or organization is still controlled by the platform; a request without access raises `APIError`.

Cancel a job with:

```python
confirmation = client.cancel_job(job.id)
```

This returns the platform dictionary. Cancellation is a request; read the job again or wait for a terminal state to confirm the final result.

## Server-Sent Events and waiting

```python
for event in client.stream_job(
    job.id,
    connect_timeout=10,
    read_timeout=30,
):
    event_record = (event.event, event.data)
```

`stream_job()` yields `SSEEvent`. Multi-line `data:` fields are joined with newlines. JSON data is decoded; other content remains a string. Its response is closed when the generator is exhausted, explicitly closed, or raises. Close the generator when stopping iteration early. Each `event_record` contains the event name and its decoded JSON value or text; JSON scalars and `null` are valid payloads.

The stream is decoded as UTF-8. A leading UTF-8 byte-order mark is ignored, comment lines beginning with `:` and unknown fields are ignored, and an omitted or empty `event` field becomes `"message"`. An event is dispatched only at a blank-line boundary and only when at least one `data` field was received. Invalid UTF-8 raises `requests.exceptions.ContentDecodingError`.

The common waiter uses SSE first:

```python
completed_job = client.wait_for_job(
    job.id,
    timeout=3600,
    poll_interval=5,
    use_sse=True,
)
```

Behaviour:

- reads the current job before opening the stream;
- makes at most three SSE connection attempts, with bounded exponential backoff after transient failures;
- verifies terminal notifications against the job endpoint and polls while that endpoint reports an active state;
- bounds the caller's wait by the total `timeout`, including while an HTTP response is in progress;
- returns a completed `Job`;
- raises `JobFailedError` or `JobCancelledError` for those terminal states;
- raises `TimeoutError` when the monitoring budget is exhausted;
- raises `APIError` for an unknown platform state.

Set `use_sse=False` for polling only.

Transient HTTP statuses are `408`, `425`, `429`, `500`, `502`, `503`, and `504`; other API errors propagate. Request exceptions can also trigger retry or polling fallback. Monitoring retries do not submit another job. See the [timeout contract](#timeouts) for in-flight request behaviour at the budget boundary.

## Storage and result extraction

`upload_file()` rejects a file larger than 250 MiB, the platform's upload limit, before sending it; a gzip-compressed `.lp.gz` or `.mps.gz` model is usually far smaller. Whether a model fits the selected tier's file and structural capacity is decided by the platform when the job is submitted, and its rejection is raised as `APIError`.

```python
from pathlib import Path

storage = client.upload_file(
    Path("model.lp"),
    workspace_id="workspace-id",
    project_id="project-id",
    timeout=120,
)
```

`path` must identify an existing regular file; a missing file raises `FileNotFoundError` before upload. If `user_id` or `organization_id` is omitted, `upload_file()` obtains them from `me()`. It uploads the bytes with the basename and the supplied ownership fields. The file handle is closed after the request.

The return is the platform's nested `storage` dictionary. The client validates that this is a dictionary, but does not validate individual storage fields. The platform's storage identifier is conventionally `ID`; validate that value before passing it to another operation. High-level MILP submission performs its own storage-ID validation.

Download a stored JSON result by its storage ID, which a completed job can hold in `server_response_id`, or by its S3 path:

```python
if completed_job.server_response_id:
    by_id = client.download_result_by_id(completed_job.server_response_id, timeout=60)
by_path = client.download_result("s3://bucket/key", timeout=60)
```

The timeout applies separately to the platform request that obtains the presigned URL and the subsequent object-storage GET. Non-JSON object content raises `APIError`.

`extract_result(job)` handles all supported result locations:

1. inline `job.server_response`;
2. the job's own record, for a job from `list_jobs()`, whose listing leaves the stored result empty;
3. `job.server_response_id`;
4. an inline `s3://...` string;
5. JSON encoded as a string.

If the decoded value has a dictionary/list under `result` or `results`, that inner value is returned. Otherwise the decoded value is returned unchanged. Class-specific solvers require a completed job to contain a valid result object. A completed lifecycle state with no retrievable result raises instead of producing a partial solve result.

Delete storage explicitly:

```python
confirmation = client.delete_storage(storage["ID"])
```

## Timeouts

There are two distinct timeout concepts.

Individual request timeouts configure connection and read waits:

- `Client(timeout=...)` sets the default;
- method-level `timeout=...` overrides it where exposed;
- solver `request_timeout` is passed through create, submit, upload, and result requests.

A scalar timeout applies to both connection establishment and periods waiting for response data. It is not a total download deadline; a response that continues sending data can take longer. This follows the [Requests timeout contract](https://requests.readthedocs.io/en/latest/user/quickstart/#timeouts).

Job wait timeouts set a monitoring budget:

- `Client.wait_for_job(timeout=...)`;
- `QUBOSolver.solve(timeout=...)`;
- `HUBOSolver.solve(timeout=...)`;
- `MILPSolver.solve(timeout=...)`.

Every timeout must be finite, positive, and below `threading.TIMEOUT_MAX`, the operating system's limit.

`wait_for_job()` uses a monotonic deadline. When it expires, the caller receives `TimeoutError`. An in-flight HTTP read can finish in the background. The monitor stops retrying and closes the event stream once it can resume. The platform job continues independently.

A request timeout raises `requests.Timeout`; a streamed read can instead surface a Requests connection error. Budget exhaustion in the job waiter raises the built-in `TimeoutError`.

## Failure and retry policy

Do not automatically retry a failed submission without determining whether the platform accepted it. A transport failure or HTTP 408, 425, 429, or server error can occur after record creation.

High-level solver behaviour:

- definitive non-transient 4xx rejection triggers best-effort cleanup of SDK-created problem records;
- MILP also attempts cleanup of SDK-owned uploaded storage after definitive rejection;
- ambiguous outcomes retain records and add reconciliation instructions to the exception;
- the SDK never resubmits a paid optimization job inside its wait/reconnect logic.

Use the problem ID from the exception note or submission response:

```python
jobs = client.list_problem_jobs(problem_id, page=1, page_size=20)
```

Solver-specific response fields are documented in the QUBO, HUBO, and MILP guides. Common results and failures are in [Local solving](local-solving.md) and [Automation](../automation.md).

## Response models

Typed platform records are Pydantic models. Timestamps are timezone-aware when the platform includes an offset. The fields below are the supported contract. Serialize a record with `model_dump(mode="json")`:

```python
job = client.get_job("job-123")
payload = job.model_dump(mode="json")
```

### Jobs and problems

| Field | Type | Meaning |
| --- | --- | --- |
| `id`, `status` | `str` | Platform identifier and raw lifecycle state. |
| `method`, `problem_id`, `experiment_id` | `str \| None` | Associated problem metadata. |
| `server_response`, `server_response_id` | any / `str \| None` | Inline result or storage reference. |
| `error` | `str \| None` | Platform failure detail. |
| `compute_time_s`, `solver_time_s` | `float \| None` | Nonnegative compute and solver durations in seconds when supplied; service timing aliases are normalized to these names. |
| `created_at`, `updated_at`, `cancelled_at` | datetime or `None` | Platform timestamps. |
| `cancellation_reason` | `str \| None` | Cancellation detail when supplied. |
| `credits_used`, `credits_reserved` | `int \| None` | Non-negative charged and reserved credits when supplied. |
| `compute_resource_id` | `str \| None` | Resource the job was assigned to. |
| `execution_mode` | `Literal["platform"]` | Jobs returned by `Client` run on QpiAI Platform. |
| `hardware`, `hardware_label` | `str \| None` | Recorded hardware category (`"cpu"`, `"gpu"`, or `"qpu"`) and hardware description. |
| `tier`, `solver_tier` | `str \| None` | `tier` is the recorded classical solver tier. On QPU jobs it is `None`. `solver_tier` retains the backend value for compatibility. |
| `allocation` | `Literal["shared", "dedicated"] \| None` | Recorded platform allocation. |
| `qos_job_ids` | `list[str]` | IDs of the device jobs that a QPU job started, in submission order; empty otherwise. |

`job.normalized_status` maps the raw `status` to `JobStatus.PENDING`, `RUNNING`, `COMPLETED`, `FAILED`, `CANCELLED`, or `UNKNOWN`. It does not modify the raw field.

| Returned object | Fields |
| --- | --- |
| `Problem` | `id: str`, `name: str`, `method: str`, `created_at: datetime \| None`, `updated_at: datetime \| None` |
| Pagination record inside a list response | `current_page: int = 1`, `page_size: int = 10`, `total: int = 0`; all are non-negative and page values start at one |
| `list_problems()` response | `problems: list[Problem]` and a `pagination` record |
| `submit_job()` or `schedule_job()` response | `message: str`, `expected_run_at: datetime \| None`, `job: Job` |
| Job-list response | `jobs: list[Job]`, a `pagination` record, `total_compute_time_s: float \| None`, and `total_credits_used: float \| None` |

### Compute resources and credit records

| Model | Field | Type | Meaning |
| --- | --- | --- | --- |
| `ComputeResource` | `id` | `str` | Opaque deployment identifier. |
|  | `backend_name`, `type`, `device_name`, `status` | `str \| None` | Backend, solver class, device label, and availability state. |
|  | `usage_rate` | `float \| None` | Non-negative platform-supplied usage rate. |
|  | `credits_per_second` | `float \| None` | Property: `usage_rate` read as credits per billed second of job execution time. |
| `CreditUsageJob` | `job_id`, `credits_used` | `str`, `int` | Job identifier and non-negative charged credits. |
|  | `name`, `user_name`, `device_name`, `method`, `status` | `str \| None` | Display and execution metadata. |
|  | `compute_resource_id`, `compute_backend` | `str \| None` | Resource identifier and backend. |
|  | `executed_at` | `datetime \| None` | Execution timestamp. |
| `CreditUsage` | `used_credits`, `start_date`, `end_date` | `int`, `datetime`, `datetime` | Total and platform-supplied report period; the end cannot precede the start. |
|  | `jobs` | `list[CreditUsageJob]` | Jobs included in the report. |
| `CreditResourceUsage` | `compute_resource_id`, `used_credits`, `job_count` | `str`, `int`, `int` | Resource identifier, charge total, and job count. |
|  | `compute_backend` | `str \| None` | Backend label. |
| `CreditUsageByResource` | `used_credits`, `start_date`, `end_date` | `int`, `datetime`, `datetime` | Total and report period. |
|  | `compute_resource_usages` | `list[CreditResourceUsage]` | Per-resource records; their credits must sum to `used_credits`. |

`ComputeResource` accepts the public field name `id` and the platform payload alias `ID`; serialization uses `id`.

`CreditQuota` fields are:

| Field | Type | Meaning |
| --- | --- | --- |
| `id`, `compute_resource_id` | `str` | Quota and resource identifiers. |
| `allocated_credits` | `int` | Base allocation. |
| `used_credits`, `reserved_credits` | `int = 0` | Charged and separately reported reserved amounts. |
| `total_credits` | `int \| None` | Enforced organization capacity when present; otherwise `allocated_credits` is the capacity. |
| `top_up_credits` | `int = 0` | Additional credits reported by the platform. |
| `top_up_expiry_date` | `datetime \| None` | Top-up expiry. |
| `from_date`, `to_date` | `datetime \| None` | Allocation period; the end cannot precede the start. |
| `user_id`, `workspace_id`, `organization_id` | `str \| None` | Owning scope. |
| `compute_resource` | `dict \| None` | Embedded resource payload when supplied. |
| `capacity_credits` | read-only `int` | `total_credits` when present, otherwise `allocated_credits`. |
| `remaining_credits` | read-only `int` | `capacity_credits - used_credits`. |

All credit counts reject Booleans, negative values, and non-integers. `used_credits` cannot exceed quota capacity.

### Collaboration records

| Returned object | Fields |
| --- | --- |
| `UserSummary` | `id: str`; optional `name`, `email`, `role`, `status`, `organization_id`; `is_revoked: bool \| None` |
| `Organization` | `id: str`, `organization_name: str`, optional `billing_details`; optional non-negative `min_booking_minutes`, `max_booking_minutes`, `max_daily_minutes`, `current_seat_count`; `users: list[UserSummary]`; optional `created_at`, `updated_at` |
| `Workspace` | `id: str`, `owner_id: str \| None`, `name: str`, `description: str`, `organization_id: str`, `is_default: bool`, optional `created_at`, `updated_at` |
| `Project` | `id: str`, `owner_id: str`, `name: str`, `description: str`, `workspace_id: str`, `is_default: bool`, optional `created_at`, `updated_at` |
| `Experiment` | `id: str`, `owner_id: str`, `name: str`, `description: str`, `project_id: str`, optional `workspace_id`, `compute_resource_id`; `is_default: bool`; non-negative `total_compute_time_s: float`, `total_credits_used: int`; optional `created_at`, `updated_at` |
| `Invitation` | `id: str`, `organization_id: str`, `email: str`, `role: str`, `status: str`; optional `invitation_type`, `invited_by`, `expires_at`, `created_at`, `updated_at` |
| Workspace-list response | `workspaces: list[Workspace]`, a `pagination` record, and optional `summary` |
| Project-list response | `projects: list[Project]` and a `pagination` record |
| Experiment-list response | `experiments: list[Experiment]` and a `pagination` record |

`Organization.min_booking_minutes` cannot exceed `max_booking_minutes`. Text identifiers are stripped and must be non-empty when present.

### Server-sent events

`SSEEvent` contains `event: str` and decoded `data: Any`. The event name is non-empty. JSON data becomes its Python value; other data remains text.

## Error reference

Confirmation endpoints return the platform acknowledgement dictionary. Its keys depend on the endpoint; treat a successful return as confirmation and use the typed retrieval operation when current entity state is required.

Common failures are:

| Exception/message | Cause | Action |
| --- | --- | --- |
| `ValueError: API key is missing / invalid. Get a valid API key by registering at https://opt.qpiai.tech/` | Missing or empty credential at client construction. | Load a key from a secret manager and keep it outside logs. |
| `AuthenticationError` | The platform rejected the key. | Replace the key; repeating the request with the same key cannot succeed. |
| `APIError` with `status_code=401` | The key is valid but has no access to the requested record. | Use an ID that the account can access, or ask its administrator for access. |
| `APIError: ... returned invalid JSON` | An object/array endpoint returned a non-JSON body. | Preserve the status and response context and report the platform failure. |
| `APIError: ... expected a JSON object` / `... array` | The response shape contradicts the endpoint contract. | Treat the response as invalid; do not guess a wrapper. |
| `requests.Timeout` | One HTTP exchange exceeded its request timeout. | Reconcile a submission before retrying; retry read-only calls within an application deadline. |
| `TimeoutError` | A job did not reach a terminal state before the total wait deadline. | Keep the same job ID and resume monitoring. |
| `JobFailedError` | The job reached a failed terminal state. | Read `job.error`; there is no completed solution. |
| `JobCancelledError` | The job reached a cancelled terminal state. | Treat it as no solution. |
| `RuntimeError: <class> job <id> returned an invalid result` | Lifecycle state is completed but no class-specific result can be retrieved/validated. | Preserve the job/problem IDs and investigate the existing record. |

For `APIError`, `status_code` is available when the failure came from an HTTP response. Validation errors occur before a network side effect whenever the SDK has all required information locally.
