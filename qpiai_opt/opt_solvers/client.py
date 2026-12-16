"""Authenticated QpiAI Platform HTTP client and lifecycle operations."""

from __future__ import annotations

import json
import numbers
import re
import time
from contextlib import closing
from contextvars import copy_context
from datetime import datetime, timedelta, timezone
from pathlib import Path
from queue import Empty, Queue
from threading import TIMEOUT_MAX, Event, Thread
from typing import Any, Dict, Iterator, List, Literal, Optional, Union, cast
from urllib.parse import urlsplit
from uuid import UUID

import requests
from urllib3.fields import RequestField
from urllib3.filepost import choose_boundary, encode_multipart_formdata

from .._numeric import is_finite_real
from .exceptions import (
    APIError,
    AuthenticationError,
    CapabilityError,
    JobCancelledError,
    JobFailedError,
    _add_exception_note,
)
from .platform_models import (
    ComputeResource,
    CreditQuota,
    CreditUsage,
    CreditUsageByResource,
    Experiment,
    ExperimentList,
    Invitation,
    Job,
    JobList,
    JobStatus,
    JobSubmission,
    Organization,
    Problem,
    ProblemList,
    Project,
    ProjectList,
    SSEEvent,
    UserSummary,
    Workspace,
    WorkspaceList,
)

API_KEY_ERROR = (
    "API key is missing / invalid. Get a valid API key by registering at https://opt.qpiai.tech/"
)


class _StreamedUpload:
    """A ``multipart/form-data`` body whose file part is read from disk as it is sent.

    The bytes match the body Requests builds for ``files=``, without holding the file or the
    encoded body in memory. ``tell`` and ``seek`` let a retrying transport rewind it.
    """

    _CHUNK = 2**16

    def __init__(self, fields: Dict[str, str], name: str, path: Path, size: int) -> None:
        boundary = choose_boundary()
        part = RequestField(name=name, data=b"", filename=path.name)
        part.make_multipart()
        encoded, self.content_type = encode_multipart_formdata([*fields.items(), part], boundary=boundary)
        self._tail = f"\r\n--{boundary}--\r\n".encode()
        self._head = encoded[: -len(self._tail)]
        self._size, self._position = size, 0
        self._file = path.open("rb")

    def __len__(self) -> int:
        return len(self._head) + self._size + len(self._tail)

    def __iter__(self) -> Iterator[bytes]:
        while chunk := self.read(self._CHUNK):
            yield chunk

    def tell(self) -> int:
        return self._position

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence != 0 or not 0 <= offset <= len(self):
            raise OSError("the upload body can only be rewound to an absolute position")
        self._position = offset
        return offset

    def read(self, size: Optional[int] = -1) -> bytes:
        end = len(self) if size is None or size < 0 else min(len(self), self._position + size)
        parts, head, file_end = [], len(self._head), len(self._head) + self._size
        while self._position < end:
            if self._position < head:
                chunk = self._head[self._position : min(end, head)]
            elif self._position < file_end:
                self._file.seek(self._position - head)
                chunk = self._file.read(min(end, file_end) - self._position)
                if not chunk or (self._position + len(chunk) == file_end and self._file.read(1)):
                    raise OSError(f"{Path(self._file.name).name} changed size while it was uploaded")
            else:
                chunk = self._tail[self._position - file_end : end - file_end]
            parts.append(chunk)
            self._position += len(chunk)
        return b"".join(parts)

    def close(self) -> None:
        self._file.close()


class Client:
    """Authenticated client for QpiAI Platform resources, jobs, and storage."""

    DEFAULT_URL = "https://opt-server.qpiai.tech/api"
    DEFAULT_EXPERIMENT_NAME = "Default Experiment"
    # Largest file /storage/upload accepts (backend handlers/storage.go).
    MAX_UPLOAD_BYTES = 250 * 1024 * 1024
    _PATH_IDENTIFIER_PATTERN = re.compile(r"[A-Za-z0-9._~-]+")
    _JOB_LIST_PARAM_NAMES = frozenset(
        {"page", "page_size", "period", "status", "compute_resource_id"}
    )
    _PROBLEM_JOB_LIST_PARAM_NAMES = _JOB_LIST_PARAM_NAMES - {"compute_resource_id"}
    _USER_JOB_LIST_PARAM_NAMES = _JOB_LIST_PARAM_NAMES | {"method", "tier", "search"}
    _JOB_STATUS_FILTERS = {
        JobStatus.PENDING: "Pending",
        JobStatus.RUNNING: "Running",
        JobStatus.COMPLETED: "Success",
        JobStatus.FAILED: "Failed",
        JobStatus.CANCELLED: "Cancelled",
    }
    # Raw states within a normalized one that the platform also filters on.
    _RAW_STATUS_FILTERS = {"scheduled": "Scheduled", "cancel_requested": "CancelRequested"}
    _JOB_PERIODS = ("daily", "weekly", "monthly")
    _TERMINAL_JOB_STATES = frozenset({JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED})
    # The platform runs maximumCut jobs on the QUBO solver.
    _SOLVER_METHODS = {"QUBO": {"QUBO", "MAXIMUMCUT"}, "HUBO": {"HUBO"}, "MILP": {"MILP"}}

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        experiment_id: Optional[str] = None,
        experiment_name: Optional[str] = None,
        base_url: str = DEFAULT_URL,
        timeout: float = 60.0,
        session: Optional[requests.Session] = None,
    ) -> None:
        if not isinstance(api_key, str) or not api_key.strip():
            raise ValueError(API_KEY_ERROR)
        base_url = self.validate_base_url(base_url)
        api_key = api_key.strip()
        if experiment_id is not None:
            experiment_id = self._validate_path_identifier(experiment_id, "experiment_id")
        if experiment_name is not None:
            experiment_name = self.validate_identifier(experiment_name, "experiment_name")
        timeout = self.validate_timeout(timeout, "timeout")
        self.base_url = base_url
        self.api_key = api_key
        self.experiment_id = experiment_id
        self.experiment_name = (
            experiment_name if experiment_name is not None else self.DEFAULT_EXPERIMENT_NAME
        )
        self._experiment_ids: Dict[str, str] = {}
        self.timeout = timeout
        self.session = session if session is not None else requests.Session()

    @staticmethod
    def validate_identifier(value: str, name: str) -> str:
        """Return a stripped non-empty identifier."""

        if not isinstance(value, str) or not value.strip():
            if name == "api_key":
                raise ValueError(API_KEY_ERROR)
            raise ValueError(f"{name} must be a non-empty string")
        return value.strip()

    @classmethod
    def _validate_path_identifier(cls, value: str, name: str) -> str:
        """Return one platform identifier that cannot alter an API route."""

        normalized = cls.validate_identifier(value, name)
        if normalized in {".", ".."} or cls._PATH_IDENTIFIER_PATTERN.fullmatch(normalized) is None:
            raise ValueError(
                f"{name} must contain only A-Z, a-z, 0-9, '.', '_', '-', or '~', "
                "and cannot be '.' or '..'"
            )
        return normalized

    @staticmethod
    def validate_base_url(value: str) -> str:
        """Validate and normalize an HTTP(S) API base URL."""

        if not isinstance(value, str) or not value.strip():
            raise ValueError("base_url must be a non-empty HTTP(S) URL")
        normalized = value.strip()
        parsed_url = urlsplit(normalized)
        if (
            parsed_url.scheme.lower() not in {"http", "https"}
            or not parsed_url.netloc
            or parsed_url.query
            or parsed_url.fragment
        ):
            raise ValueError("base_url must be an HTTP(S) URL without a query or fragment")
        return normalized.rstrip("/")

    @staticmethod
    def validate_pagination(page: int, page_size: int) -> tuple[int, int]:
        """Validate positive page and page-size values."""

        for value, name in ((page, "page"), (page_size, "page_size")):
            if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        return int(page), int(page_size)

    @classmethod
    def _validated_job_list_params(
        cls,
        params: Dict[str, Any],
        supported: frozenset = _JOB_LIST_PARAM_NAMES,
    ) -> Dict[str, Any]:
        """Validate the filters one job-listing endpoint accepts."""

        unknown = sorted(set(params) - supported)
        if unknown:
            raise ValueError("Unsupported job-list parameters: " + ", ".join(unknown))

        validated = dict(params)
        if "page" in validated or "page_size" in validated:
            page, page_size = cls.validate_pagination(
                validated.get("page", 1),
                validated.get("page_size", 10),
            )
            validated.update({"page": page, "page_size": page_size})
        for name in ("period", "compute_resource_id", "search", "method"):
            if validated.get(name) is not None:
                validated[name] = cls.validate_identifier(validated[name], name)
                if any(ord(char) < 32 or 127 <= ord(char) < 160 for char in validated[name]):
                    raise ValueError(f"{name} must not contain control characters")
        if validated.get("compute_resource_id") is not None:
            try:
                validated["compute_resource_id"] = str(UUID(validated["compute_resource_id"]))
            except ValueError as exc:
                raise ValueError("compute_resource_id must be a UUID") from exc
        if validated.get("period") is not None:
            validated["period"] = validated["period"].lower()
            if validated["period"] not in cls._JOB_PERIODS:
                raise ValueError("period must be 'daily', 'weekly', or 'monthly'")
        if validated.get("tier") is not None:
            validated["tier"] = cls._validate_path_identifier(validated["tier"], "tier").upper()
        if validated.get("status") is not None:
            validated["status"] = cls._job_status_filter(validated["status"])
        return validated

    @classmethod
    def _job_status_filter(cls, value: JobStatus | str) -> str:
        """Translate one normalized SDK job status, or a raw state the platform filters on,
        to the platform query value."""

        if isinstance(value, JobStatus):
            status = value
        elif isinstance(value, str):
            text = value.strip().lower()
            if text in cls._RAW_STATUS_FILTERS:
                return cls._RAW_STATUS_FILTERS[text]
            try:
                status = JobStatus(text)
            except ValueError:
                status = None
        else:
            status = None
        if status not in cls._JOB_STATUS_FILTERS:
            choices = ", ".join([*(repr(item.value) for item in cls._JOB_STATUS_FILTERS), *map(repr, cls._RAW_STATUS_FILTERS)])
            raise ValueError(f"status must be one of {choices}")
        return cls._JOB_STATUS_FILTERS[status]

    @staticmethod
    def validate_boolean(value: bool, name: str) -> bool:
        """Validate a strict Boolean option."""

        if not isinstance(value, bool):
            raise ValueError(f"{name} must be a boolean")
        return value

    @staticmethod
    def validate_scheduled_at(value: Union[str, datetime]) -> str:
        """Return a timezone-aware ISO 8601 timestamp or ``datetime`` as RFC 3339 text."""

        if isinstance(value, datetime):
            parsed = value
        else:
            value = Client.validate_identifier(value, "scheduled_at")
            if not re.fullmatch(
                r"(?:[0-9]{4}-[0-9]{2}-[0-9]{2}|[0-9]{8})[Tt ][0-9]{2}"
                r"(?::[0-9]{2}(?::[0-9]{2}(?:[.,][0-9]+)?)?|[0-9]{2}(?:[0-9]{2}(?:[.,][0-9]+)?)?)?"
                r"(?:[Zz]|[+-](?:[01][0-9]|2[0-3])(?::?[0-5][0-9])?)?",
                value,
            ):
                raise ValueError("scheduled_at must be an ISO 8601 timestamp with a valid time and offset")
            try:
                parsed = datetime.fromisoformat(
                    value[:-1] + "+00:00" if value[-1] in "zZ" else value
                )
            except ValueError as exc:
                raise ValueError("scheduled_at must be an ISO 8601 timestamp") from exc
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise ValueError(
                "scheduled_at needs a timezone, for example '2026-12-10T09:00:00Z' or "
                "datetime(..., tzinfo=timezone.utc)"
            )
        if parsed.utcoffset() % timedelta(minutes=1):
            # RFC 3339 offsets have minute resolution; state the same instant in UTC.
            try:
                parsed = parsed.astimezone(timezone.utc)
            except OverflowError as exc:
                raise ValueError("scheduled_at is outside the representable dates") from exc
        return parsed.isoformat()

    @staticmethod
    def _routing_fields(hardware: Optional[str], tier: Optional[str]) -> Dict[str, str]:
        """Translate classical hardware and tier selections to job request fields."""

        fields = {}
        if hardware is not None:
            if not isinstance(hardware, str):
                raise TypeError("hardware must be 'auto', 'cpu' or 'gpu'")
            selected = hardware.strip().lower()
            if selected == "qpu":
                raise ValueError(
                    "hardware='qpu' runs a quantum algorithm; use solve(problem, mode='platform', "
                    "client=client, hardware='qpu', algorithm=..., "
                    "execution=QuantumRun(device_name=...))"
                )
            if selected not in {"auto", "cpu", "gpu"}:
                raise ValueError(f"hardware must be 'auto', 'cpu' or 'gpu', not {hardware!r}")
            if selected != "auto":
                fields["hardware_preference"] = selected
        if tier is not None:
            if not isinstance(tier, str):
                raise TypeError("tier must be 'auto' or a platform tier name such as 'T1'")
            selected = Client._validate_path_identifier(tier, "tier").upper()
            if selected == "QPU":
                raise ValueError("tier must name a classical solver tier; quantum algorithms select hardware='qpu'")
            if selected != "AUTO":
                fields["solver_tier"] = selected
        return fields

    @staticmethod
    def validate_timeout(value: float, name: str = "timeout") -> float:
        """Validate a positive timeout within the platform's clock range."""

        if not is_finite_real(value) or value <= 0:
            raise ValueError(f"{name} must be a finite positive number")
        if value >= TIMEOUT_MAX:
            raise ValueError(f"{name} must be less than {TIMEOUT_MAX:g} seconds on this platform")
        return float(value)

    @classmethod
    def _validate_request_timeout(cls, value):
        if isinstance(value, tuple):
            if len(value) != 2:
                raise ValueError("request timeout tuple must contain connect and read timeouts")
            return tuple(
                cls.validate_timeout(part, description)
                for part, description in zip(value, ("connect timeout", "read timeout"))
            )
        return cls.validate_timeout(value, "request timeout")

    @property
    def headers(self) -> Dict[str, str]:
        """Return authentication headers for platform requests."""

        return {"X-Secret-Token": self.api_key}

    def _request(self, method: str, path: str, **kwargs: Any) -> requests.Response:
        headers = dict(self.headers)
        headers.update(kwargs.pop("headers", {}))
        timeout = self._validate_request_timeout(kwargs.pop("timeout", self.timeout))
        response = self.session.request(
            method,
            f"{self.base_url}{path}",
            headers=headers,
            timeout=timeout,
            **kwargs,
        )
        if response.status_code >= 400:
            self._raise_api_error(response)
        return response

    @staticmethod
    def _raise_api_error(response: requests.Response) -> None:
        try:
            body = response.json()
        except ValueError:
            body = {"error": response.text or response.reason}
        if not isinstance(body, dict):
            body = {"error": response.text or response.reason, "details": body}

        message = None
        for key in ("error", "message", "detail"):
            value = body.get(key)
            if isinstance(value, str) and value.strip():
                message = value
                break
            if isinstance(value, dict):
                nested = value.get("message") or value.get("detail") or value.get("error")
                if isinstance(nested, str) and nested.strip():
                    message = nested
                    break
        message = message or response.text or response.reason
        access_denied = response.status_code == 401 and isinstance(message, str) and message.startswith("Unauthorized access ")
        if response.status_code == 401 and not access_denied and body.get("code") != "ACCOUNT_REVOKED":
            message = API_KEY_ERROR
        error_type = AuthenticationError if response.status_code == 401 and not access_denied else APIError
        raise error_type(
            message,
            status_code=response.status_code,
            code=body.get("code"),
            details=body.get("details") or body.get("data"),
        )

    @staticmethod
    def _response_json(response: requests.Response, context: str) -> Any:
        try:
            return response.json()
        except ValueError as exc:
            raise APIError(
                f"{context} returned invalid JSON",
                status_code=response.status_code,
            ) from exc

    @classmethod
    def _response_object(cls, response: requests.Response, context: str) -> Dict[str, Any]:
        data = cls._response_json(response, context)
        if not isinstance(data, dict):
            raise APIError(
                f"{context} returned {type(data).__name__}; expected a JSON object",
                status_code=response.status_code,
            )
        return data

    @classmethod
    def _response_array(cls, response: requests.Response, context: str) -> List[Any]:
        data = cls._response_json(response, context)
        if not isinstance(data, list):
            raise APIError(
                f"{context} returned {type(data).__name__}; expected a JSON array",
                status_code=response.status_code,
            )
        return data

    def _request_object(self, method: str, path: str, **kwargs: Any) -> Dict[str, Any]:
        return self._response_object(self._request(method, path, **kwargs), f"{method} {path}")

    def _request_array(self, method: str, path: str, **kwargs: Any) -> List[Any]:
        return self._response_array(self._request(method, path, **kwargs), f"{method} {path}")

    def verify_api_key(self, api_key: Optional[str] = None) -> Dict[str, Any]:
        """Verify an API key without changing the client's stored credential."""

        value = self.api_key if api_key is None else api_key
        if not isinstance(value, str) or not value.strip():
            raise ValueError(API_KEY_ERROR)
        value = value.strip()
        response = self.session.request(
            "POST",
            f"{self.base_url}/users/verify_secret_access_token",
            json={"secret_access_token": value},
            timeout=self.timeout,
        )
        if response.status_code >= 400:
            self._raise_api_error(response)
        return self._response_object(response, "API-key verification")

    def me(self, *, timeout: Optional[float] = None) -> Dict[str, Any]:
        """Return the authenticated user record without subscription plan prices."""

        request_options = {} if timeout is None else {"timeout": timeout}
        user = self._response_object(
            self._request("GET", "/users/me", **request_options), "Current-user request"
        )
        subscription = user.get("active_subscription")
        plan = subscription.get("plan") if isinstance(subscription, dict) else None
        if isinstance(plan, dict):
            for price in (
                "amount",
                "currency_prices",
                "gst_amount",
                "price_per_seat",
                "price_per_seat_currency_prices",
                "total_prices",
            ):
                plan.pop(price, None)
        return user

    def get_api_key(self) -> Dict[str, Any]:
        """Return the current access-token record."""

        return self._response_object(
            self._request("GET", "/users/get-access-token"), "Access-token request"
        )

    def regenerate_api_key(self) -> Dict[str, Any]:
        """Regenerate and return the access-token record."""

        return self._response_object(
            self._request("POST", "/users/regenerate-token"), "Access-token regeneration"
        )

    def _current_user_id(self, *, timeout: Optional[float] = None) -> str:
        data = self.me(timeout=timeout)
        user_id = data.get("id") or data.get("ID")
        if not user_id:
            raise APIError("Current-user response did not include an ID")
        return self._validate_path_identifier(user_id, "current user ID")

    def _current_organization_id(self, *, timeout: Optional[float] = None) -> str:
        data = self.me(timeout=timeout)
        organization_id = data.get("organization_id")
        if not organization_id:
            raise APIError("Current-user response did not include an organization ID")
        return self._validate_path_identifier(organization_id, "current organization ID")

    @staticmethod
    def _validate_credit_period(period: str) -> Literal["daily", "weekly", "monthly", "yearly"]:
        if not isinstance(period, str) or period.strip().lower() not in {
            "daily",
            "weekly",
            "monthly",
            "yearly",
        }:
            raise ValueError("period must be 'daily', 'weekly', 'monthly', or 'yearly'")
        return cast(Literal["daily", "weekly", "monthly", "yearly"], period.strip().lower())

    @staticmethod
    def _validate_by_resource(value: bool) -> bool:
        if not isinstance(value, bool):
            raise ValueError("by_resource must be a boolean")
        return value

    def _credit_usage(
        self,
        path: str,
        *,
        period: str,
        by_resource: bool,
        timeout: Optional[float],
    ) -> Union[CreditUsage, CreditUsageByResource]:
        period = self._validate_credit_period(period)
        by_resource = self._validate_by_resource(by_resource)
        request_options = {} if timeout is None else {"timeout": timeout}
        data = self._request_object(
            "GET",
            path,
            params={"period": period},
            **request_options,
        )
        if by_resource:
            return CreditUsageByResource.model_validate(data)
        return CreditUsage.model_validate(data)

    def get_user_credit_usage(
        self,
        user_id: Optional[str] = None,
        *,
        period: str = "monthly",
        by_resource: bool = False,
        timeout: Optional[float] = None,
    ) -> Union[CreditUsage, CreditUsageByResource]:
        """Return credit usage for a user and period.

        Omitting ``user_id`` requests the authenticated user's usage. Set
        ``by_resource=True`` for the per-compute-resource breakdown.
        """

        user_id = (
            self._current_user_id(timeout=timeout)
            if user_id is None
            else self._validate_path_identifier(user_id, "user_id")
        )
        path = f"/credit-usage/user/{user_id}"
        if by_resource:
            path += "/by-resource"
        return self._credit_usage(
            path,
            period=period,
            by_resource=by_resource,
            timeout=timeout,
        )

    def get_workspace_credit_usage(
        self,
        workspace_id: str,
        *,
        period: str = "monthly",
        by_resource: bool = False,
        timeout: Optional[float] = None,
    ) -> Union[CreditUsage, CreditUsageByResource]:
        """Return credit usage for a workspace and period."""

        workspace_id = self._validate_path_identifier(workspace_id, "workspace_id")
        path = f"/credit-usage/workspace/{workspace_id}"
        if by_resource:
            path += "/by-resource"
        return self._credit_usage(
            path,
            period=period,
            by_resource=by_resource,
            timeout=timeout,
        )

    def get_organization_credit_usage(
        self,
        organization_id: Optional[str] = None,
        *,
        period: str = "monthly",
        by_resource: bool = False,
        timeout: Optional[float] = None,
    ) -> Union[CreditUsage, CreditUsageByResource]:
        """Return credit usage for an organization and period.

        Omitting ``organization_id`` requests the authenticated user's
        organization. Authorization is enforced by the platform.
        """

        organization_id = (
            self._current_organization_id(timeout=timeout)
            if organization_id is None
            else self._validate_path_identifier(organization_id, "organization_id")
        )
        path = f"/credit-usage/organization/{organization_id}"
        if by_resource:
            path += "/by-resource"
        return self._credit_usage(
            path,
            period=period,
            by_resource=by_resource,
            timeout=timeout,
        )

    @staticmethod
    def _quota_list(data: Dict[str, Any], context: str) -> List[CreditQuota]:
        values = data.get("quotas")
        if not isinstance(values, list):
            raise APIError(f"{context} returned an invalid quotas collection")
        return [CreditQuota.model_validate(value) for value in values]

    def get_user_quotas(
        self,
        user_id: Optional[str] = None,
        *,
        timeout: Optional[float] = None,
    ) -> List[CreditQuota]:
        """Return credit allocations for a user, including remaining credits."""

        user_id = (
            self._current_user_id(timeout=timeout)
            if user_id is None
            else self._validate_path_identifier(user_id, "user_id")
        )
        request_options = {} if timeout is None else {"timeout": timeout}
        data = self._request_array(
            "GET",
            f"/user-quotas/user/{user_id}",
            **request_options,
        )
        return [CreditQuota.model_validate(value) for value in data]

    def get_workspace_quotas(
        self,
        workspace_id: str,
        *,
        timeout: Optional[float] = None,
    ) -> List[CreditQuota]:
        """Return credit allocations for a workspace."""

        workspace_id = self._validate_path_identifier(workspace_id, "workspace_id")
        request_options = {} if timeout is None else {"timeout": timeout}
        data = self._request_object(
            "GET",
            f"/workspace-quotas/workspace/{workspace_id}",
            **request_options,
        )
        return self._quota_list(data, "Workspace quota request")

    def get_organization_quotas(
        self,
        organization_id: Optional[str] = None,
        *,
        timeout: Optional[float] = None,
    ) -> List[CreditQuota]:
        """Return credit allocations for an organization."""

        organization_id = (
            self._current_organization_id(timeout=timeout)
            if organization_id is None
            else self._validate_path_identifier(organization_id, "organization_id")
        )
        request_options = {} if timeout is None else {"timeout": timeout}
        data = self._request_object(
            "GET",
            f"/organization-quotas/organization/{organization_id}",
            **request_options,
        )
        return self._quota_list(data, "Organization quota request")

    # Organization and membership
    def get_organization(self, organization_id: str) -> Organization:
        """Return an organization by ID."""

        organization_id = self._validate_path_identifier(organization_id, "organization_id")
        return Organization.model_validate(
            self._request_object("GET", f"/organizations/{organization_id}")
        )

    def update_organization(self, organization_id: str, *, name: str) -> Dict[str, Any]:
        """Rename an organization and return the platform confirmation."""

        organization_id = self._validate_path_identifier(organization_id, "organization_id")
        name = self.validate_identifier(name, "name")
        return self._request_object(
            "PUT", f"/organizations/{organization_id}", json={"organization_name": name}
        )

    def delete_organization(self, organization_id: str) -> Dict[str, Any]:
        """Delete an organization and return the platform confirmation."""

        organization_id = self._validate_path_identifier(organization_id, "organization_id")
        return self._request_object("DELETE", f"/organizations/{organization_id}")

    def invite_member(self, organization_id: str, *, email: str, role: str) -> Dict[str, Any]:
        """Invite one organization member with the requested role."""

        organization_id = self._validate_path_identifier(organization_id, "organization_id")
        email = self.validate_identifier(email, "email")
        role = self.validate_identifier(role, "role")
        return self._request_object(
            "POST",
            "/organizations/invite",
            json={"organization_id": organization_id, "email": email, "role": role},
        )

    def invite_members(self, organization_id: str, users: List[Dict[str, str]]) -> Dict[str, Any]:
        """Invite a nonempty batch of organization members."""

        organization_id = self._validate_path_identifier(organization_id, "organization_id")
        if not isinstance(users, list) or not users:
            raise ValueError("users must be a non-empty list")
        normalized = []
        for index, user in enumerate(users):
            if not isinstance(user, dict):
                raise ValueError(f"users[{index}] must be a dictionary")
            unknown = sorted(set(user) - {"email", "role"})
            if unknown:
                raise ValueError(
                    f"users[{index}] contains unsupported fields: " + ", ".join(unknown)
                )
            normalized.append(
                {
                    "email": self.validate_identifier(user.get("email"), f"users[{index}].email"),
                    "role": self.validate_identifier(user.get("role"), f"users[{index}].role"),
                }
            )
        return self._request_object(
            "POST",
            "/organizations/invite-bulk",
            json={"organization_id": organization_id, "users": normalized},
        )

    def list_invitations(self, organization_id: str) -> List[Invitation]:
        """Return invitations for an organization."""

        organization_id = self._validate_path_identifier(organization_id, "organization_id")
        data = self._request_array("GET", f"/organizations/{organization_id}/all-invitations")
        return [Invitation.model_validate(item) for item in data]

    def cancel_invitation(self, invitation_id: str) -> Dict[str, Any]:
        """Cancel an invitation and return the platform confirmation."""

        invitation_id = self._validate_path_identifier(invitation_id, "invitation_id")
        return self._request_object("DELETE", f"/invitations/cancel/{invitation_id}")

    def update_member_role(
        self, organization_id: str, user_id: str, *, role: str
    ) -> Dict[str, Any]:
        """Update an organization member's role."""

        organization_id = self._validate_path_identifier(organization_id, "organization_id")
        user_id = self._validate_path_identifier(user_id, "user_id")
        role = self.validate_identifier(role, "role")
        return self._request_object(
            "PUT",
            f"/organizations/{organization_id}/members/{user_id}/role",
            json={"role": role},
        )

    def can_invite_members(self, organization_id: str) -> Dict[str, Any]:
        """Return invitation capacity and permission data."""

        organization_id = self._validate_path_identifier(organization_id, "organization_id")
        return self._request_object("GET", f"/organizations/{organization_id}/can-invite-users")

    def get_organization_statistics(self, organization_id: str) -> Dict[str, Any]:
        """Return aggregate organization statistics."""

        organization_id = self._validate_path_identifier(organization_id, "organization_id")
        return self._request_object("GET", f"/organizations/{organization_id}/statistics")

    def get_organization_compute_resources(self, organization_id: str) -> List[ComputeResource]:
        """Return compute resources visible to an organization."""

        organization_id = self._validate_path_identifier(organization_id, "organization_id")
        data = self._request_object("GET", f"/organizations/{organization_id}/compute-resources")
        resources = data.get("compute_resources")
        if not isinstance(resources, list):
            raise APIError(
                "Organization compute-resource response did not include a compute_resources array"
            )
        return [ComputeResource.model_validate(item) for item in resources]

    # Workspaces
    def create_workspace(
        self,
        organization_id: str,
        *,
        name: str,
        description: str = "",
    ) -> Workspace:
        """Create and return a workspace in an organization."""

        organization_id = self._validate_path_identifier(organization_id, "organization_id")
        name = self.validate_identifier(name, "name")
        if not isinstance(description, str):
            raise ValueError("description must be a string")
        owner_id = self._current_user_id()
        return Workspace.model_validate(
            self._request_object(
                "POST",
                "/workspaces/create",
                json={
                    "owner_id": owner_id,
                    "name": name,
                    "description": description,
                    "organization_id": organization_id,
                },
            )
        )

    def get_workspace(self, workspace_id: str) -> Workspace:
        """Return a workspace by ID."""

        workspace_id = self._validate_path_identifier(workspace_id, "workspace_id")
        return Workspace.model_validate(self._request_object("GET", f"/workspaces/{workspace_id}"))

    def update_workspace(self, workspace_id: str, *, name: str, description: str = "") -> Workspace:
        """Update and return a workspace."""

        workspace_id = self._validate_path_identifier(workspace_id, "workspace_id")
        name = self.validate_identifier(name, "name")
        if not isinstance(description, str):
            raise ValueError("description must be a string")
        current = self.get_workspace(workspace_id)
        data = self._request_object(
            "PUT", f"/workspaces/{workspace_id}", json={"name": name, "description": description}
        )
        return Workspace.model_validate({**current.model_dump(), **data, "id": workspace_id})

    def delete_workspace(self, workspace_id: str) -> Dict[str, Any]:
        """Delete a workspace and return the platform confirmation."""

        workspace_id = self._validate_path_identifier(workspace_id, "workspace_id")
        return self._request_object("DELETE", f"/workspaces/{workspace_id}")

    def list_workspaces(
        self, organization_id: str, *, page: int = 1, page_size: int = 10
    ) -> WorkspaceList:
        """Return a page of workspaces for an organization."""

        organization_id = self._validate_path_identifier(organization_id, "organization_id")
        page, page_size = self.validate_pagination(page, page_size)
        return WorkspaceList.model_validate(
            self._request_object(
                "GET",
                f"/workspaces/organization/{organization_id}",
                params={"page": page, "page_size": page_size},
            )
        )

    def list_my_workspaces(
        self, *, page: int = 1, page_size: int = 10, search: Optional[str] = None
    ) -> WorkspaceList:
        """Return a page of workspaces visible to the authenticated user."""

        page, page_size = self.validate_pagination(page, page_size)
        params: Dict[str, Any] = {"page": page, "page_size": page_size}
        if search is not None:
            params["search"] = self.validate_identifier(search, "search")
        return WorkspaceList.model_validate(
            self._request_object("GET", "/workspaces/my-workspaces", params=params)
        )

    def list_workspace_members(self, workspace_id: str) -> List[UserSummary]:
        """Return members of a workspace."""

        workspace_id = self._validate_path_identifier(workspace_id, "workspace_id")
        return [
            UserSummary.model_validate(item)
            for item in self._request_array("GET", f"/workspaces/{workspace_id}/users")
        ]

    def add_workspace_member(
        self, workspace_id: str, *, user_id: Optional[str] = None, email: Optional[str] = None
    ) -> Dict[str, Any]:
        """Add one workspace member by user ID or email."""

        workspace_id = self._validate_path_identifier(workspace_id, "workspace_id")
        if (user_id is None) == (email is None):
            raise ValueError("Provide exactly one of user_id or email")
        if user_id is not None:
            path = f"/workspaces/{workspace_id}/users/add"
            payload = {"user_id": self._validate_path_identifier(user_id, "user_id")}
        else:
            path = f"/workspaces/{workspace_id}/users/add-by-email"
            payload = {"email": self.validate_identifier(email, "email")}
        return self._request_object("POST", path, json=payload)

    def remove_workspace_member(self, workspace_id: str, user_id: str) -> Dict[str, Any]:
        """Remove one workspace member."""

        workspace_id = self._validate_path_identifier(workspace_id, "workspace_id")
        user_id = self._validate_path_identifier(user_id, "user_id")
        return self._request_object(
            "DELETE", f"/workspaces/{workspace_id}/users/remove", json={"user_id": user_id}
        )

    def add_workspace_members(self, workspace_id: str, emails: List[str]) -> Dict[str, Any]:
        """Add a nonempty batch of workspace members by email."""

        workspace_id = self._validate_path_identifier(workspace_id, "workspace_id")
        if not isinstance(emails, list) or not emails:
            raise ValueError("emails must be a non-empty list")
        users = [
            {"email": self.validate_identifier(email, f"emails[{index}]")}
            for index, email in enumerate(emails)
        ]
        return self._request_object(
            "POST",
            f"/workspaces/{workspace_id}/users/bulk-add",
            json={"users": users},
        )

    # Projects
    def create_project(self, workspace_id: str, *, name: str, description: str = "") -> Project:
        """Create and return a project in a workspace."""

        workspace_id = self._validate_path_identifier(workspace_id, "workspace_id")
        name = self.validate_identifier(name, "name")
        if not isinstance(description, str):
            raise ValueError("description must be a string")
        return Project.model_validate(
            self._request_object(
                "POST",
                "/projects/create",
                json={"name": name, "description": description, "workspace_id": workspace_id},
            )
        )

    def get_project(self, project_id: str) -> Project:
        """Return a project by ID."""

        project_id = self._validate_path_identifier(project_id, "project_id")
        return Project.model_validate(self._request_object("GET", f"/projects/{project_id}"))

    def update_project(self, project_id: str, *, name: str, description: str = "") -> Project:
        """Update and return a project."""

        project_id = self._validate_path_identifier(project_id, "project_id")
        name = self.validate_identifier(name, "name")
        if not isinstance(description, str):
            raise ValueError("description must be a string")
        current = self.get_project(project_id)
        data = self._request_object(
            "PUT", f"/projects/{project_id}", json={"name": name, "description": description}
        )
        return Project.model_validate({**current.model_dump(), **data, "id": project_id})

    def delete_project(self, project_id: str) -> Dict[str, Any]:
        """Delete a project and return the platform confirmation."""

        project_id = self._validate_path_identifier(project_id, "project_id")
        return self._request_object("DELETE", f"/projects/{project_id}")

    def list_projects(
        self,
        workspace_id: str,
        *,
        page: int = 1,
        page_size: int = 10,
        search: Optional[str] = None,
    ) -> ProjectList:
        """Return a page of projects in a workspace."""

        workspace_id = self._validate_path_identifier(workspace_id, "workspace_id")
        page, page_size = self.validate_pagination(page, page_size)
        params: Dict[str, Any] = {"page": page, "page_size": page_size}
        if search is not None:
            params["search"] = self.validate_identifier(search, "search")
        return ProjectList.model_validate(
            self._request_object("GET", f"/projects/workspace/{workspace_id}", params=params)
        )

    def list_my_projects(self, *, page: int = 1, page_size: int = 10) -> ProjectList:
        """Return a page of projects visible to the authenticated user."""

        page, page_size = self.validate_pagination(page, page_size)
        return ProjectList.model_validate(
            self._request_object(
                "GET", "/projects/my", params={"page": page, "page_size": page_size}
            )
        )

    def list_project_members(self, project_id: str) -> List[UserSummary]:
        """Return members of a project."""

        project_id = self._validate_path_identifier(project_id, "project_id")
        return [
            UserSummary.model_validate(item)
            for item in self._request_array("GET", f"/projects/{project_id}/users")
        ]

    def add_project_member(
        self, project_id: str, *, user_id: Optional[str] = None, email: Optional[str] = None
    ) -> Dict[str, Any]:
        """Add one project member by user ID or email."""

        project_id = self._validate_path_identifier(project_id, "project_id")
        if (user_id is None) == (email is None):
            raise ValueError("Provide exactly one of user_id or email")
        if user_id is not None:
            path = f"/projects/{project_id}/users/add"
            payload = {"user_id": self._validate_path_identifier(user_id, "user_id")}
        else:
            path = f"/projects/{project_id}/users/add-by-email"
            payload = {"email": self.validate_identifier(email, "email")}
        return self._request_object("POST", path, json=payload)

    def remove_project_member(self, project_id: str, user_id: str) -> Dict[str, Any]:
        """Remove one project member."""

        project_id = self._validate_path_identifier(project_id, "project_id")
        user_id = self._validate_path_identifier(user_id, "user_id")
        return self._request_object(
            "DELETE", f"/projects/{project_id}/users/remove", json={"user_id": user_id}
        )

    # Experiments
    def create_experiment(self, project_id: str, *, name: str, description: str = "") -> Experiment:
        """Create and return an experiment in a project."""

        project_id = self._validate_path_identifier(project_id, "project_id")
        name = self.validate_identifier(name, "name")
        if not isinstance(description, str):
            raise ValueError("description must be a string")
        owner_id = self._current_user_id()
        result = self._request_object(
            "POST",
            "/experiments/create",
            json={
                "owner_id": owner_id,
                "name": name,
                "description": description,
                "project_id": project_id,
            },
        )
        return Experiment.model_validate(result)

    def get_experiment(self, experiment_id: str) -> Experiment:
        """Return an experiment by ID."""

        experiment_id = self._validate_path_identifier(experiment_id, "experiment_id")
        return Experiment.model_validate(
            self._request_object("GET", f"/experiments/{experiment_id}")
        )

    def update_experiment(
        self, experiment_id: str, *, name: str, description: str = ""
    ) -> Experiment:
        """Update and return an experiment."""

        experiment_id = self._validate_path_identifier(experiment_id, "experiment_id")
        name = self.validate_identifier(name, "name")
        if not isinstance(description, str):
            raise ValueError("description must be a string")
        current = self.get_experiment(experiment_id)
        data = self._request_object(
            "PUT",
            f"/experiments/{experiment_id}",
            json={"name": name, "description": description},
        )
        return Experiment.model_validate({**current.model_dump(), **data, "id": experiment_id})

    def delete_experiment(self, experiment_id: str) -> Dict[str, Any]:
        """Delete an experiment and return the platform confirmation."""

        experiment_id = self._validate_path_identifier(experiment_id, "experiment_id")
        return self._request_object("DELETE", f"/experiments/{experiment_id}")

    def list_experiments(
        self,
        project_id: str,
        *,
        page: int = 1,
        page_size: int = 10,
        search: Optional[str] = None,
    ) -> ExperimentList:
        """Return a page of experiments in a project."""

        project_id = self._validate_path_identifier(project_id, "project_id")
        page, page_size = self.validate_pagination(page, page_size)
        params: Dict[str, Any] = {"page": page, "page_size": page_size}
        if search is not None:
            params["search"] = self.validate_identifier(search, "search")
        return ExperimentList.model_validate(
            self._request_object("GET", f"/experiments/project/{project_id}", params=params)
        )

    def list_my_experiments(self, *, page: int = 1, page_size: int = 10) -> ExperimentList:
        """Return a page of experiments visible to the authenticated user."""

        page, page_size = self.validate_pagination(page, page_size)
        return ExperimentList.model_validate(
            self._request_object(
                "GET", "/experiments/my", params={"page": page, "page_size": page_size}
            )
        )

    def list_workspace_experiments(
        self, workspace_id: str, *, page: int = 1, page_size: int = 10
    ) -> ExperimentList:
        """Return a page of experiments in a workspace."""

        workspace_id = self._validate_path_identifier(workspace_id, "workspace_id")
        page, page_size = self.validate_pagination(page, page_size)
        return ExperimentList.model_validate(
            self._request_object(
                "GET",
                f"/experiments/workspace/{workspace_id}",
                params={"page": page, "page_size": page_size},
            )
        )

    def list_experiment_members(self, experiment_id: str) -> List[UserSummary]:
        """Return members of an experiment."""

        experiment_id = self._validate_path_identifier(experiment_id, "experiment_id")
        return [
            UserSummary.model_validate(item)
            for item in self._request_array("GET", f"/experiments/{experiment_id}/users")
        ]

    def add_experiment_member(self, experiment_id: str, user_id: str) -> Dict[str, Any]:
        """Add one experiment member by user ID."""

        experiment_id = self._validate_path_identifier(experiment_id, "experiment_id")
        user_id = self._validate_path_identifier(user_id, "user_id")
        return self._request_object(
            "POST", f"/experiments/{experiment_id}/users/add", json={"user_id": user_id}
        )

    def remove_experiment_member(self, experiment_id: str, user_id: str) -> Dict[str, Any]:
        """Remove one experiment member."""

        experiment_id = self._validate_path_identifier(experiment_id, "experiment_id")
        user_id = self._validate_path_identifier(user_id, "user_id")
        return self._request_object(
            "DELETE",
            f"/experiments/{experiment_id}/users/remove",
            json={"user_id": user_id},
        )

    def associate_compute_resource(
        self, experiment_id: str, compute_resource_id: str
    ) -> Dict[str, Any]:
        """Associate an experiment with a discovered compute resource."""

        experiment_id = self._validate_path_identifier(experiment_id, "experiment_id")
        compute_resource_id = self._validate_path_identifier(
            compute_resource_id, "compute_resource_id"
        )
        return self._request_object(
            "POST",
            f"/experiments/{experiment_id}/associate-compute-resource",
            json={"compute_resource_id": compute_resource_id},
        )

    @staticmethod
    def default_problem_name(method: str, detail: Optional[str] = None) -> str:
        """Return a UTC-timestamped default problem name."""

        method = Client.validate_identifier(method, "method")
        if detail is not None:
            detail = Client.validate_identifier(detail, "detail")
        timestamp = (
            datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        )
        prefix = f"SDK {method.upper()} problem"
        if detail:
            prefix = f"{prefix}: {detail}"
        return f"{prefix} - {timestamp}"

    def resolve_experiment(
        self,
        name: str,
        *,
        timeout: Optional[float] = None,
    ) -> str:
        """Resolve an exact experiment name within the authenticated organization."""
        normalized_name = self.validate_identifier(name, "experiment name")
        if normalized_name not in self._experiment_ids:
            request_options = {} if timeout is None else {"timeout": timeout}
            data = self._request_object(
                "GET",
                "/experiments/by-name",
                params={"name": normalized_name},
                **request_options,
            )
            experiment_id = data.get("experiment_id")
            if not experiment_id:
                raise APIError("Experiment lookup response did not include an experiment ID")
            self._experiment_ids[normalized_name] = self._validate_path_identifier(
                experiment_id,
                "experiment_id",
            )
        return self._experiment_ids[normalized_name]

    def _select_experiment(
        self,
        experiment_id: Optional[str],
        experiment_name: Optional[str],
        *,
        timeout: Optional[float] = None,
    ) -> str:
        if experiment_id is not None:
            return self._validate_path_identifier(experiment_id, "experiment_id")
        if experiment_name is not None:
            return self.resolve_experiment(
                self.validate_identifier(experiment_name, "experiment_name"),
                timeout=timeout,
            )
        if self.experiment_id is not None:
            return self.experiment_id
        if self.experiment_name is not None:
            return self.resolve_experiment(self.experiment_name, timeout=timeout)
        return self.resolve_experiment(self.DEFAULT_EXPERIMENT_NAME, timeout=timeout)

    def create_problem(
        self,
        payload: Dict[str, Any],
        *,
        timeout: Optional[float] = None,
    ) -> Problem:
        """Create and return a validated platform problem record."""

        if not isinstance(payload, dict):
            raise ValueError("problem payload must be a dictionary")
        payload = dict(payload)
        for field in ("name", "method"):
            if field not in payload:
                raise ValueError(f"problem payload must include {field}")
            payload[field] = self.validate_identifier(payload[field], f"problem {field}")
        request_options = {} if timeout is None else {"timeout": timeout}
        return Problem.model_validate(
            self._request_object(
                "POST",
                "/problems/create",
                json=payload,
                **request_options,
            )
        )

    def get_problem(self, problem_id: str, *, timeout: Optional[float] = None) -> Problem:
        """Return a platform problem by ID."""

        problem_id = self._validate_path_identifier(problem_id, "problem_id")
        request_options = {} if timeout is None else {"timeout": timeout}
        return Problem.model_validate(
            self._request_object(
                "GET",
                f"/problems/{problem_id}",
                **request_options,
            )
        )

    def _get_recovery_problem(self, job: Job, *, timeout: Optional[float] = None) -> Problem:
        """Read the registered input when its version can be linked to the job."""

        if job.problem_id is None:
            raise APIError(f"Job {job.id} has no registered problem for source verification")
        problem = self.get_problem(job.problem_id, timeout=timeout)
        if not self._same_identifier(job.problem_id, problem.id):
            raise APIError(f"Job {job.id} returned an unrelated registered problem")
        submitted_at, updated_at = job.created_at, problem.updated_at
        if (
            submitted_at is None or submitted_at.utcoffset() is None
            or updated_at is None or updated_at.utcoffset() is None
            or updated_at > submitted_at
        ):
            raise APIError(f"Cannot verify the registered problem version for job {job.id}")
        return problem

    def list_problems(self, *, page: int = 1, page_size: int = 10) -> ProblemList:
        """Return a page of platform problems."""

        page, page_size = self.validate_pagination(page, page_size)
        data = self._request_object(
            "GET", "/problems/", params={"page": page, "page_size": page_size}
        )
        return ProblemList.model_validate(data)

    def update_problem(self, problem_id: str, payload: Dict[str, Any]) -> Problem:
        """Update and return a platform problem."""

        problem_id = self._validate_path_identifier(problem_id, "problem_id")
        if not isinstance(payload, dict) or not payload:
            raise ValueError("problem update payload must be a non-empty dictionary")
        payload = dict(payload)
        for field in ("name", "method"):
            if field in payload:
                payload[field] = self.validate_identifier(payload[field], f"problem {field}")
        return Problem.model_validate(
            self._request_object("PUT", f"/problems/{problem_id}", json=payload)
        )

    def delete_problem(
        self,
        problem_id: str,
        *,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Delete a problem and return the platform confirmation."""

        problem_id = self._validate_path_identifier(problem_id, "problem_id")
        request_options = {} if timeout is None else {"timeout": timeout}
        return self._request_object(
            "DELETE",
            f"/problems/{problem_id}",
            **request_options,
        )

    def submit_job(
        self,
        problem_id: str,
        *,
        experiment_id: Optional[str] = None,
        experiment_name: Optional[str] = None,
        compute_resource_id: Optional[str] = None,
        method: Optional[str] = None,
        scheduled_at: Optional[Union[str, datetime]] = None,
        timeout: Optional[float] = None,
        hardware: Optional[str] = None,
        tier: Optional[str] = None,
    ) -> JobSubmission:
        """Submit one existing problem and return its job acknowledgement.

        ``hardware`` (``"auto"``, ``"cpu"`` or ``"gpu"``) and ``tier`` (``"auto"`` or a tier
        name such as ``"T1"``) restrict where the platform runs the job; both default to
        platform routing.
        """

        problem_id = self._validate_path_identifier(problem_id, "problem_id")
        if experiment_id is not None:
            experiment_id = self._validate_path_identifier(experiment_id, "experiment_id")
        if experiment_name is not None:
            experiment_name = self.validate_identifier(experiment_name, "experiment_name")
        if compute_resource_id is not None:
            compute_resource_id = self._validate_path_identifier(
                compute_resource_id,
                "compute_resource_id",
            )
        if method is not None:
            method = self.validate_identifier(method, "method")
        if scheduled_at is not None:
            scheduled_at = self.validate_scheduled_at(scheduled_at)
            if datetime.fromisoformat(scheduled_at) <= datetime.now(timezone.utc):
                raise ValueError("scheduled_at must be in the future")
        routing = self._routing_fields(hardware, tier)
        selected_experiment = self._select_experiment(
            experiment_id,
            experiment_name,
            timeout=timeout,
        )
        payload: Dict[str, Any] = {
            "problem_id": problem_id,
            "experiment_id": selected_experiment,
            **routing,
        }
        if compute_resource_id:
            payload["compute_resource_id"] = compute_resource_id
        if method:
            payload["method"] = method
        if scheduled_at:
            payload.update({"is_scheduled": True, "scheduled_at": scheduled_at})
        request_options = {} if timeout is None else {"timeout": timeout}
        data = self._request_object(
            "POST",
            "/jobs/opt",
            json=payload,
            **request_options,
        )
        return self._job_acknowledgement(data, problem_id)

    def schedule_job(
        self,
        problem_id: str,
        scheduled_at: Union[str, datetime],
        *,
        experiment_id: Optional[str] = None,
        experiment_name: Optional[str] = None,
        compute_resource_id: Optional[str] = None,
        method: Optional[str] = None,
        hardware: Optional[str] = None,
        tier: Optional[str] = None,
    ) -> JobSubmission:
        """Schedule one existing classical job at least 10 minutes ahead.

        ``scheduled_at`` must carry a timezone offset. ``hardware`` and ``tier`` select
        hardware and tier as in ``submit_job``.
        """

        problem_id = self._validate_path_identifier(problem_id, "problem_id")
        scheduled_at = self.validate_scheduled_at(scheduled_at)
        earliest = datetime.now(timezone.utc) + timedelta(minutes=10)
        if datetime.fromisoformat(scheduled_at) < earliest:
            raise ValueError("scheduled_at must be at least 10 minutes in the future")
        routing = self._routing_fields(hardware, tier)
        if experiment_id is not None:
            experiment_id = self._validate_path_identifier(experiment_id, "experiment_id")
        if experiment_name is not None:
            experiment_name = self.validate_identifier(experiment_name, "experiment_name")
        if compute_resource_id is not None:
            compute_resource_id = self._validate_path_identifier(
                compute_resource_id,
                "compute_resource_id",
            )
        if method is not None:
            method = self.validate_identifier(method, "method")
        selected_experiment = self._select_experiment(experiment_id, experiment_name)
        payload = {
            "problem_id": problem_id,
            "experiment_id": selected_experiment,
            "scheduled_at": scheduled_at,
            **routing,
        }
        if compute_resource_id:
            payload["compute_resource_id"] = compute_resource_id
        if method:
            payload["method"] = method
        data = self._request_object("POST", "/jobs/opt/schedule", json=payload)
        return self._job_acknowledgement(data, problem_id)

    @staticmethod
    def _same_identifier(expected: str, actual: str) -> bool:
        if expected == actual:
            return True
        try:
            return UUID(expected) == UUID(actual)
        except ValueError:
            return False

    @staticmethod
    def _job_acknowledgement(data: Dict[str, Any], problem_id: str) -> JobSubmission:
        try:
            submission = JobSubmission.model_validate(data)
            reported_id = submission.job.problem_id
            if reported_id is not None and not Client._same_identifier(problem_id, reported_id):
                raise ValueError("Job acknowledgement identifies a different problem")
        except ValueError as exc:
            record = data.get("job")
            job_id = (record.get("id") or record.get("ID")) if isinstance(record, dict) else None
            if isinstance(job_id, str) and Client._PATH_IDENTIFIER_PATTERN.fullmatch(job_id):
                note = f"Inspect job {job_id} for problem {problem_id} before retrying the submission"
            else:
                note = f"Inspect jobs for problem {problem_id} before retrying the submission"
            _add_exception_note(exc, note)
            raise
        return submission

    def get_job(self, job_id: str, *, timeout: Optional[float] = None) -> Job:
        """Return a platform job by ID."""

        job_id = self._validate_path_identifier(job_id, "job_id")
        request_options = {} if timeout is None else {"timeout": timeout}
        job = Job.model_validate(self._request_object("GET", f"/jobs/{job_id}", **request_options))
        if not self._same_identifier(job_id, job.id):
            raise APIError(f"Platform returned a different job for job ID {job_id}")
        return job

    def cancel_job(self, job_id: str) -> Dict[str, Any]:
        """Request job cancellation and return the platform confirmation."""

        job_id = self._validate_path_identifier(job_id, "job_id")
        return self._request_object("DELETE", f"/jobs/{job_id}")

    def list_jobs(
        self,
        *,
        page: int = 1,
        page_size: int = 10,
        period: Optional[str] = None,
        status: Optional[JobStatus | str] = None,
        compute_resource_id: Optional[str] = None,
        method: Optional[str] = None,
        tier: Optional[str] = None,
        search: Optional[str] = None,
    ) -> JobList:
        """Return a filtered page of the authenticated user's jobs.

        ``method`` and ``tier`` match exactly, ignoring case. ``search`` matches part of a job's
        name or ID.
        """

        params = self._validated_job_list_params(
            {
                key: value
                for key, value in {
                    "page": page,
                    "page_size": page_size,
                    "period": period,
                    "status": status,
                    "compute_resource_id": compute_resource_id,
                    "method": method,
                    "tier": tier,
                    "search": search,
                }.items()
                if value is not None or key in {"page", "page_size"}
            },
            self._USER_JOB_LIST_PARAM_NAMES,
        )
        return JobList.model_validate(self._request_object("GET", "/jobs/user", params=params))

    def list_problem_jobs(self, problem_id: str, **params: Any) -> JobList:
        """Return jobs created for one problem."""

        problem_id = self._validate_path_identifier(problem_id, "problem_id")
        params = self._validated_job_list_params(params, self._PROBLEM_JOB_LIST_PARAM_NAMES)
        return JobList.model_validate(
            self._request_object("GET", f"/jobs/problem/{problem_id}", params=params)
        )

    def list_experiment_jobs(
        self,
        experiment_id: Optional[str] = None,
        *,
        experiment_name: Optional[str] = None,
        **params: Any,
    ) -> JobList:
        """Return jobs associated with one selected experiment."""

        if experiment_id is not None:
            experiment_id = self._validate_path_identifier(experiment_id, "experiment_id")
        if experiment_name is not None:
            experiment_name = self.validate_identifier(experiment_name, "experiment_name")
        params = self._validated_job_list_params(params)
        selected_experiment = self._select_experiment(experiment_id, experiment_name)
        return JobList.model_validate(
            self._request_object("GET", f"/jobs/experiment/{selected_experiment}", params=params)
        )

    def list_solvers(
        self,
        *,
        method: Optional[str] = None,
        hardware: Optional[str] = None,
        active_only: bool = False,
    ) -> List[ComputeResource]:
        """Return compute resources, optionally filtered by method, hardware and state.

        ``hardware="qpu"`` returns the quantum devices; pass a device's ``device_name`` to
        ``QuantumRun(device_name=...)``. The platform lists only devices that are in service.
        """

        if not isinstance(active_only, bool):
            raise ValueError("active_only must be a boolean")
        if hardware is not None:
            if not isinstance(hardware, str):
                raise TypeError("hardware must be 'qpu' or 'auto'")
            hardware = hardware.strip().lower()
            if hardware in {"cpu", "gpu"}:
                raise ValueError(
                    "CPU and GPU are solver tiers rather than separate resources; list solvers "
                    "with list_solvers(method=...) and choose the hardware with hardware= when "
                    "solving"
                )
            if hardware not in {"qpu", "auto"}:
                raise ValueError(f"hardware must be 'qpu' or 'auto', not {hardware!r}")
        expected = (
            re.findall(
                r"[A-Z0-9]+",
                self.validate_identifier(method, "method").upper(),
            )
            if method is not None
            else None
        )
        if expected == []:
            raise ValueError("method must contain at least one letter or number")
        resources = [
            ComputeResource.model_validate(item)
            for item in self._request_array("GET", "/compute-resources/")
        ]
        if expected is not None:

            def matches(resource):
                source = resource.type or resource.backend_name
                words = re.findall(r"[A-Z0-9]+", (source or "").upper())
                return words[: len(expected)] == expected

            resources = [r for r in resources if matches(r)]
        if hardware == "qpu":
            resources = [r for r in resources if (r.type or "").strip().upper() == "QPU"]
        if active_only:
            resources = [r for r in resources if (r.status or "").lower() == "active"]
        return resources

    def get_solver(self, resource_id: str) -> ComputeResource:
        """Return one compute resource by ID."""

        resource_id = self._validate_path_identifier(resource_id, "resource_id")
        return ComputeResource.model_validate(
            self._request_object("GET", f"/compute-resources/{resource_id}")
        )

    def _upload_file_size(self, path: Path) -> int:
        if not path.is_file():
            raise FileNotFoundError(f"Upload file not found: {path}")
        size = path.stat().st_size
        if size > self.MAX_UPLOAD_BYTES:
            remedy = ("Use a smaller archive or solve it locally" if path.suffix.lower() == ".gz"
                      else "Compress it with gzip (.lp.gz or .mps.gz) or solve it locally")
            raise ValueError(
                f"{path.name} exceeds the QpiAI Platform upload limit of "
                f"{self.MAX_UPLOAD_BYTES // 2**20} MiB ({size:,} bytes). {remedy}"
            )
        return size

    def upload_file(
        self,
        path: Path,
        *,
        user_id: Optional[str] = None,
        organization_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
        project_id: Optional[str] = None,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Upload a model file and return its platform storage record."""

        path = Path(path)
        size = self._upload_file_size(path)
        if user_id is not None:
            user_id = self._validate_path_identifier(user_id, "user_id")
        if organization_id is not None:
            organization_id = self._validate_path_identifier(organization_id, "organization_id")
        if workspace_id is not None:
            workspace_id = self._validate_path_identifier(workspace_id, "workspace_id")
        if project_id is not None:
            project_id = self._validate_path_identifier(project_id, "project_id")
        if not user_id or not organization_id:
            user = self.me(timeout=timeout)
            user_id = user_id or user.get("id") or user.get("ID") or user.get("user_id")
            organization_id = organization_id or user.get("organization_id")
        if not user_id or not organization_id:
            raise APIError("Current user response did not include user and organization IDs")
        user_id = self._validate_path_identifier(user_id, "user_id")
        organization_id = self._validate_path_identifier(organization_id, "organization_id")
        data = {"user_id": user_id, "organization_id": organization_id}
        if workspace_id:
            data["workspace_id"] = workspace_id
        if project_id:
            data["project_id"] = project_id
        body = _StreamedUpload(data, "file", path, size)
        try:
            request_options = {} if timeout is None else {"timeout": timeout}
            response = self._request(
                "POST",
                "/storage/upload",
                data=body,
                headers={"Content-Type": body.content_type},
                **request_options,
            )
        finally:
            body.close()
        payload = self._response_object(response, "Storage upload")
        storage = payload.get("storage")
        if not isinstance(storage, dict):
            raise APIError("Storage upload response did not include a storage object")
        return storage

    def download_result(
        self,
        s3_path: str,
        *,
        timeout: Optional[float] = None,
    ) -> Any:
        """Download and decode a JSON result by its S3 path."""

        s3_path = self.validate_identifier(s3_path, "s3_path")
        request_options = {} if timeout is None else {"timeout": timeout}
        data = self._request_object(
            "POST",
            "/storage/download/by-s3-path",
            json={"s3_path": s3_path},
            **request_options,
        )
        return self._download_presigned_result(data, timeout=timeout)

    def download_result_by_id(
        self,
        storage_id: str,
        *,
        timeout: Optional[float] = None,
    ) -> Any:
        """Download and decode a JSON result by storage ID."""

        storage_id = self._validate_path_identifier(storage_id, "storage_id")
        request_options = {} if timeout is None else {"timeout": timeout}
        data = self._request_object(
            "GET",
            f"/storage/download/{storage_id}",
            **request_options,
        )
        return self._download_presigned_result(data, timeout=timeout)

    def delete_storage(
        self,
        storage_id: str,
        *,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Delete a storage record and return the platform confirmation."""

        storage_id = self._validate_path_identifier(storage_id, "storage_id")
        request_options = {} if timeout is None else {"timeout": timeout}
        return self._request_object(
            "DELETE",
            f"/storage/{storage_id}",
            **request_options,
        )

    def _download_presigned_result(
        self,
        data: Any,
        *,
        timeout: Optional[float] = None,
    ) -> Any:
        if not isinstance(data, dict) or not isinstance(data.get("presigned_url"), str):
            raise APIError("Storage download response did not include a presigned URL")
        request_timeout = (
            self.timeout if timeout is None else self.validate_timeout(timeout, "timeout")
        )
        response = self.session.get(data["presigned_url"], timeout=request_timeout)
        if response.status_code >= 400:
            self._raise_api_error(response)
        try:
            return response.json()
        except ValueError as exc:
            raise APIError(
                "Stored solver result is not valid JSON",
                status_code=response.status_code,
            ) from exc

    def stream_job(
        self,
        job_id: str,
        *,
        connect_timeout: Optional[float] = None,
        read_timeout: float = 30.0,
    ) -> Iterator[SSEEvent]:
        """Yield decoded server-sent events for one job."""

        return self._stream_job(job_id, connect_timeout=connect_timeout, read_timeout=read_timeout)

    def _stream_job(
        self,
        job_id: str,
        *,
        connect_timeout: Optional[float],
        read_timeout: float,
        stop: Optional[Event] = None,
    ) -> Iterator[SSEEvent]:
        job_id = self._validate_path_identifier(job_id, "job_id")
        connect_timeout = self.validate_timeout(
            self.timeout if connect_timeout is None else connect_timeout,
            "connect_timeout",
        )
        read_timeout = self.validate_timeout(read_timeout, "read_timeout")
        response = self._request(
            "GET",
            f"/jobs/{job_id}/events",
            stream=True,
            timeout=(connect_timeout, read_timeout),
            headers={"Accept": "text/event-stream"},
        )
        event_name = ""
        data_lines: List[str] = []
        first_line = True

        def make_event():
            value = "\n".join(data_lines)
            try:
                value = json.loads(value)
            except (TypeError, ValueError):
                pass
            return SSEEvent(event=event_name or "message", data=value)

        try:
            for raw_line in response.iter_lines(decode_unicode=False):
                if stop is not None and stop.is_set():
                    return
                if isinstance(raw_line, bytes):
                    try:
                        line = raw_line.decode("utf-8")
                    except UnicodeDecodeError as exc:
                        raise requests.exceptions.ContentDecodingError(
                            "Job event stream contained invalid UTF-8"
                        ) from exc
                elif isinstance(raw_line, str):
                    line = raw_line
                else:
                    raise requests.exceptions.ContentDecodingError(
                        "Job event stream returned a non-text line"
                    )
                if first_line:
                    line = line.removeprefix("\N{ZERO WIDTH NO-BREAK SPACE}")
                    first_line = False
                if line == "":
                    if data_lines:
                        yield make_event()
                    event_name, data_lines = "", []
                elif line.startswith(":"):
                    continue
                else:
                    field, separator, value = line.partition(":")
                    if separator and value.startswith(" "):
                        value = value[1:]
                    if field == "event":
                        event_name = value
                    elif field == "data":
                        data_lines.append(value)
        finally:
            response.close()

    def _poll_job(self, job_id, *, deadline, timeout, poll_interval, stop: Event):
        while not stop.is_set() and time.monotonic() < deadline:
            remaining = max(1e-6, deadline - time.monotonic())
            try:
                job = self.get_job(job_id, timeout=min(self.timeout, remaining))
            except (requests.RequestException, APIError) as exc:
                if isinstance(exc, APIError) and not self._is_transient_api_error(exc):
                    raise
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Job {job_id} did not complete within {timeout}s") from None
                stop.wait(min(poll_interval, TIMEOUT_MAX, max(0.0, deadline - time.monotonic())))
            else:
                if time.monotonic() < deadline:
                    return job
                break
        raise TimeoutError(f"Job {job_id} did not complete within {timeout}s")

    def wait_for_job(
        self,
        job_id: str,
        *,
        timeout: float = 5400.0,
        poll_interval: float = 5.0,
        use_sse: bool = True,
    ) -> Job:
        """Wait for completion through SSE with bounded polling fallback."""

        job_id = self._validate_path_identifier(job_id, "job_id")
        timeout = self.validate_timeout(timeout, "timeout")
        poll_interval = self.validate_timeout(poll_interval, "poll_interval")
        use_sse = self.validate_boolean(use_sse, "use_sse")
        deadline = time.monotonic() + timeout
        stop = Event()
        completion: Queue[Job | BaseException] = Queue(maxsize=1)

        def monitor() -> None:
            try:
                job = self._wait_for_job(job_id, deadline, timeout, poll_interval, use_sse, stop)
            except BaseException as exc:
                completion.put_nowait(exc)
            else:
                completion.put_nowait(job)

        # Requests timeouts limit socket inactivity. Keep the caller's deadline independent
        # of a read that stays active through heartbeats or a slowly delivered response body.
        Thread(target=copy_context().run, args=(monitor,), name="qpiai-opt-job-monitor", daemon=True).start()
        try:
            while True:
                remaining = max(0.0, deadline - time.monotonic())
                try:
                    result = completion.get(timeout=min(remaining, TIMEOUT_MAX))
                except Empty:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"Job {job_id} did not complete within {timeout}s") from None
                else:
                    break
        finally:
            stop.set()
        if isinstance(result, BaseException):
            raise result
        return result

    def _wait_for_job(self, job_id, deadline, timeout, poll_interval, use_sse, stop: Event) -> Job:
        initial = self._poll_job(
            job_id, deadline=deadline, timeout=timeout, poll_interval=poll_interval, stop=stop
        )
        self._raise_unknown_status(initial)
        if initial.normalized_status in self._TERMINAL_JOB_STATES:
            return self._terminal_job(initial)
        if use_sse:
            for attempt in range(3):
                try:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0 or stop.is_set():
                        raise TimeoutError(f"Job {job_id} did not complete within {timeout}s")
                    with closing(self._stream_job(
                        job_id,
                        connect_timeout=min(self.timeout, remaining),
                        read_timeout=min(30.0, remaining),
                        stop=stop,
                    )) as events:
                        for event in events:
                            if time.monotonic() >= deadline:
                                raise TimeoutError(f"Job {job_id} did not complete within {timeout}s")
                            if event.event in {"done", "error"}:
                                break
                            if isinstance(event.data, dict) and "status" in event.data:
                                status = JobStatus.normalize(event.data["status"])
                                if status in self._TERMINAL_JOB_STATES or status == JobStatus.UNKNOWN:
                                    break
                        else:
                            continue
                    # The stream is a notification. Fetch the job for settled metadata,
                    # and keep polling if the job endpoint still reports an active state.
                    break
                except (requests.RequestException, APIError) as exc:
                    if isinstance(exc, APIError) and not self._is_transient_api_error(exc):
                        raise
                    if time.monotonic() >= deadline:
                        break
                    stop.wait(min(2**attempt, max(0.0, deadline - time.monotonic())))
        while not stop.is_set() and time.monotonic() < deadline:
            job = self._poll_job(
                job_id, deadline=deadline, timeout=timeout, poll_interval=poll_interval, stop=stop
            )
            self._raise_unknown_status(job)
            if job.normalized_status in self._TERMINAL_JOB_STATES:
                return self._terminal_job(job)
            stop.wait(min(poll_interval, TIMEOUT_MAX, max(0.0, deadline - time.monotonic())))
        raise TimeoutError(f"Job {job_id} did not complete within {timeout}s")

    @staticmethod
    def _terminal_job(job: Job) -> Job:
        status = job.normalized_status
        if status == JobStatus.FAILED:
            error = JobFailedError(job.id, job.error or "unknown backend error")
        elif status == JobStatus.CANCELLED:
            error = JobCancelledError(job.id, job.cancellation_reason or job.error or "cancelled")
        elif status == JobStatus.COMPLETED:
            return job
        else:
            raise APIError(f"Job {job.id} is not terminal (status {job.status!r})")
        error.problem_id = job.problem_id
        error.qos_job_ids = tuple(job.qos_job_ids)
        raise error

    @classmethod
    def _validate_classical_job(cls, job: Job, method: str) -> None:
        if job.method and job.method.upper() not in cls._SOLVER_METHODS[method]:
            raise ValueError(f"Job {job.id} is a {job.method} job, not a {method} job")
        if (job.hardware or "").casefold() == "qpu" or (job.solver_tier or "").casefold() == "qpu":
            raise CapabilityError(
                method,
                requested_mode="platform",
                available_providers={},
                reason=f"job {job.id} records QPU circuit execution and has no classical solve result",
                compatible_alternatives=("status(client, job_id)", "result(client, job_id) for circuit data"),
            )

    @classmethod
    def _completed_job(cls, job: Job, method: Optional[str] = None) -> Job:
        """Return a completed job; a failed, cancelled or unknown one raises as a wait does,
        and one of another method than the reading solver's raises ``ValueError``."""

        kind = "Job" if method is None else f"{method} job"
        if method is not None:
            cls._validate_classical_job(job, method)
        cls._raise_unknown_status(job)
        if job.normalized_status in {JobStatus.PENDING, JobStatus.RUNNING}:
            raise RuntimeError(f"{kind} {job.id} is {job.normalized_status.value}, not completed")
        return cls._terminal_job(job)

    @staticmethod
    def _raise_unknown_status(job: Job) -> None:
        if job.normalized_status == JobStatus.UNKNOWN:
            raise APIError(f"Job {job.id} returned unknown status {job.status!r}")

    @staticmethod
    def _is_transient_api_error(error: APIError) -> bool:
        return error.status_code in {408, 425, 429, 500, 502, 503, 504}

    def extract_result(self, job: Job, *, timeout: Optional[float] = None) -> Any:
        """Extract inline or storage-backed data from a Job without checking its state."""

        if not isinstance(job, Job):
            raise TypeError("job must be a platform Job")
        value = job.server_response
        result_id = job.server_response_id
        if value is None or isinstance(value, str) and not value.strip():
            value = None
            if result_id:
                if result_id.startswith("s3://"):
                    value = result_id
                elif isinstance(job.server_response, str) or re.fullmatch(r"[0-9a-fA-F]{24}", result_id):
                    # Job listings omit the legacy response body. The job endpoint
                    # resolves its MongoDB reference and returns the stored response.
                    current = self.get_job(job.id, timeout=timeout)
                    value = current.server_response
                    result_id = current.server_response_id or result_id
                if value is None or isinstance(value, str) and not value.strip():
                    if re.fullmatch(r"[0-9a-fA-F]{24}", result_id):
                        raise APIError(f"Job {job.id} is missing its stored solver result")
                    value = (
                        result_id if result_id.startswith("s3://")
                        else self.download_result_by_id(result_id, timeout=timeout)
                    )
        if isinstance(value, str):
            if value.startswith("s3://"):
                value = self.download_result(value, timeout=timeout)
            else:
                try:
                    value = json.loads(value)
                except ValueError:
                    pass
        if isinstance(value, dict):
            for key in ("result", "results"):
                if key in value and isinstance(value[key], (dict, list)):
                    return value[key]
        return value

    def health(self) -> bool:
        """Return whether the authenticated user endpoint is reachable."""

        try:
            self._request("GET", "/users/me", timeout=5.0)
            return True
        except (requests.RequestException, APIError):
            return False
