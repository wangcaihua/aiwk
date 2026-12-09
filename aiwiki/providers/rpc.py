"""Shared RPC client pooling, concurrency caps, error classification, and retry."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import json
import math
import random
import threading
import time
from typing import Any, TypeVar

import httpx
from openai import APIConnectionError, APIError, APIStatusError, APITimeoutError, OpenAI, Timeout as OpenAITimeout

from aiwiki.errors import ProviderError, ProviderRateLimitError, ProviderTimeoutError

_T = TypeVar("_T")

RETRYABLE_STATUS_CODES = frozenset({408, 409, 425, 429, 500, 502, 503, 504, 529})

_CACHE_LOCK = threading.Lock()
_CLIENT_CACHE: dict[tuple[str | None, str | None, float, float], Any] = {}
_SEMAPHORE_CACHE: dict[tuple[str, str, int], threading.Semaphore] = {}
_DIMS_UNSUPPORTED: set[tuple[str, str]] = set()


def build_httpx_timeout(total_sec: float, connect_sec: float = 10.0) -> OpenAITimeout:
    """Build an OpenAI/httpx Timeout with bounded total and connect durations."""
    total = max(0.1, float(total_sec))
    connect = min(total, max(0.1, float(connect_sec)))
    return OpenAITimeout(total, connect=connect)


def get_openai_client(
    base_url: str | None,
    api_key: str | None,
    *,
    timeout_sec: float = 60.0,
    connect_timeout_sec: float = 10.0,
    openai_cls: Any = OpenAI,
) -> Any:
    """Return a cached thread-safe OpenAI client keyed by endpoint and timeouts."""
    key = (base_url, api_key, round(timeout_sec, 3), round(connect_timeout_sec, 3))
    with _CACHE_LOCK:
        client = _CLIENT_CACHE.get(key)
        if client is None:
            timeout = build_httpx_timeout(timeout_sec, connect_timeout_sec)
            try:
                client = openai_cls(
                    base_url=base_url, api_key=api_key, timeout=timeout, max_retries=0
                )
            except TypeError:
                client = openai_cls(base_url=base_url, api_key=api_key)
            _CLIENT_CACHE[key] = client
        return client


def _normalize_base_url(base_url: str | None) -> str:
    """Normalize endpoint base URL for shared semaphore and dims cache keys."""
    return (base_url or "").strip().rstrip("/")


def get_shared_semaphore(scope: str, base_url: str | None, concurrency: int) -> threading.Semaphore:
    """Return a shared semaphore keyed by (scope, normalized_base_url, concurrency)."""
    limit = max(1, int(concurrency))
    key = (scope, _normalize_base_url(base_url), limit)
    with _CACHE_LOCK:
        sem = _SEMAPHORE_CACHE.get(key)
        if sem is None:
            sem = threading.Semaphore(limit)
            _SEMAPHORE_CACHE[key] = sem
        return sem


def is_dims_supported(base_url: str | None, model_name: str) -> bool:
    """Return whether dimensions parameter is supported for (normalized_base_url, model)."""
    with _CACHE_LOCK:
        return (_normalize_base_url(base_url), model_name) not in _DIMS_UNSUPPORTED


def mark_dims_unsupported(base_url: str | None, model_name: str) -> None:
    """Remember that (normalized_base_url, model) rejects the dimensions parameter."""
    with _CACHE_LOCK:
        _DIMS_UNSUPPORTED.add((_normalize_base_url(base_url), model_name))


def clear_provider_caches() -> None:
    """Close cached clients and clear client, semaphore, and dims caches."""
    with _CACHE_LOCK:
        clients = list(_CLIENT_CACHE.values())
        _CLIENT_CACHE.clear()
        _SEMAPHORE_CACHE.clear()
        _DIMS_UNSUPPORTED.clear()
    for client in clients:
        close_fn = getattr(client, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                pass


def is_timeout_exception(exc: BaseException) -> bool:
    """Return True if exc represents a network or RPC timeout."""
    return isinstance(exc, (APITimeoutError, httpx.TimeoutException, TimeoutError))


def extract_status_code(exc: BaseException) -> int | None:
    """Extract an integer HTTP status code from SDK or httpx exceptions."""
    if hasattr(exc, "status_code"):
        val = getattr(exc, "status_code", None)
        return val if isinstance(val, int) and not isinstance(val, bool) else None
    code = getattr(exc, "code", None)
    if isinstance(code, int) and not isinstance(code, bool):
        return code
    resp = getattr(exc, "response", None)
    if resp is not None:
        r_status = getattr(resp, "status_code", None)
        if isinstance(r_status, int) and not isinstance(r_status, bool):
            return r_status
    return None


def is_retryable_exception(exc: BaseException) -> bool:
    """Classify whether an exception is transient and safe to retry."""
    if is_timeout_exception(exc):
        return True
    if isinstance(exc, (APIConnectionError, httpx.TransportError, ConnectionError)):
        return True
    if isinstance(exc, (APIStatusError, httpx.HTTPStatusError)):
        status = extract_status_code(exc)
        return status is not None and (status in RETRYABLE_STATUS_CODES or status >= 500)
    if isinstance(exc, ProviderError):
        return exc.retryable
    return False


def parse_retry_after(exc: BaseException, *, max_delay: float = 30.0) -> float | None:
    """Parse numeric or HTTP-date Retry-After header clamped to [0, max_delay]."""
    resp = getattr(exc, "response", None)
    headers = getattr(resp, "headers", None) if resp is not None else getattr(exc, "headers", None)
    if headers is None or not hasattr(headers, "get"):
        return None
    raw = headers.get("Retry-After") or headers.get("retry-after")
    if not raw:
        return None
    text = str(raw).strip()
    try:
        secs = float(text)
        return max(0.0, min(max_delay, secs)) if math.isfinite(secs) else None
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(text)
    except (TypeError, ValueError):
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    delta = (dt - datetime.now(timezone.utc)).total_seconds()
    return max(0.0, min(max_delay, delta)) if math.isfinite(delta) else None


def compute_backoff_delay(
    attempt: int,
    *,
    base_delay: float = 0.25,
    max_delay: float = 8.0,
    retry_after: float | None = None,
    jitter_ratio: float = 0.25,
) -> float:
    """Compute exponential backoff delay with symmetric jitter and Retry-After floor."""
    exp = min(max_delay, max(0.0, base_delay) * (2 ** max(0, attempt)))
    jitter = max(0.0, min(1.0, jitter_ratio))
    delay = min(max_delay, exp * random.uniform(1.0 - jitter, 1.0 + jitter))
    if retry_after is not None:
        delay = max(delay, min(max_delay, max(0.0, retry_after)))
    return max(0.0, delay)


def _raise_exhausted_error(
    last_exc: BaseException, *, operation: str, attempts: int, timed_out_by_budget: bool
) -> None:
    status = extract_status_code(last_exc)
    if timed_out_by_budget or is_timeout_exception(last_exc):
        cls: type[ProviderError] = ProviderTimeoutError
        msg = f"{operation} request timed out after {attempts} attempts: {last_exc}"
    elif status == 429:
        cls = ProviderRateLimitError
        msg = f"{operation} request rate-limited (429) after {attempts} attempts: {last_exc}"
    else:
        cls = ProviderError
        msg = f"{operation} request failed after {attempts} attempts: {last_exc}"
    raise cls(
        msg, operation=operation, status_code=status, attempts=attempts, retryable=True
    ) from last_exc


def call_with_retry(
    fn: Callable[[], _T],
    *,
    max_retries: int,
    base_delay: float = 0.25,
    max_delay: float = 8.0,
    total_timeout_sec: float | None = None,
    jitter_ratio: float = 0.25,
    operation: str = "API",
    sleep_fn: Callable[[float], None] | None = None,
) -> _T:
    """Execute fn with bounded retries, exponential backoff, and total time budget."""
    retries = max(0, int(max_retries))
    deadline = (
        time.monotonic() + total_timeout_sec
        if total_timeout_sec is not None and total_timeout_sec > 0
        else None
    )
    sleeper = sleep_fn or time.sleep
    last_exc: BaseException | None = None
    attempts_made = 0
    timed_out_by_budget = False

    for attempt in range(retries + 1):
        attempts_made = attempt + 1
        try:
            return fn()
        except (APIError, httpx.HTTPError, OSError, json.JSONDecodeError, ProviderError) as exc:
            if isinstance(exc, ProviderError) and not exc.retryable:
                raise
            if not is_retryable_exception(exc):
                raise ProviderError(
                    f"{operation} request failed: {exc}",
                    operation=operation,
                    status_code=extract_status_code(exc),
                    attempts=attempts_made,
                    retryable=False,
                ) from exc
            last_exc = exc
            if attempt >= retries:
                break
            delay = compute_backoff_delay(
                attempt,
                base_delay=base_delay,
                max_delay=max_delay,
                retry_after=parse_retry_after(exc, max_delay=max_delay),
                jitter_ratio=jitter_ratio,
            )
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or delay > remaining:
                    timed_out_by_budget = True
                    break
            sleeper(delay)

    assert last_exc is not None
    _raise_exhausted_error(
        last_exc, operation=operation, attempts=attempts_made, timed_out_by_budget=timed_out_by_budget
    )
    raise AssertionError("unreachable")
