"""HTTP URL validation and resilient bounded download helpers."""

from __future__ import annotations

from datetime import datetime, timezone
import email.utils
import http.client
import math
from pathlib import Path
import random
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

from aiwiki.errors import (
    InvalidDocPathError,
    ProviderError,
    ProviderRateLimitError,
    ProviderResponseError,
    ProviderTimeoutError,
)

RETRYABLE_HTTP_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})
DEFAULT_MAX_DOWNLOAD_BYTES = 100 * 1024 * 1024

_CONTENT_TYPE_EXTS = (
    ("pdf", ".pdf"),
    ("png", ".png"),
    ("jpeg", ".jpg"),
    ("jpg", ".jpg"),
    ("webp", ".webp"),
)


def is_http_url(value: str) -> bool:
    """Return True if `value` is an http(s) URL with a network location."""
    parsed = urllib.parse.urlparse(value)
    return parsed.scheme in ("http", "https") and bool(parsed.netloc)


def _parse_retry_after(headers: Any, max_delay: float = 30.0) -> float | None:
    """Parse a Retry-After header (seconds or HTTP-date), clamped to `[0.0, max_delay]`."""
    if headers is None or not hasattr(headers, "get"):
        return None
    raw = headers.get("Retry-After")
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        secs = float(text)
    except (TypeError, ValueError):
        try:
            dt = email.utils.parsedate_to_datetime(text)
        except (TypeError, ValueError, OverflowError):
            return None
        if dt is None:
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        secs = (dt - datetime.now(timezone.utc)).total_seconds()
    if not math.isfinite(secs):
        return None
    return max(0.0, min(max_delay, secs))


def _read_bounded(resp: Any, max_bytes: int) -> bytes:
    """Read response body up to `max_bytes`, raising ProviderResponseError if exceeded."""
    headers = getattr(resp, "headers", None)
    cl = headers.get("Content-Length") if headers is not None and hasattr(headers, "get") else None
    if cl is not None:
        try:
            cl_val = int(str(cl).strip())
        except (TypeError, ValueError):
            cl_val = None
        if cl_val is not None and cl_val > max_bytes:
            raise ProviderResponseError(
                f"Response Content-Length {cl_val} exceeds max size of {max_bytes} bytes"
            )
    try:
        data = resp.read(max_bytes + 1)
    except TypeError:
        data = resp.read()
    if len(data) > max_bytes:
        raise ProviderResponseError(f"Response exceeds max size of {max_bytes} bytes")
    return data


def _backoff_delay(attempt: int, base_delay: float, max_delay: float) -> float:
    """Compute exponential backoff with multiplicative jitter capped at `max_delay`."""
    return min(max_delay, base_delay * (2**attempt) * random.uniform(0.75, 1.25))


def _infer_filename(url: str, content_type: str, default_stem: str, default_ext: str) -> str:
    """Infer a filename from the URL path and Content-Type header."""
    filename = Path(urllib.parse.unquote(urllib.parse.urlparse(url).path)).name or default_stem
    if "." not in filename:
        inferred = next((ext for key, ext in _CONTENT_TYPE_EXTS if key in content_type), "")
        if inferred:
            filename += inferred
        elif default_ext:
            filename += default_ext if default_ext.startswith(".") else f".{default_ext}"
    return filename


def _read_content_type(resp: Any) -> str:
    headers = getattr(resp, "headers", None)
    raw = headers.get("Content-Type", "") if headers is not None and hasattr(headers, "get") else ""
    return str(raw).lower()


def _raise_http_error(url: str, exc: urllib.error.HTTPError) -> None:
    if exc.code == 429:
        raise ProviderRateLimitError(f"HTTP 429 rate limited downloading {url}: {exc}") from exc
    raise ProviderError(
        f"HTTP {exc.code} downloading {url}: {exc}",
        status_code=exc.code,
        retryable=exc.code in RETRYABLE_HTTP_STATUS or exc.code >= 500,
    ) from exc


def download_url_bytes(
    url: str,
    *,
    timeout: float = 30.0,
    max_retries: int = 3,
    base_delay: float = 0.25,
    max_delay: float = 5.0,
    max_bytes: int = DEFAULT_MAX_DOWNLOAD_BYTES,
    default_stem: str = "download",
    default_ext: str = "",
) -> tuple[bytes, str]:
    """Download URL bytes with bounded size, retry/backoff, and filename inference."""
    if not is_http_url(url):
        raise InvalidDocPathError(f"Unsupported or invalid HTTP(S) URL: {url!r}")

    retries = max(0, max_retries)
    ua_headers = {"User-Agent": "aiwiki/0.2 (+https://github.com/aiwiki)"}
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, headers=ua_headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = _read_bounded(resp, max_bytes)
                content_type = _read_content_type(resp)
            return data, _infer_filename(url, content_type, default_stem, default_ext)
        except urllib.error.HTTPError as exc:
            retryable = exc.code in RETRYABLE_HTTP_STATUS or exc.code >= 500
            if retryable and attempt < retries:
                retry_after = _parse_retry_after(getattr(exc, "headers", None))
                delay = retry_after if retry_after is not None else _backoff_delay(attempt, base_delay, max_delay)
                time.sleep(delay)
                continue
            _raise_http_error(url, exc)
        except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException, OSError) as exc:
            is_timeout = isinstance(exc, TimeoutError) or isinstance(getattr(exc, "reason", None), TimeoutError)
            if attempt < retries:
                time.sleep(_backoff_delay(attempt, base_delay, max_delay))
                continue
            if is_timeout:
                raise ProviderTimeoutError(f"Timed out downloading {url}: {exc}") from exc
            raise ProviderError(f"Failed downloading {url}: {exc}", retryable=True) from exc

    raise ProviderError(f"Failed downloading {url}")
