"""Bounded retry delays, Retry-After parsing, and live-request pacing."""

from __future__ import annotations

import time
import urllib.error
from collections.abc import Callable, Mapping
from typing import Any

SleepFn = Callable[[float], None]

DEFAULT_MAX_RETRIES = 2
RETRY_AFTER_CEILING_SECONDS = 30.0
BACKOFF_BASE_SECONDS = 0.5
BACKOFF_CAP_SECONDS = 30.0
NON_RETRYABLE_STATUSES = frozenset({400, 401, 403, 404})
HTTP_TOO_MANY_REQUESTS = 429
HTTP_SERVER_ERROR_MIN = 500
HTTP_SERVER_ERROR_MAX = 599


def is_retryable_status(status: int) -> bool:
    """Return True for HTTP 429 and 5xx responses that are safe to retry."""
    if status in NON_RETRYABLE_STATUSES:
        return False
    return status == HTTP_TOO_MANY_REQUESTS or (
        HTTP_SERVER_ERROR_MIN <= status <= HTTP_SERVER_ERROR_MAX
    )


def is_retryable_exception(exc: BaseException) -> bool:
    """Return True for timeout and network failures that are safe to retry."""
    if isinstance(exc, urllib.error.HTTPError):
        return is_retryable_status(int(exc.code))
    return isinstance(exc, TimeoutError | ConnectionError | urllib.error.URLError | OSError)


def _header_map(headers: Any) -> Mapping[str, Any]:
    if isinstance(headers, Mapping):
        return headers
    items = getattr(headers, "items", None)
    if callable(items):
        mapped = items()
        if isinstance(mapped, Mapping):
            return mapped
        try:
            return {str(key): value for key, value in mapped}
        except (TypeError, ValueError):
            return {}
    return {}


def header_value(headers: Any, name: str) -> str | None:
    """Read a header by case-insensitive name."""
    target = name.lower()
    for key, value in _header_map(headers).items():
        if str(key).lower() == target and value is not None:
            text = str(value).strip()
            return text or None
    return None


def parse_retry_after_seconds(headers: Any) -> float | None:
    """Parse a numeric Retry-After header and clamp it to a safe ceiling."""
    raw = header_value(headers, "Retry-After")
    if raw is None:
        return None
    try:
        seconds = float(raw)
    except ValueError:
        return None
    if seconds < 0:
        return 0.0
    return min(seconds, RETRY_AFTER_CEILING_SECONDS)


def backoff_seconds(attempt: int) -> float:
    """Return bounded exponential backoff for a zero-based retry attempt."""
    exponent = max(0, attempt)
    delay = BACKOFF_BASE_SECONDS * (2**exponent)
    return min(BACKOFF_CAP_SECONDS, delay)


def retry_delay_seconds(attempt: int, headers: Any = None) -> float:
    """Honor numeric Retry-After when present, otherwise use exponential backoff."""
    retry_after = parse_retry_after_seconds(headers)
    if retry_after is not None:
        return retry_after
    return backoff_seconds(attempt)


class RequestPacer:
    """Insert an optional fixed pause between successive live HTTP requests."""

    def __init__(self, delay_ms: int = 0, sleep_fn: SleepFn | None = None) -> None:
        self._delay_s = max(0, int(delay_ms)) / 1000.0
        self._sleep = sleep_fn or time.sleep
        self._armed = False

    def wait(self) -> None:
        """Sleep the configured delay before every request after the first."""
        if self._armed and self._delay_s > 0:
            self._sleep(self._delay_s)
        self._armed = True
