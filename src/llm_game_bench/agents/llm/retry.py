"""Transient API retry helpers (rate limits, 5xx, timeouts) and cost estimation."""

from __future__ import annotations

import random
import re
import time
from typing import Any, Callable, TypeVar

T = TypeVar("T")

TRANSIENT_HTTP_STATUS_CODES: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504, 529})
NON_RETRYABLE_HTTP_STATUS_CODES: frozenset[int] = frozenset({400, 401, 403, 404, 422})

_HTTP_STATUS_RE = re.compile(r"\bHTTP\s+(\d{3})\b|\bstatus(?:\s+code)?\s*[:=]?\s*(\d{3})\b", re.IGNORECASE)
_TRANSIENT_CLASS_NAMES: frozenset[str] = frozenset(
    {
        "RateLimitError",
        "APITimeoutError",
        "APIConnectionError",
        "InternalServerError",
        "ServiceUnavailableError",
        "TimeoutException",
        "ConnectTimeout",
        "ReadTimeout",
        "RemoteProtocolError",
    }
)


def extract_http_status_code(exc: BaseException) -> int | None:
    """Best-effort extraction of an HTTP status code from SDK/HTTP exceptions."""
    for candidate in (exc, getattr(exc, "__cause__", None)):
        if candidate is None:
            continue
        code = getattr(candidate, "status_code", None)
        if isinstance(code, int):
            return code
        resp = getattr(candidate, "response", None)
        resp_code = getattr(resp, "status_code", None)
        if isinstance(resp_code, int):
            return resp_code
        match = _HTTP_STATUS_RE.search(str(candidate))
        if match:
            raw = match.group(1) or match.group(2)
            if raw and raw.isdigit():
                return int(raw)
    return None


def extract_retry_after_seconds(exc: BaseException) -> float | None:
    """Read numeric `Retry-After` header (in seconds) if attached to an exception."""
    for candidate in (exc, getattr(exc, "__cause__", None)):
        if candidate is None:
            continue
        resp = getattr(candidate, "response", None)
        headers = getattr(resp, "headers", None)
        if headers is None:
            continue
        raw: Any = None
        if hasattr(headers, "get"):
            raw = headers.get("retry-after") or headers.get("Retry-After")
        if raw is None:
            continue
        try:
            val = float(str(raw).strip())
            if val > 0:
                return val
        except ValueError:
            continue
    return None


def is_transient_api_error(exc: BaseException) -> bool:
    """Return True if `exc` looks like a transient rate-limit, timeout, or 5xx error."""
    status = extract_http_status_code(exc)
    if status is not None:
        if status in NON_RETRYABLE_HTTP_STATUS_CODES:
            return False
        if status in TRANSIENT_HTTP_STATUS_CODES:
            return True

    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True

    cls_name = type(exc).__name__
    if cls_name in _TRANSIENT_CLASS_NAMES:
        return True

    msg = str(exc).lower()
    if any(
        needle in msg
        for needle in (
            "rate limit",
            "rate-limit",
            "too many requests",
            "temporarily unavailable",
            "overloaded",
            "timed out",
            "timeout",
            "connection reset",
        )
    ):
        return True
    return False


def is_unsupported_image_error(exc: BaseException) -> bool:
    """Return True if `exc` indicates a model/provider does not support image inputs."""
    msg = str(exc).lower()
    if "supports_images = false" in msg or "rejected the multimodal image request" in msg:
        return True
    status = extract_http_status_code(exc)
    if status in (400, 422) and any(
        kw in msg
        for kw in (
            "image",
            "vision",
            "multimodal",
            "input_image",
            "image_url",
            "does not support",
            "not supported",
        )
    ):
        return True
    return False


def call_with_retry(
    fn: Callable[[], T],
    *,
    max_retries: int = 5,
    base_delay_s: float = 2.0,
    max_delay_s: float = 60.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> T:
    """Invoke `fn()`, retrying transient rate-limit / 5xx / timeout errors with backoff."""
    attempts = max(0, int(max_retries))
    for attempt in range(attempts + 1):
        try:
            return fn()
        except Exception as exc:
            if attempt >= attempts or not is_transient_api_error(exc):
                raise
            retry_after = extract_retry_after_seconds(exc)
            if retry_after is not None:
                delay = min(max_delay_s, retry_after)
            else:
                exp_delay = base_delay_s * (2**attempt)
                jitter = 0.85 + 0.3 * random.random()
                delay = min(max_delay_s, exp_delay * jitter)
            sleep_fn(max(0.0, delay))
    raise AssertionError("Unreachable")


def estimate_cost_usd(
    *,
    input_tokens: int,
    output_tokens: int,
    input_cost_per_1m: float | None = None,
    output_cost_per_1m: float | None = None,
    reported_cost: float | None = None,
) -> float:
    """Return positive provider-reported cost when present, else compute from per-1M token rates."""
    if isinstance(reported_cost, (int, float)) and reported_cost > 0:
        return float(reported_cost)
    in_rate = float(input_cost_per_1m) if input_cost_per_1m is not None else 0.0
    out_rate = float(output_cost_per_1m) if output_cost_per_1m is not None else 0.0
    if in_rate <= 0.0 and out_rate <= 0.0:
        return 0.0
    return (max(0, input_tokens) * in_rate + max(0, output_tokens) * out_rate) / 1_000_000.0
