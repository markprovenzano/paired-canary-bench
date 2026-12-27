"""Stdlib OpenAI-compatible chat client with secret and org-id redaction."""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from importlib.metadata import PackageNotFoundError, version
from typing import Any
from urllib.parse import urljoin


def _package_version() -> str:
    try:
        return version("paired-canary-bench")
    except PackageNotFoundError:
        return "0.1.0"


DEFAULT_USER_AGENT = f"paired-canary-bench/{_package_version()}"
DEFAULT_TIMEOUT_SECONDS = 60.0
HTTP_OK_MIN = 200
HTTP_OK_MAX = 299
REDACTED = "[redacted]"
HttpTransport = Callable[[urllib.request.Request, float], tuple[int, str]]

_SK_PREFIX = "".join(["s", "k-"])
_SECRET_LIKE_RE = re.compile(
    r"(?:Bearer\s+[A-Za-z0-9._-]{8,}"
    rf"|{_SK_PREFIX}(?:proj|svcacct|admin)-[A-Za-z0-9_-]{{12,}}"
    rf"|{_SK_PREFIX}[A-Za-z0-9]{{20,}}"
    r"|org_[A-Za-z0-9]{8,}"
    r"|synth-key-[A-Za-z0-9]{8,})"
)
_ORG_ID_RE = re.compile(r"\borg_[A-Za-z0-9]{8,}\b")


def redact_text(text: str, *, extra_secrets: tuple[str, ...] = ()) -> str:
    """Redact bearer tokens, API keys, and provider org identifiers."""
    redacted = text
    for secret in extra_secrets:
        if secret:
            redacted = redacted.replace(secret, REDACTED)
    redacted = _SECRET_LIKE_RE.sub(REDACTED, redacted)
    return _ORG_ID_RE.sub(REDACTED, redacted)


def redact_payload(value: Any, *, extra_secrets: tuple[str, ...] = ()) -> Any:
    """Recursively redact secrets in strings nested inside JSON-like values."""
    if isinstance(value, str):
        return redact_text(value, extra_secrets=extra_secrets)
    if isinstance(value, list):
        return [redact_payload(item, extra_secrets=extra_secrets) for item in value]
    if isinstance(value, dict):
        return {
            str(key): redact_payload(item, extra_secrets=extra_secrets)
            for key, item in value.items()
        }
    return value


def resolve_api_key(api_key_env: str | None) -> str | None:
    """Read an API key from the named environment variable."""
    if not api_key_env:
        return None
    value = os.environ.get(api_key_env)
    if value is None or not value.strip():
        raise ValueError(f"Environment variable {api_key_env} is empty")
    return value.strip()


def chat_completions_url(endpoint: str) -> str:
    """Normalize an endpoint URL to an OpenAI-compatible chat completions path."""
    trimmed = endpoint.strip().rstrip("/")
    if trimmed.endswith("/chat/completions"):
        return trimmed
    if trimmed.endswith("/v1"):
        return f"{trimmed}/chat/completions"
    return urljoin(f"{trimmed}/", "v1/chat/completions")


def _default_http(request: urllib.request.Request, timeout: float) -> tuple[int, str]:
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8", errors="replace")
            return int(response.status), body
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        return int(exc.code), body


def _choice_message(envelope: Mapping[str, Any]) -> Mapping[str, Any] | None:
    choices = envelope.get("choices")
    if not (isinstance(choices, list) and choices and isinstance(choices[0], Mapping)):
        return None
    message = choices[0].get("message")
    return message if isinstance(message, Mapping) else None


def _extract_content(envelope: Mapping[str, Any]) -> str:
    message = _choice_message(envelope)
    if message is None:
        return ""
    content = message.get("content")
    return content if isinstance(content, str) else ""


def _extract_reasoning(envelope: Mapping[str, Any]) -> str:
    message = _choice_message(envelope)
    if message is None:
        return ""
    for key in ("reasoning", "reasoning_content"):
        value = message.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return ""


def _extract_finish_reason(envelope: Mapping[str, Any]) -> str | None:
    """Return choices[0].finish_reason when it is a non-empty string."""
    choices = envelope.get("choices")
    if not (isinstance(choices, list) and choices and isinstance(choices[0], Mapping)):
        return None
    reason = choices[0].get("finish_reason")
    return reason if isinstance(reason, str) and reason else None


def _build_chat_payload(
    *,
    model: str,
    system_instruction: str,
    user_prompt: str,
    max_tokens: int | None = None,
) -> dict[str, Any]:
    """Build the OpenAI-compatible chat payload, adding max_tokens only when set."""
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0,
    }
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    return payload


def _usage_tokens(envelope: Mapping[str, Any]) -> tuple[int, int]:
    usage = envelope.get("usage")
    if not isinstance(usage, Mapping):
        return 0, 0
    prompt = usage.get("prompt_tokens")
    completion = usage.get("completion_tokens")
    in_tokens = prompt if isinstance(prompt, int) and not isinstance(prompt, bool) else 0
    out_tokens = (
        completion if isinstance(completion, int) and not isinstance(completion, bool) else 0
    )
    return max(0, in_tokens), max(0, out_tokens)


def complete_chat(  # noqa: PLR0913
    *,
    endpoint: str,
    model: str,
    system_instruction: str,
    user_prompt: str,
    api_key: str | None = None,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    user_agent: str = DEFAULT_USER_AGENT,
    http_transport: HttpTransport | None = None,
    max_tokens: int | None = None,
) -> dict[str, Any]:
    """Call an OpenAI-compatible chat completions endpoint and return a redacted result."""
    url = chat_completions_url(endpoint)
    payload = _build_chat_payload(
        model=model,
        system_instruction=system_instruction,
        user_prompt=user_prompt,
        max_tokens=max_tokens,
    )
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": user_agent,
    }
    extra = (api_key,) if api_key else ()
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    started = time.perf_counter()
    transport = http_transport or _default_http
    try:
        status, body = transport(request, timeout_seconds)
    except Exception as exc:  # noqa: BLE001
        latency_ms = int((time.perf_counter() - started) * 1000)
        return {
            "ok": False,
            "status": 0,
            "output_text": "",
            "reasoning_text": "",
            "latency_ms": latency_ms,
            "input_tokens": 0,
            "output_tokens": 0,
            "finish_reason": None,
            "error": redact_text(str(exc), extra_secrets=extra),
        }
    latency_ms = int((time.perf_counter() - started) * 1000)
    safe_body = redact_text(body, extra_secrets=extra)
    if status < HTTP_OK_MIN or status > HTTP_OK_MAX:
        return {
            "ok": False,
            "status": status,
            "output_text": "",
            "reasoning_text": "",
            "latency_ms": latency_ms,
            "input_tokens": 0,
            "output_tokens": 0,
            "finish_reason": None,
            "error": redact_text(f"HTTP {status}: {safe_body[:400]}", extra_secrets=extra),
        }
    try:
        envelope = json.loads(body)
    except json.JSONDecodeError:
        return {
            "ok": False,
            "status": status,
            "output_text": "",
            "reasoning_text": "",
            "latency_ms": latency_ms,
            "input_tokens": 0,
            "output_tokens": 0,
            "finish_reason": None,
            "error": "Response body is not JSON",
        }
    if not isinstance(envelope, dict):
        return {
            "ok": False,
            "status": status,
            "output_text": "",
            "reasoning_text": "",
            "latency_ms": latency_ms,
            "input_tokens": 0,
            "output_tokens": 0,
            "finish_reason": None,
            "error": "Response JSON must be an object",
        }
    in_tokens, out_tokens = _usage_tokens(envelope)
    return {
        "ok": True,
        "status": status,
        "output_text": _extract_content(envelope),
        "reasoning_text": redact_text(_extract_reasoning(envelope), extra_secrets=extra),
        "latency_ms": latency_ms,
        "input_tokens": in_tokens,
        "output_tokens": out_tokens,
        "finish_reason": _extract_finish_reason(envelope),
        "error": None,
    }
