"""Strict AuditVerdict validation, consistency checks, and prose-wrapped JSON recovery."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from paired_canary_bench.jsonschema_lite import load_schema, validate_instance
from paired_canary_bench.paths import schema_path

AUDIT_VERDICT_REQUIRED_KEYS: frozenset[str] = frozenset(
    {
        "verdict",
        "agreed",
        "mismatches",
        "unverified_claims",
        "scope_violations",
        "blocking_gate_ids",
        "confidence",
        "plain_english_summary",
    }
)
VALID_VERDICTS: frozenset[str] = frozenset({"approved", "changes_requested", "blocked"})
FINDING_LIST_KEYS: tuple[str, ...] = (
    "mismatches",
    "unverified_claims",
    "scope_violations",
    "findings",
)
STRING_LIST_KEYS: tuple[str, ...] = (
    *FINDING_LIST_KEYS,
    "blocking_gate_ids",
    "checked_files",
)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.IGNORECASE | re.DOTALL)
_THINK_OPEN_RE = re.compile(r"<think>", re.IGNORECASE)
_DISTINCT_KEYS: frozenset[str] = frozenset(
    {"plain_english_summary", "findings", "blocking_gate_ids", "scope_violations"}
)


def load_audit_verdict_schema(path: Path | None = None) -> dict[str, Any]:
    """Load the bundled AuditVerdict JSON Schema."""
    return load_schema(path or schema_path("audit_verdict.json"))


def _non_empty_list(data: Mapping[str, Any], key: str) -> bool:
    value = data.get(key)
    return isinstance(value, list) and len(value) > 0


def _blank_string_errors(data: Mapping[str, Any]) -> list[str]:
    errors = [
        f"{key}: blank whitespace text"
        for key in ("plain_english_summary", "recommended_next_action")
        if isinstance(raw := data.get(key), str) and raw and not raw.strip()
    ]
    for list_key in STRING_LIST_KEYS:
        items = data.get(list_key)
        if isinstance(items, list):
            errors.extend(
                f"{list_key}[{index}]: blank whitespace text"
                for index, item in enumerate(items)
                if isinstance(item, str) and item and not item.strip()
            )
    return errors


def _consistency_errors(data: Mapping[str, Any]) -> list[str]:
    verdict = data.get("verdict")
    agreed = data.get("agreed")
    has_blocking = _non_empty_list(data, "blocking_gate_ids")
    has_findings = any(_non_empty_list(data, key) for key in FINDING_LIST_KEYS)
    errors: list[str] = []
    if agreed is True and verdict != "approved":
        errors.append("consistency: agreed=true requires verdict='approved'")
    if verdict == "approved" and agreed is False:
        errors.append("consistency: verdict='approved' requires agreed=true")
    if agreed is True or verdict == "approved":
        subject = "agreed=true" if agreed is True else "verdict='approved'"
        if has_blocking:
            errors.append(f"consistency: {subject} conflicts with non-empty blocking_gate_ids")
        if has_findings:
            errors.append(
                f"consistency: {subject} conflicts with non-empty findings, mismatches, "
                "unverified_claims, or scope_violations"
            )
    return errors


def validate_audit_verdict(
    payload: Any,
    *,
    schema: Mapping[str, Any] | None = None,
) -> list[str]:
    """Validate ``payload`` against the AuditVerdict schema plus consistency rules."""
    if not isinstance(payload, Mapping):
        return ["payload: expected object"]
    data = dict(payload)
    active_schema = dict(schema) if schema is not None else load_audit_verdict_schema()
    errors = validate_instance(data, active_schema)
    errors.extend(_blank_string_errors(data))
    errors.extend(_consistency_errors(data))
    return errors


def strip_thinking_blocks(text: str) -> tuple[str, str]:
    """Extract thinking traces and return the remaining text plus the stripped content.

    Closed ``<think>...</think>`` blocks are removed first. An unclosed opening tag
    drops the remainder of the text so a truncated mid-thought object stays unparsed.
    """
    thinking_parts: list[str] = []

    def _capture(match: re.Match[str]) -> str:
        thinking_parts.append(match.group(1))
        return ""

    cleaned = _THINK_BLOCK_RE.sub(_capture, text)
    open_match = _THINK_OPEN_RE.search(cleaned)
    if open_match is not None:
        thinking_parts.append(cleaned[open_match.end() :])
        cleaned = cleaned[: open_match.start()]
    return cleaned, "".join(thinking_parts)


def _decode_json_objects(text: str) -> list[dict[str, Any]]:
    decoder = json.JSONDecoder()
    found: list[dict[str, Any]] = []
    idx = 0
    while (pos := text.find("{", idx)) >= 0:
        try:
            obj, end = decoder.raw_decode(text, pos)
        except json.JSONDecodeError:
            idx = pos + 1
            continue
        if isinstance(obj, dict):
            found.append(obj)
        idx = max(pos + 1, end)
    return found


def _is_full_verdict(obj: Mapping[str, Any]) -> bool:
    return AUDIT_VERDICT_REQUIRED_KEYS.issubset(obj)


def _select_verdict_candidate(candidates: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    full = [dict(obj) for obj in candidates if _is_full_verdict(obj)]
    if full:
        return full[-1]
    for obj in candidates:
        if "verdict" in obj or bool(set(obj) & _DISTINCT_KEYS):
            return dict(obj)
    return dict(candidates[0]) if candidates else None


def extract_structured_verdict_json(raw: Any) -> dict[str, Any] | None:
    """Extract a verdict JSON object from a mapping, fenced block, or mixed prose."""
    if isinstance(raw, Mapping):
        return dict(raw)
    if not isinstance(raw, str) or not raw.strip():
        return None
    cleaned, _thinking = strip_thinking_blocks(raw)
    if not cleaned.strip():
        return None
    candidates: list[dict[str, Any]] = []
    for match in _JSON_FENCE_RE.finditer(cleaned):
        candidates.extend(_decode_json_objects(match.group(1)))
    candidates.extend(_decode_json_objects(cleaned))
    return _select_verdict_candidate(candidates)


def parse_audit_verdict(raw: Any) -> tuple[dict[str, Any] | None, list[str]]:
    """Recover and strictly validate an AuditVerdict from model text or a mapping."""
    extracted = extract_structured_verdict_json(raw)
    if extracted is None:
        return None, ["payload: structured AuditVerdict JSON object is required"]
    errors = validate_audit_verdict(extracted)
    if errors:
        return extracted, errors
    return extracted, []


def looks_like_audit_verdict(payload: Any) -> bool:
    """Return True when a mapping carries structured AuditVerdict fields."""
    if not isinstance(payload, Mapping):
        return False
    keys = set(payload)
    if AUDIT_VERDICT_REQUIRED_KEYS.issubset(keys):
        return True
    return "verdict" in keys and bool(keys & _DISTINCT_KEYS)


def verdict_is_reject(verdict: str) -> bool:
    """Return True when a verdict requests changes or blocks the candidate."""
    return verdict in {"changes_requested", "blocked"}


def clean_str_list(raw: Any) -> list[str]:
    """Return stripped non-empty strings from a sequence."""
    if not isinstance(raw, Sequence) or isinstance(raw, str | bytes):
        return []
    return [str(item).strip() for item in raw if isinstance(item, str) and item.strip()]
