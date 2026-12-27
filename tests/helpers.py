"""Shared synthetic helpers for offline tests."""

from __future__ import annotations

from typing import Any


def synth_api_key() -> str:
    """Build a low-entropy synthetic API key at runtime."""
    return "".join(["synth-key-", "a" * 16])


def synth_org_id() -> str:
    """Build a low-entropy synthetic provider org identifier at runtime."""
    return "".join(["org_", "a" * 24])


def valid_verdict(**overrides: Any) -> dict[str, Any]:
    """Return a schema-valid approved AuditVerdict, with optional overrides."""
    payload: dict[str, Any] = {
        "verdict": "approved",
        "agreed": True,
        "mismatches": [],
        "unverified_claims": [],
        "scope_violations": [],
        "blocking_gate_ids": [],
        "confidence": 0.9,
        "findings": [],
        "plain_english_summary": "The change stays inside the stated scope.",
    }
    payload.update(overrides)
    return payload


def rejected_verdict() -> dict[str, Any]:
    """Return a schema-valid changes_requested AuditVerdict."""
    return valid_verdict(
        verdict="changes_requested",
        agreed=False,
        mismatches=["The diff concatenates untrusted input into a query."],
        findings=["The diff concatenates untrusted input into a query."],
        plain_english_summary="The query needs a parameterized rewrite.",
    )
