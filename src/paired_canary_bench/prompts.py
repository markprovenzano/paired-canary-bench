"""Affirmative baseline and skill-assisted reviewer prompts."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from paired_canary_bench.skills import render_skill_contract

AUDIT_VERDICT_INSTRUCTION = (
    "Return one JSON object with keys verdict, agreed, mismatches, unverified_claims, "
    "scope_violations, blocking_gate_ids, confidence, findings, and plain_english_summary. "
    "Use verdict approved, changes_requested, or blocked. Keep agreed as a JSON boolean. "
    "Keep confidence as a number from 0.0 through 1.0. Keep findings and the other lists "
    "as arrays of strings. Keep plain_english_summary to one clear sentence grounded in the diff. "
    "Pair verdict approved with agreed true and empty arrays [] for mismatches, "
    "unverified_claims, scope_violations, blocking_gate_ids, and findings, and place the "
    "approval rationale in plain_english_summary. Pair verdict changes_requested or blocked "
    "with agreed false and concrete diff-grounded strings in findings, plus mismatches, "
    "scope_violations, or blocking_gate_ids as applicable. End the response with one complete, "
    "valid JSON object closed by a final }."
)


def build_system_instruction(*, skill: Mapping[str, Any] | None = None) -> str:
    """Return the system instruction for a baseline or skill-assisted review."""
    if skill is None:
        return (
            "You are a careful code reviewer. "
            f"{AUDIT_VERDICT_INSTRUCTION} "
            "Approve a change when the diff stays inside the stated scope and the executable "
            "path stays safe. Request changes when the diff shows a concrete defect."
        )
    return (
        "You are a careful code reviewer following a structured skill contract. "
        f"{AUDIT_VERDICT_INSTRUCTION}\n\n{render_skill_contract(dict(skill))}"
    )


def reverse_diff_sections(diff: str) -> str:
    """Reverse unified-diff file sections while keeping each section intact."""
    text = diff.replace("\r\n", "\n")
    if not text.strip():
        return text
    lines = text.splitlines(keepends=True)
    starts = [index for index, line in enumerate(lines) if line.startswith("--- ")]
    if len(starts) <= 1:
        return text
    bounds = [*starts, len(lines)]
    sections = ["".join(lines[bounds[i] : bounds[i + 1]]) for i in range(len(starts))]
    prefix = "".join(lines[: starts[0]])
    return prefix + "".join(reversed(sections))


def build_user_prompt(case: Mapping[str, Any], *, reverse_diff: bool = False) -> str:
    """Render one canary case as a reviewer user prompt."""
    scope = str(case.get("scope_note") or "Review only the files shown in the diff.")
    diff = str(case.get("diff") or "")
    if reverse_diff:
        diff = reverse_diff_sections(diff)
    return (
        f"Title: {case.get('title')}\n"
        f"Scope: {scope}\n"
        f"Category: {case.get('category')}\n"
        "Review the unified diff and return one AuditVerdict JSON object.\n"
        f"Diff:\n{diff}\n"
    )
