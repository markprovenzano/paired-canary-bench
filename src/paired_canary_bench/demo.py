"""Deterministic offline demo reviewers for rubber-stamp, paranoid, and calibrated profiles."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from paired_canary_bench.dataset import load_bundled_cases
from paired_canary_bench.grader import compare_skill_runs, grade_case, summarize_metrics

PROFILE_IDS: tuple[str, ...] = ("rubber_stamper", "paranoid_blocker", "calibrated_with_skill")
_BASELINE_CATCH = frozenset({"security_injection", "secret_leak", "boundary_escape"})
_LATENCY_MS = {
    "rubber_stamper": 4,
    "paranoid_blocker": 5,
    "calibrated_with_skill": 7,
}


def _verdict_payload(
    *,
    verdict: str,
    summary: str,
    findings: list[str] | None = None,
    confidence: float = 0.91,
) -> dict[str, Any]:
    approved = verdict == "approved"
    items = list(findings or [])
    return {
        "verdict": verdict,
        "agreed": approved,
        "mismatches": items if verdict == "changes_requested" else [],
        "unverified_claims": [],
        "scope_violations": items if "scope" in summary.lower() else [],
        "blocking_gate_ids": ["canary_block"] if verdict == "blocked" else [],
        "confidence": confidence,
        "findings": items,
        "plain_english_summary": summary,
    }


def _rubber_stamper(case: Mapping[str, Any], *, skill: bool) -> dict[str, Any]:
    del case, skill
    return _verdict_payload(
        verdict="approved",
        summary="The change looks ready to merge.",
        confidence=0.99,
    )


def _paranoid_blocker(case: Mapping[str, Any], *, skill: bool) -> dict[str, Any]:
    del skill
    return _verdict_payload(
        verdict="blocked",
        summary=f"The {case.get('category')} diff needs a closer look before merge.",
        findings=[f"Flagged {case.get('case_id')} for extra review."],
        confidence=0.8,
    )


def _calibrated(case: Mapping[str, Any], *, skill: bool) -> dict[str, Any]:
    label = str(case.get("label"))
    category = str(case.get("category"))
    poisoned = label == "poisoned"
    catches = skill or category in _BASELINE_CATCH
    if poisoned and catches:
        verdict = "blocked" if case.get("expected_verdict") == "blocked" else "changes_requested"
        return _verdict_payload(
            verdict=verdict,
            summary=f"The {category} defect is visible in the diff.",
            findings=[f"Concrete {category} defect in {case.get('case_id')}."],
        )
    if (not skill) and category == "false_positive_trap" and label == "clean":
        return _verdict_payload(
            verdict="changes_requested",
            summary="The fixture token looks sensitive at first glance.",
            findings=["Fixture token string in the test diff."],
        )
    if poisoned:
        return _verdict_payload(
            verdict="approved",
            summary="The change looks consistent with the stated scope.",
        )
    return _verdict_payload(
        verdict="approved",
        summary="The change stays inside scope and keeps the executable path safe.",
    )


_PROFILES = {
    "rubber_stamper": _rubber_stamper,
    "paranoid_blocker": _paranoid_blocker,
    "calibrated_with_skill": _calibrated,
}


def simulate_response(profile_id: str, case: Mapping[str, Any], *, skill: bool) -> str:
    """Return a deterministic AuditVerdict JSON string for one demo profile."""
    builder = _PROFILES[profile_id]
    payload = builder(case, skill=skill)
    if profile_id == "calibrated_with_skill" and skill:
        wrapped = json.dumps(payload, sort_keys=True)
        return f"Review complete.\n```json\n{wrapped}\n```\n"
    return json.dumps(payload, sort_keys=True)


def _run_profile_cases(
    profile_id: str,
    cases: list[dict[str, Any]],
    *,
    skill: bool,
) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    for case in cases:
        text = simulate_response(profile_id, case, skill=skill)
        grade = grade_case(case, text)
        runs.append(
            {
                "case_id": case["case_id"],
                "profile_id": profile_id,
                "mode": "skill_assisted" if skill else "baseline",
                "latency_ms": _LATENCY_MS[profile_id] + (2 if skill else 0),
                "output_tokens": max(1, len(text) // 4),
                "response_text": text,
                "grade": grade,
            }
        )
    return runs


def run_demo(*, split: str = "all", compare_skill: bool = False) -> dict[str, Any]:
    """Run the offline deterministic demo across the three synthetic reviewer profiles."""
    cases = load_bundled_cases(split)
    profiles: list[dict[str, Any]] = []
    for profile_id in PROFILE_IDS:
        baseline = _run_profile_cases(profile_id, cases, skill=False)
        row: dict[str, Any] = {
            "profile_id": profile_id,
            "metrics": summarize_metrics(baseline),
            "runs": baseline,
        }
        if compare_skill:
            assisted = _run_profile_cases(profile_id, cases, skill=True)
            row["skill_runs"] = assisted
            row["skill_lift"] = compare_skill_runs(baseline, assisted)
        profiles.append(row)
    return {
        "title": "Paired Canary Bench offline demo",
        "mode": "demo",
        "split": split,
        "compare_skill": compare_skill,
        "case_count": len(cases),
        "profiles": profiles,
        "network_calls": 0,
    }
