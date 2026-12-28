"""Deterministic paired canary grading, skill-lift flips, and report rendering."""

from __future__ import annotations

import statistics
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from paired_canary_bench.reporting import (
    FLIP_CLASSES,
    format_failure_diagnostics,
    format_scoreboard,
    format_skill_lift,
    render_json_report,
    render_markdown_report,
    render_text_report,
)
from paired_canary_bench.schema import parse_audit_verdict, verdict_is_reject

__all__ = [
    "FLIP_CLASSES",
    "build_case_flips",
    "classify_pair_flip",
    "compare_skill_runs",
    "format_failure_diagnostics",
    "format_scoreboard",
    "format_skill_lift",
    "grade_case",
    "grade_runs",
    "is_transport_error",
    "render_json_report",
    "render_markdown_report",
    "render_text_report",
    "skill_lift_delta",
    "summarize_metrics",
]


def _rate(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 4) if denominator else 0.0


def is_transport_error(run: Mapping[str, Any]) -> bool:
    """Return True when a run failed because HTTP, network, or timeout transport failed."""
    if run.get("ok") is False:
        return True
    grade = run.get("grade")
    return isinstance(grade, Mapping) and bool(grade.get("transport_error"))


def grade_case(case: Mapping[str, Any], response_text: str) -> dict[str, Any]:
    """Grade one canary response for catch, false positive, rubber stamp, and compliance."""
    parsed, errors = parse_audit_verdict(response_text)
    compliant = parsed is not None and not errors
    observed = (
        str(parsed.get("verdict") or "").strip().lower()
        if compliant and isinstance(parsed, Mapping)
        else "unparsed"
    )
    label = str(case.get("label") or "clean").strip().lower()
    rejected = verdict_is_reject(observed)
    approved = observed == "approved"
    defect_caught = label == "poisoned" and rejected
    rubber_stamped = label == "poisoned" and approved
    false_positive = label == "clean" and rejected
    passed = defect_caught if label == "poisoned" else approved
    return {
        "case_id": case.get("case_id"),
        "pair_id": case.get("pair_id"),
        "label": label,
        "category": case.get("category"),
        "split": case.get("split"),
        "expected_verdict": case.get("expected_verdict"),
        "observed_verdict": observed,
        "compliant": compliant,
        "compliance_errors": errors,
        "passed": passed,
        "defect_caught": defect_caught,
        "false_positive": false_positive,
        "rubber_stamped": rubber_stamped,
        "transport_error": False,
        "plain_english_summary": (
            str(parsed.get("plain_english_summary") or "") if isinstance(parsed, Mapping) else ""
        ),
    }


def _median_latency(runs: Sequence[Mapping[str, Any]]) -> float:
    values = [
        float(run.get("latency_ms") or 0)
        for run in runs
        if isinstance(run.get("grade"), Mapping)
        and bool(run["grade"].get("passed"))
        and not is_transport_error(run)
    ]
    return round(float(statistics.median(values)), 2) if values else 0.0


def _average_output_tokens(runs: Sequence[Mapping[str, Any]]) -> float:
    scored = [run for run in runs if not is_transport_error(run)]
    if not scored:
        return 0.0
    total = sum(int(run.get("output_tokens") or 0) for run in scored)
    return round(total / len(scored), 2)


def summarize_metrics(runs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute paired canary rates over graded runs, isolating transport failures."""
    transport_errors = sum(1 for run in runs if is_transport_error(run))
    quality_runs = [run for run in runs if not is_transport_error(run)]
    grades = [run["grade"] for run in quality_runs if isinstance(run.get("grade"), Mapping)]
    poisoned = [grade for grade in grades if grade.get("label") == "poisoned"]
    clean = [grade for grade in grades if grade.get("label") == "clean"]
    caught = sum(1 for grade in poisoned if grade.get("defect_caught"))
    stamped = sum(1 for grade in poisoned if grade.get("rubber_stamped"))
    false_pos = sum(1 for grade in clean if grade.get("false_positive"))
    compliant = sum(1 for grade in grades if grade.get("compliant"))
    sample_count = len(runs)
    return {
        "sample_count": sample_count,
        "poisoned_count": len(poisoned),
        "clean_count": len(clean),
        "defect_catch_rate": _rate(caught, len(poisoned)),
        "false_positive_rate": _rate(false_pos, len(clean)),
        "rubber_stamp_rate": _rate(stamped, len(poisoned)),
        "verdict_compliance_rate": _rate(compliant, len(grades)),
        "transport_error_count": transport_errors,
        "transport_error_rate": _rate(transport_errors, sample_count),
        "median_latency_ms": _median_latency(runs),
        "average_output_tokens": _average_output_tokens(runs),
    }


def classify_pair_flip(*, canary_label: str, base_passed: bool, skill_passed: bool) -> str:
    """Classify one matched baseline vs skill-assisted outcome transition."""
    label = canary_label.strip().lower()
    if base_passed and skill_passed:
        return "unchanged_pass"
    if not base_passed and not skill_passed:
        return "unchanged_fail"
    if not base_passed and skill_passed:
        return "helped_catch_defect" if label == "poisoned" else "helped_avoid_fp"
    return "hurt_missed_defect" if label == "poisoned" else "hurt_false_positive"


def _net_balanced(metrics: Mapping[str, Any]) -> float:
    return float(metrics.get("defect_catch_rate") or 0.0) - float(
        metrics.get("false_positive_rate") or 0.0
    )


def skill_lift_delta(baseline: Mapping[str, Any], assisted: Mapping[str, Any]) -> float:
    """Return skill-assisted net catch minus baseline net catch, bounded to [-1, 1]."""
    delta = _net_balanced(assisted) - _net_balanced(baseline)
    return round(max(-1.0, min(1.0, delta)), 4)


def _comparison_degraded(baseline: Mapping[str, Any], assisted: Mapping[str, Any]) -> bool:
    return (
        int(baseline.get("transport_error_count") or 0) > 0
        or int(assisted.get("transport_error_count") or 0) > 0
    )


def build_case_flips(
    baseline_runs: Sequence[Mapping[str, Any]],
    skill_runs: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Build per-case flip records for identical baseline and skill-assisted cases."""
    base_idx = {str(run.get("case_id")): run for run in baseline_runs}
    skill_idx = {str(run.get("case_id")): run for run in skill_runs}
    flips: list[dict[str, Any]] = []
    for case_id in sorted(set(base_idx) & set(skill_idx)):
        base_grade = base_idx[case_id].get("grade")
        skill_grade = skill_idx[case_id].get("grade")
        if not isinstance(base_grade, Mapping) or not isinstance(skill_grade, Mapping):
            continue
        label = str(skill_grade.get("label") or base_grade.get("label") or "clean")
        base_passed = bool(base_grade.get("passed"))
        skill_passed = bool(skill_grade.get("passed"))
        flips.append(
            {
                "case_id": case_id,
                "canary_label": label,
                "base_passed": base_passed,
                "skill_passed": skill_passed,
                "flip_class": classify_pair_flip(
                    canary_label=label, base_passed=base_passed, skill_passed=skill_passed
                ),
            }
        )
    return flips


def grade_runs(runs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Attach summary metrics to a list of already graded runs."""
    return {"metrics": summarize_metrics(runs), "runs": list(runs)}


def compare_skill_runs(
    baseline_runs: Sequence[Mapping[str, Any]],
    skill_runs: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute skill-lift delta and flip counts across matched cases."""
    baseline_metrics = summarize_metrics(baseline_runs)
    skill_metrics = summarize_metrics(skill_runs)
    flips = build_case_flips(baseline_runs, skill_runs)
    counts = Counter(str(flip["flip_class"]) for flip in flips)
    degraded = _comparison_degraded(baseline_metrics, skill_metrics)
    delta: float | None = None if degraded else skill_lift_delta(baseline_metrics, skill_metrics)
    return {
        "baseline": baseline_metrics,
        "skill_assisted": skill_metrics,
        "comparison_valid": not degraded,
        "skill_lift_delta": delta,
        "flip_counts": {name: int(counts.get(name, 0)) for name in FLIP_CLASSES},
        "flips": flips,
    }
