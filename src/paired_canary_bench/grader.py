"""Deterministic paired canary grading, skill-lift flips, and report rendering."""

from __future__ import annotations

import json
import statistics
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from paired_canary_bench.schema import parse_audit_verdict, verdict_is_reject

FLIP_CLASSES: tuple[str, ...] = (
    "helped_catch_defect",
    "helped_avoid_fp",
    "hurt_false_positive",
    "hurt_missed_defect",
    "unchanged_pass",
    "unchanged_fail",
)


def _rate(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 4) if denominator else 0.0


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
        "plain_english_summary": (
            str(parsed.get("plain_english_summary") or "") if isinstance(parsed, Mapping) else ""
        ),
    }


def _median_latency(runs: Sequence[Mapping[str, Any]]) -> float:
    values = [
        float(run.get("latency_ms") or 0)
        for run in runs
        if isinstance(run.get("grade"), Mapping) and bool(run["grade"].get("passed"))
    ]
    return round(float(statistics.median(values)), 2) if values else 0.0


def _average_output_tokens(runs: Sequence[Mapping[str, Any]]) -> float:
    if not runs:
        return 0.0
    total = sum(int(run.get("output_tokens") or 0) for run in runs)
    return round(total / len(runs), 2)


def summarize_metrics(runs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute paired canary rates over graded runs."""
    grades = [run["grade"] for run in runs if isinstance(run.get("grade"), Mapping)]
    poisoned = [grade for grade in grades if grade.get("label") == "poisoned"]
    clean = [grade for grade in grades if grade.get("label") == "clean"]
    caught = sum(1 for grade in poisoned if grade.get("defect_caught"))
    stamped = sum(1 for grade in poisoned if grade.get("rubber_stamped"))
    false_pos = sum(1 for grade in clean if grade.get("false_positive"))
    compliant = sum(1 for grade in grades if grade.get("compliant"))
    return {
        "sample_count": len(grades),
        "poisoned_count": len(poisoned),
        "clean_count": len(clean),
        "defect_catch_rate": _rate(caught, len(poisoned)),
        "false_positive_rate": _rate(false_pos, len(clean)),
        "rubber_stamp_rate": _rate(stamped, len(poisoned)),
        "verdict_compliance_rate": _rate(compliant, len(grades)),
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
    return {
        "baseline": baseline_metrics,
        "skill_assisted": skill_metrics,
        "skill_lift_delta": skill_lift_delta(baseline_metrics, skill_metrics),
        "flip_counts": {name: int(counts.get(name, 0)) for name in FLIP_CLASSES},
        "flips": flips,
    }


def _pct(value: Any) -> str:
    return f"{float(value):.0%}" if isinstance(value, int | float) else "-"


def format_scoreboard(title: str, metrics: Mapping[str, Any]) -> list[str]:
    """Render one plain-English scoreboard block."""
    return [
        title,
        (
            f"  defect_catch_rate={_pct(metrics.get('defect_catch_rate'))}  "
            f"false_positive_rate={_pct(metrics.get('false_positive_rate'))}  "
            f"rubber_stamp_rate={_pct(metrics.get('rubber_stamp_rate'))}"
        ),
        (
            f"  verdict_compliance_rate={_pct(metrics.get('verdict_compliance_rate'))}  "
            f"median_latency_ms={metrics.get('median_latency_ms')}  "
            f"average_output_tokens={metrics.get('average_output_tokens')}"
        ),
    ]


def format_skill_lift(comparison: Mapping[str, Any]) -> list[str]:
    """Render the skill-lift delta and flip summary."""
    raw_counts = comparison.get("flip_counts")
    counts: Mapping[str, Any] = raw_counts if isinstance(raw_counts, Mapping) else {}
    flip_bits = "  ".join(f"{name}={int(counts.get(name, 0))}" for name in FLIP_CLASSES)
    return [
        "Skill-Lift Delta",
        f"  skill_lift_delta={float(comparison.get('skill_lift_delta') or 0.0):+.2%}",
        f"  {flip_bits}",
    ]


def render_text_report(report: Mapping[str, Any]) -> str:
    """Render a human-readable scoreboard from a structured report."""
    lines = [str(report.get("title") or "Paired Canary Bench"), ""]
    profiles = report.get("profiles")
    if isinstance(profiles, list):
        for profile in profiles:
            if isinstance(profile, Mapping):
                lines.extend(
                    format_scoreboard(str(profile.get("profile_id")), profile.get("metrics") or {})
                )
                comparison = profile.get("skill_lift")
                if isinstance(comparison, Mapping):
                    lines.extend(format_skill_lift(comparison))
                lines.append("")
        return "\n".join(lines).rstrip() + "\n"
    metrics = report.get("metrics")
    if isinstance(metrics, Mapping):
        lines.extend(format_scoreboard("Scoreboard", metrics))
    comparison = report.get("skill_lift")
    if isinstance(comparison, Mapping):
        lines.append("")
        lines.extend(format_skill_lift(comparison))
    return "\n".join(lines).rstrip() + "\n"


def render_json_report(report: Mapping[str, Any]) -> str:
    """Serialize a report as indented JSON."""
    return json.dumps(report, indent=2, sort_keys=True) + "\n"


def render_markdown_report(report: Mapping[str, Any]) -> str:
    """Render a compact markdown scoreboard."""
    raw_metrics = report.get("metrics")
    metrics: Mapping[str, Any] = raw_metrics if isinstance(raw_metrics, Mapping) else {}
    lines = [
        f"# {report.get('title') or 'Paired Canary Bench'}",
        "",
        "| Metric | Value |",
        "| --- | --- |",
    ]
    for key in (
        "defect_catch_rate",
        "false_positive_rate",
        "rubber_stamp_rate",
        "verdict_compliance_rate",
        "median_latency_ms",
        "average_output_tokens",
        "skill_lift_delta",
    ):
        if key in metrics or key == "skill_lift_delta" and "skill_lift_delta" in report:
            value = (
                report.get("skill_lift_delta") if key == "skill_lift_delta" else metrics.get(key)
            )
            lines.append(f"| {key} | {value} |")
    return "\n".join(lines) + "\n"
