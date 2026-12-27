"""Scoreboard, skill-lift, markdown, and failure-diagnostic report rendering."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from paired_canary_bench.transport import redact_text

FLIP_CLASSES: tuple[str, ...] = (
    "helped_catch_defect",
    "helped_avoid_fp",
    "hurt_false_positive",
    "hurt_missed_defect",
    "unchanged_pass",
    "unchanged_fail",
)
_METRIC_KEYS: tuple[str, ...] = (
    "defect_catch_rate",
    "false_positive_rate",
    "rubber_stamp_rate",
    "verdict_compliance_rate",
    "median_latency_ms",
    "average_output_tokens",
)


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


def _metrics_of(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _append_compare_scoreboards(
    lines: list[str],
    *,
    baseline_title: str,
    assisted_title: str,
    comparison: Mapping[str, Any],
) -> None:
    lines.extend(format_scoreboard(baseline_title, _metrics_of(comparison.get("baseline"))))
    lines.extend(format_scoreboard(assisted_title, _metrics_of(comparison.get("skill_assisted"))))
    lines.extend(format_skill_lift(comparison))


def _render_profile_blocks(profiles: Sequence[Any]) -> list[str]:
    lines: list[str] = []
    for profile in profiles:
        if not isinstance(profile, Mapping):
            continue
        profile_id = str(profile.get("profile_id"))
        comparison = profile.get("skill_lift")
        if isinstance(comparison, Mapping):
            _append_compare_scoreboards(
                lines,
                baseline_title=f"{profile_id} (baseline)",
                assisted_title=f"{profile_id} (skill_assisted)",
                comparison=comparison,
            )
        else:
            lines.extend(format_scoreboard(profile_id, _metrics_of(profile.get("metrics"))))
        lines.append("")
    return lines


def _render_live_blocks(report: Mapping[str, Any]) -> list[str]:
    lines: list[str] = []
    comparison = report.get("skill_lift")
    if isinstance(comparison, Mapping):
        _append_compare_scoreboards(
            lines,
            baseline_title="Baseline",
            assisted_title="Skill-Assisted",
            comparison=comparison,
        )
        return lines
    metrics = report.get("metrics")
    if isinstance(metrics, Mapping):
        lines.extend(format_scoreboard("Scoreboard", metrics))
    return lines


def _grade_of(run: Mapping[str, Any]) -> Mapping[str, Any] | None:
    grade = run.get("grade")
    return grade if isinstance(grade, Mapping) else None


def _failure_kind(grade: Mapping[str, Any]) -> str:
    if not bool(grade.get("compliant")):
        return "compliance_error"
    if bool(grade.get("rubber_stamped")):
        return "rubber_stamped"
    if bool(grade.get("false_positive")):
        return "false_positive"
    return "compliance_error"


def _concise_error(grade: Mapping[str, Any]) -> str:
    errors = grade.get("compliance_errors")
    if isinstance(errors, Sequence) and not isinstance(errors, str | bytes) and errors:
        return redact_text(str(errors[0]))[:160]
    return ""


def _index_runs(runs: Any) -> dict[str, Mapping[str, Any]]:
    if not isinstance(runs, list):
        return {}
    indexed: dict[str, Mapping[str, Any]] = {}
    for run in runs:
        if isinstance(run, Mapping):
            indexed[str(run.get("case_id"))] = run
    return indexed


def _flip_index(comparison: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    flips = comparison.get("flips")
    if not isinstance(flips, list):
        return {}
    indexed: dict[str, Mapping[str, Any]] = {}
    for item in flips:
        if isinstance(item, Mapping):
            indexed[str(item.get("case_id"))] = item
    return indexed


def _single_failure_line(run: Mapping[str, Any], grade: Mapping[str, Any]) -> str:
    bits = [
        f"case_id={run.get('case_id')}",
        f"label={grade.get('label')}",
        f"expected={grade.get('expected_verdict')}",
        f"observed={grade.get('observed_verdict')}",
        f"failure={_failure_kind(grade)}",
    ]
    profile_id = run.get("profile_id")
    if profile_id:
        bits.insert(0, f"profile_id={profile_id}")
    error = _concise_error(grade)
    if error and not bool(grade.get("compliant")):
        bits.append(f"error={error}")
    return redact_text("  " + "  ".join(str(bit) for bit in bits))


def _compare_failure_line(
    case_id: str,
    *,
    base_run: Mapping[str, Any] | None,
    skill_run: Mapping[str, Any] | None,
    flip: Mapping[str, Any] | None,
    profile_id: str | None,
) -> str:
    base_grade = _grade_of(base_run) if base_run is not None else None
    skill_grade = _grade_of(skill_run) if skill_run is not None else None
    base_observed = base_grade.get("observed_verdict") if base_grade is not None else "unparsed"
    skill_observed = skill_grade.get("observed_verdict") if skill_grade is not None else "unparsed"
    flip_class = flip.get("flip_class") if flip is not None else "unchanged_fail"
    bits = [
        f"case_id={case_id}",
        f"flip_class={flip_class}",
        f"baseline={base_observed} -> skill_assisted={skill_observed}",
    ]
    if profile_id:
        bits.insert(0, f"profile_id={profile_id}")
    errors = [
        _concise_error(grade)
        for grade in (base_grade, skill_grade)
        if grade is not None and not bool(grade.get("compliant"))
    ]
    summary = next((item for item in errors if item), "")
    if summary:
        bits.append(f"error={summary}")
    return redact_text("  " + "  ".join(str(bit) for bit in bits))


def _single_failure_lines(runs: Any) -> list[str]:
    lines: list[str] = []
    if not isinstance(runs, list):
        return lines
    for run in runs:
        if not isinstance(run, Mapping):
            continue
        grade = _grade_of(run)
        if grade is not None and not bool(grade.get("passed")):
            lines.append(_single_failure_line(run, grade))
    return lines


def _compare_failure_lines(
    baseline_runs: Any,
    skill_runs: Any,
    comparison: Mapping[str, Any],
    *,
    profile_id: str | None = None,
) -> list[str]:
    base_idx = _index_runs(baseline_runs)
    skill_idx = _index_runs(skill_runs)
    flips = _flip_index(comparison)
    lines: list[str] = []
    for case_id in sorted(set(base_idx) | set(skill_idx)):
        base_run = base_idx.get(case_id)
        skill_run = skill_idx.get(case_id)
        base_grade = _grade_of(base_run) if base_run is not None else None
        skill_grade = _grade_of(skill_run) if skill_run is not None else None
        base_failed = base_grade is None or not bool(base_grade.get("passed"))
        skill_failed = skill_grade is None or not bool(skill_grade.get("passed"))
        if base_failed or skill_failed:
            lines.append(
                _compare_failure_line(
                    case_id,
                    base_run=base_run,
                    skill_run=skill_run,
                    flip=flips.get(case_id),
                    profile_id=profile_id,
                )
            )
    return lines


def _collect_failure_lines(report: Mapping[str, Any]) -> list[str]:
    profiles = report.get("profiles")
    if isinstance(profiles, list):
        lines: list[str] = []
        for profile in profiles:
            if not isinstance(profile, Mapping):
                continue
            comparison = profile.get("skill_lift")
            profile_id = str(profile.get("profile_id") or "")
            if isinstance(comparison, Mapping):
                lines.extend(
                    _compare_failure_lines(
                        profile.get("runs"),
                        profile.get("skill_runs"),
                        comparison,
                        profile_id=profile_id,
                    )
                )
            else:
                lines.extend(_single_failure_lines(profile.get("runs")))
        return lines
    comparison = report.get("skill_lift")
    if isinstance(comparison, Mapping):
        return _compare_failure_lines(report.get("runs"), report.get("skill_runs"), comparison)
    return _single_failure_lines(report.get("runs"))


def format_failure_diagnostics(report: Mapping[str, Any]) -> list[str]:
    """Render compact redacted diagnostics for non-passing cases."""
    lines = ["Failure Diagnostics"]
    entries = _collect_failure_lines(report)
    if entries:
        lines.extend(entries)
    else:
        lines.append("  none (all cases passed)")
    return lines


def render_text_report(report: Mapping[str, Any], *, show_failures: bool = False) -> str:
    """Render a human-readable scoreboard from a structured report."""
    lines = [str(report.get("title") or "Paired Canary Bench"), ""]
    profiles = report.get("profiles")
    if isinstance(profiles, list):
        lines.extend(_render_profile_blocks(profiles))
    else:
        lines.extend(_render_live_blocks(report))
    if show_failures:
        if lines and lines[-1] != "":
            lines.append("")
        lines.extend(format_failure_diagnostics(report))
    return "\n".join(lines).rstrip() + "\n"


def render_json_report(report: Mapping[str, Any]) -> str:
    """Serialize a report as indented JSON."""
    return json.dumps(report, indent=2, sort_keys=True) + "\n"


def _markdown_table(
    metrics: Mapping[str, Any], *, extra: Mapping[str, Any] | None = None
) -> list[str]:
    lines = ["| Metric | Value |", "| --- | --- |"]
    source = dict(metrics)
    if extra:
        source.update(extra)
    for key in (*_METRIC_KEYS, "skill_lift_delta"):
        if key in source:
            lines.append(f"| {key} | {source.get(key)} |")
    return lines


def render_markdown_report(report: Mapping[str, Any]) -> str:
    """Render a compact markdown scoreboard."""
    title = str(report.get("title") or "Paired Canary Bench")
    comparison = report.get("skill_lift")
    if isinstance(comparison, Mapping):
        lines = [f"# {title}", "", "## Baseline", ""]
        lines.extend(_markdown_table(_metrics_of(comparison.get("baseline"))))
        lines.extend(["", "## Skill-Assisted", ""])
        lines.extend(_markdown_table(_metrics_of(comparison.get("skill_assisted"))))
        lines.extend(["", f"skill_lift_delta={comparison.get('skill_lift_delta')}"])
        return "\n".join(lines) + "\n"
    raw_metrics = report.get("metrics")
    metrics: Mapping[str, Any] = raw_metrics if isinstance(raw_metrics, Mapping) else {}
    extra = (
        {"skill_lift_delta": report.get("skill_lift_delta")}
        if "skill_lift_delta" in report
        else None
    )
    lines = [f"# {title}", ""]
    lines.extend(_markdown_table(metrics, extra=extra))
    return "\n".join(lines) + "\n"
