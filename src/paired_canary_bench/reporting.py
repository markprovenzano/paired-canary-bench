"""Scoreboard, skill-lift, markdown, and failure-diagnostic report rendering."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from paired_canary_bench.diagnostics import (
    format_cross_model_regressions,
    format_failure_diagnostics,
)
from paired_canary_bench.order_bias import format_order_bias

FLIP_CLASSES: tuple[str, ...] = (
    "helped_catch_defect",
    "helped_avoid_fp",
    "hurt_false_positive",
    "hurt_missed_defect",
    "unchanged_pass",
    "unchanged_fail",
)
TRANSPORT_LIFT_NA = "n/a (transport errors)"
_METRIC_KEYS: tuple[str, ...] = (
    "defect_catch_rate",
    "false_positive_rate",
    "rubber_stamp_rate",
    "verdict_compliance_rate",
    "transport_error_count",
    "transport_error_rate",
    "median_latency_ms",
    "average_output_tokens",
)


def _pct(value: Any) -> str:
    return f"{float(value):.0%}" if isinstance(value, int | float) else "-"


def format_skill_lift_delta(comparison: Mapping[str, Any]) -> str:
    """Render a numeric skill-lift delta or the degraded transport-error marker."""
    if comparison.get("comparison_valid") is False:
        return TRANSPORT_LIFT_NA
    raw = comparison.get("skill_lift_delta")
    if isinstance(raw, int | float) and not isinstance(raw, bool):
        return f"{float(raw):+.2%}"
    return TRANSPORT_LIFT_NA


def format_scoreboard(title: str, metrics: Mapping[str, Any]) -> list[str]:
    """Render one plain-English scoreboard block."""
    transport_count = metrics.get("transport_error_count", 0)
    transport_rate = metrics.get("transport_error_rate", 0.0)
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
        (f"  transport_error_count={transport_count}  transport_error_rate={_pct(transport_rate)}"),
    ]


def format_skill_lift(comparison: Mapping[str, Any]) -> list[str]:
    """Render the skill-lift delta and flip summary."""
    raw_counts = comparison.get("flip_counts")
    counts: Mapping[str, Any] = raw_counts if isinstance(raw_counts, Mapping) else {}
    flip_bits = "  ".join(f"{name}={int(counts.get(name, 0))}" for name in FLIP_CLASSES)
    lines = [
        "Skill-Lift Delta",
        f"  skill_lift_delta={format_skill_lift_delta(comparison)}",
        f"  {flip_bits}",
    ]
    if comparison.get("comparison_valid") is False:
        lines.insert(1, "  comparison_valid=false  transport_errors=present")
    return lines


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


def _append_skill_matrix(lines: list[str], report: Mapping[str, Any]) -> None:
    skill_matrix = report.get("skill_matrix")
    if not isinstance(skill_matrix, list):
        return
    for item in skill_matrix:
        if isinstance(item, Mapping):
            lift = format_skill_lift_delta(_metrics_of(item.get("skill_lift")))
            lines.append(f"  skill={item.get('skill_id')}  skill_lift_delta={lift}")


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
        _append_skill_matrix(lines, report)
        return lines
    metrics = report.get("metrics")
    if isinstance(metrics, Mapping):
        lines.extend(format_scoreboard("Scoreboard", metrics))
    _append_skill_matrix(lines, report)
    return lines


def _append_order_bias(lines: list[str], report: Mapping[str, Any]) -> None:
    order_bias = report.get("order_bias")
    if isinstance(order_bias, Mapping):
        if lines and lines[-1] != "":
            lines.append("")
        lines.extend(format_order_bias(order_bias))
        return
    profiles = report.get("profiles")
    if not isinstance(profiles, list):
        return
    blocks: list[str] = []
    for profile in profiles:
        if not isinstance(profile, Mapping):
            continue
        nested = profile.get("order_bias")
        if isinstance(nested, Mapping):
            blocks.append(f"{profile.get('profile_id')}")
            blocks.extend(format_order_bias(nested)[1:])
    if blocks:
        if lines and lines[-1] != "":
            lines.append("")
        lines.append("Order Bias")
        lines.extend(blocks)


def render_text_report(report: Mapping[str, Any], *, show_failures: bool = False) -> str:
    """Render a human-readable scoreboard from a structured report."""
    lines = [str(report.get("title") or "Paired Canary Bench"), ""]
    profiles = report.get("profiles")
    if isinstance(profiles, list):
        lines.extend(_render_profile_blocks(profiles))
    else:
        lines.extend(_render_live_blocks(report))
    _append_order_bias(lines, report)
    if report.get("compare_skill") or report.get("mode") == "live_matrix":
        if lines and lines[-1] != "":
            lines.append("")
        lines.extend(format_cross_model_regressions(report))
    if show_failures:
        if lines and lines[-1] != "":
            lines.append("")
        lines.extend(format_failure_diagnostics(report))
    return "\n".join(lines).rstrip() + "\n"


def render_json_report(report: Mapping[str, Any]) -> str:
    """Serialize a report as indented JSON."""
    return json.dumps(report, indent=2, sort_keys=True) + "\n"


def _markdown_value(key: str, value: Any) -> Any:
    if key == "skill_lift_delta" and value is None:
        return TRANSPORT_LIFT_NA
    return value


def _markdown_table(
    metrics: Mapping[str, Any], *, extra: Mapping[str, Any] | None = None
) -> list[str]:
    lines = ["| Metric | Value |", "| --- | --- |"]
    source = dict(metrics)
    if extra:
        source.update(extra)
    for key in (*_METRIC_KEYS, "skill_lift_delta", "comparison_valid"):
        if key in source:
            lines.append(f"| {key} | {_markdown_value(key, source.get(key))} |")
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
        delta = format_skill_lift_delta(comparison)
        rendered = delta if delta == TRANSPORT_LIFT_NA else comparison.get("skill_lift_delta")
        lines.extend(["", f"skill_lift_delta={rendered}"])
        if comparison.get("comparison_valid") is False:
            lines.append("comparison_valid=false")
            lines.append("transport_errors=present")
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


__all__ = [
    "FLIP_CLASSES",
    "TRANSPORT_LIFT_NA",
    "format_cross_model_regressions",
    "format_failure_diagnostics",
    "format_scoreboard",
    "format_skill_lift",
    "format_skill_lift_delta",
    "render_json_report",
    "render_markdown_report",
    "render_text_report",
]
