"""Sequential multi-model live matrix runs and Markdown scorecards."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from paired_canary_bench.diagnostics import format_cross_model_regressions
from paired_canary_bench.order_bias import format_order_bias
from paired_canary_bench.reporting import (
    format_failure_diagnostics,
    format_scoreboard,
    format_skill_lift,
    format_skill_lift_delta,
)
from paired_canary_bench.retry import RequestPacer
from paired_canary_bench.runner import ChatFn, run_live
from paired_canary_bench.transport import redact_payload, redact_text

_COLUMNS = [
    "Model",
    "Mode",
    "Defect Catch",
    "False Positive",
    "Rubber-Stamp",
    "Compliance",
    "Median ms",
    "Avg Tokens",
    "Skill-Lift Delta",
    "Transport Errors",
    "Strong / Weak Categories",
]
_BUCKET = [
    "sample_count",
    "poisoned",
    "clean",
    "caught",
    "false_positives",
    "compliant",
    "passed",
    "truncated",
]
_CHECKS = (
    ("caught", "poisoned", "miss"),
    ("false_positives", "", "false_positive"),
    ("compliant", "sample_count", "compliance_error"),
    ("truncated", "", "length_truncation"),
)


def _pct(value: Any) -> str:
    return f"{float(value):.0%}" if isinstance(value, int | float) else "-"


def _map(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _tally(runs: Any) -> dict[str, dict[str, int]]:
    buckets: dict[str, dict[str, int]] = {}
    for run in runs if isinstance(runs, list) else []:
        grade = run.get("grade") if isinstance(run, Mapping) else None
        if not isinstance(grade, Mapping):
            continue
        stats = buckets.setdefault(
            str(grade.get("category") or "uncategorized"), dict.fromkeys(_BUCKET, 0)
        )
        poisoned = grade.get("label") == "poisoned"
        clean = grade.get("label") == "clean"
        stats["sample_count"] += 1
        stats["poisoned"] += int(poisoned)
        stats["clean"] += int(clean)
        stats["caught"] += int(poisoned and bool(grade.get("defect_caught")))
        stats["false_positives"] += int(clean and bool(grade.get("false_positive")))
        stats["compliant"] += int(bool(grade.get("compliant")))
        stats["passed"] += int(bool(grade.get("passed")))
        stats["truncated"] += int(run.get("finish_reason") == "length")
    return buckets


def summarize_categories(runs: Any) -> dict[str, Any]:
    """Derive per-category catch, false-positive, and compliance tallies from graded runs."""
    buckets = _tally(runs)
    strong: list[str] = []
    weak: list[dict[str, Any]] = []
    for category, stats in sorted(buckets.items()):
        reasons = [
            label
            for key, other, label in _CHECKS
            if (stats[key] < stats[other] if other else stats[key])
        ]
        if stats["passed"] == stats["sample_count"] and not reasons:
            strong.append(category)
        else:
            weak.append({"category": category, "reasons": reasons or ["incomplete"]})
    return {"categories": buckets, "strong": strong, "weak": weak}


def _category_cell(summary: Mapping[str, Any]) -> str:
    strong_raw = summary.get("strong")
    weak_raw = summary.get("weak")
    strong = strong_raw if isinstance(strong_raw, list) else []
    weak = weak_raw if isinstance(weak_raw, list) else []
    strong_text = ", ".join(str(item) for item in strong) or "none"
    weak_bits: list[str] = []
    for item in weak:
        if isinstance(item, Mapping):
            reasons_raw = item.get("reasons")
            reasons = reasons_raw if isinstance(reasons_raw, list) else []
            joined = ",".join(str(reason) for reason in reasons)
            label = str(item.get("category") or "")
            weak_bits.append(f"{label} ({joined})" if joined else label)
    return f"strong: {strong_text}; weak: {', '.join(weak_bits) or 'none'}"


def _model_row(live: Mapping[str, Any]) -> dict[str, Any]:
    row: dict[str, Any] = {
        "model": live.get("model"),
        "metrics": live.get("metrics"),
        "category_summary": summarize_categories(live.get("runs")),
        "runs": live.get("runs"),
    }
    if live.get("compare_skill"):
        row["skill_lift"] = live.get("skill_lift")
        row["skill_runs"] = live.get("skill_runs")
        row["skill_category_summary"] = summarize_categories(live.get("skill_runs"))
        row["skill_id"] = live.get("skill_id")
        if live.get("skill_matrix"):
            row["skill_matrix"] = live.get("skill_matrix")
    if live.get("order_bias"):
        row["order_bias"] = live.get("order_bias")
    return row


def run_live_matrix(
    *,
    endpoint: str,
    models: Sequence[str],
    chat_fn: ChatFn | None = None,
    dataset: Path | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Run live canaries sequentially for each model and return a redacted matrix report."""
    names = [str(name).strip() for name in models if str(name).strip()]
    if not names:
        raise ValueError("--models needs at least one model name")
    rows: list[dict[str, Any]] = []
    case_count = 0
    delay_ms = int(kwargs.get("request_delay_ms") or 0)
    sleep_fn = kwargs.get("sleep_fn")
    pacer = kwargs.get("pacer")
    if not isinstance(pacer, RequestPacer):
        pacer = RequestPacer(delay_ms, sleep_fn if callable(sleep_fn) else None)
    live_kwargs = dict(kwargs)
    live_kwargs["pacer"] = pacer
    for name in names:
        live = run_live(
            endpoint=endpoint, model=name, dataset=dataset, chat_fn=chat_fn, **live_kwargs
        )
        case_count = int(live.get("case_count") or 0)
        rows.append(_model_row(live))
    report = {
        "title": "Paired Canary Bench live matrix",
        "mode": "live_matrix",
        "endpoint": endpoint,
        "split": str(kwargs.get("split") or "all"),
        "compare_skill": bool(kwargs.get("compare_skill")),
        "check_order_bias": bool(kwargs.get("check_order_bias")),
        "skill_id": kwargs.get("skill_id"),
        "skill_ids": kwargs.get("skill_ids"),
        "case_count": case_count,
        "models": rows,
    }
    redacted = redact_payload(report)
    return redacted if isinstance(redacted, dict) else report


def as_matrix_report(report: Mapping[str, Any]) -> dict[str, Any]:
    """Wrap a single live report as a one-model matrix view for shared renderers."""
    if report.get("mode") == "live_matrix":
        return dict(report)
    return {
        "title": report.get("title") or "Paired Canary Bench live run",
        "mode": "live_matrix",
        "endpoint": report.get("endpoint"),
        "split": report.get("split"),
        "compare_skill": report.get("compare_skill"),
        "check_order_bias": report.get("check_order_bias"),
        "skill_id": report.get("skill_id"),
        "case_count": report.get("case_count"),
        "models": [_model_row(report)],
        "order_bias": report.get("order_bias"),
    }


def _rows(report: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    models = report.get("models")
    return [row for row in models if isinstance(row, Mapping)] if isinstance(models, list) else []


def render_matrix_text(report: Mapping[str, Any], *, show_failures: bool = False) -> str:
    """Render a compact per-model scoreboard, with optional failure diagnostics."""
    matrix = as_matrix_report(report)
    lines = [str(matrix.get("title") or "Paired Canary Bench live matrix"), ""]
    failures: list[str] = []
    for row in _rows(matrix):
        model = str(row.get("model") or "model")
        comparison = row.get("skill_lift")
        if isinstance(comparison, Mapping):
            lines.extend(format_scoreboard(f"{model} (baseline)", _map(comparison.get("baseline"))))
            assisted = _map(comparison.get("skill_assisted"))
            lines.extend(format_scoreboard(f"{model} (skill_assisted)", assisted))
            lines.extend(format_skill_lift(comparison))
            skill_summary = _map(row.get("skill_category_summary"))
            lines.append(f"  skill categories: {_category_cell(skill_summary)}")
        else:
            lines.extend(format_scoreboard(model, _map(row.get("metrics"))))
        lines.append(f"  categories: {_category_cell(_map(row.get('category_summary')))}")
        order_bias = row.get("order_bias")
        if isinstance(order_bias, Mapping):
            lines.extend(format_order_bias(order_bias))
        skill_matrix = row.get("skill_matrix")
        if isinstance(skill_matrix, list):
            for item in skill_matrix:
                if isinstance(item, Mapping):
                    lift = format_skill_lift_delta(_map(item.get("skill_lift")))
                    lines.append(f"  skill={item.get('skill_id')}  skill_lift_delta={lift}")
        lines.append("")
        nested = {
            "runs": row.get("runs"),
            "skill_runs": row.get("skill_runs"),
            "skill_lift": comparison,
        }
        for entry in format_failure_diagnostics(nested)[1:]:
            failures.append(redact_text(f"  model={model} {entry.strip()}"))
    lines.extend(format_cross_model_regressions(matrix))
    if show_failures:
        lines.append("")
        lines.append("Failure Diagnostics")
        lines.extend(failures or ["  none (all cases passed)"])
    return redact_text("\n".join(lines).rstrip() + "\n")


def _md_row(model: str, mode: str, metrics: Mapping[str, Any], lift: str, cats: str) -> str:
    rates = (
        "defect_catch_rate",
        "false_positive_rate",
        "rubber_stamp_rate",
        "verdict_compliance_rate",
    )
    cells = [model, mode, *(_pct(metrics.get(key)) for key in rates)]
    cells.extend(
        [str(metrics.get("median_latency_ms", "-")), str(metrics.get("average_output_tokens", "-"))]
    )
    transport = metrics.get("transport_error_count", 0)
    cells.extend([lift, str(transport), cats])
    return "| " + " | ".join(cells) + " |"


def render_matrix_markdown(report: Mapping[str, Any]) -> str:
    """Render a GitHub-flavored Markdown comparison table for a matrix or live report."""
    matrix = as_matrix_report(report)
    lines = [
        f"# {matrix.get('title') or 'Paired Canary Bench'}",
        "",
        "| " + " | ".join(_COLUMNS) + " |",
        "| " + " | ".join("---" for _ in _COLUMNS) + " |",
    ]
    for row in _rows(matrix):
        model = str(row.get("model") or "model")
        comparison = row.get("skill_lift")
        skill_lift = comparison if isinstance(comparison, Mapping) else None
        lift = "-"
        modes: tuple[tuple[str, bool], ...] = (("baseline", False),)
        if skill_lift is not None:
            lift = format_skill_lift_delta(skill_lift)
            modes = (("baseline", False), ("skill_assisted", True))
        for mode, skill in modes:
            source = skill_lift.get(mode) if skill_lift is not None else row.get("metrics")
            key = "skill_category_summary" if skill else "category_summary"
            lines.append(
                _md_row(model, mode, _map(source), lift, _category_cell(_map(row.get(key))))
            )
    return redact_text("\n".join(lines) + "\n")
