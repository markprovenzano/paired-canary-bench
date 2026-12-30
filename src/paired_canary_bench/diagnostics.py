"""Compact redacted failure diagnostics for non-passing canary cases."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from paired_canary_bench.transport import redact_text


def _grade_of(run: Mapping[str, Any]) -> Mapping[str, Any] | None:
    grade = run.get("grade")
    return grade if isinstance(grade, Mapping) else None


def _failure_kind(grade: Mapping[str, Any]) -> str:
    if bool(grade.get("transport_error")):
        return "transport_error"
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
    if error and (not bool(grade.get("compliant")) or bool(grade.get("transport_error"))):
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
    kinds = [
        _failure_kind(grade)
        for grade in (base_grade, skill_grade)
        if grade is not None and bool(grade.get("transport_error"))
    ]
    if kinds:
        bits.append("failure=transport_error")
    errors = [
        _concise_error(grade)
        for grade in (base_grade, skill_grade)
        if grade is not None
        and (not bool(grade.get("compliant")) or bool(grade.get("transport_error")))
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


_REGRESSION_FLIPS = frozenset({"hurt_false_positive", "hurt_missed_defect"})


def _matrix_rows(report: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    if report.get("mode") == "live_matrix":
        models = report.get("models")
        return (
            [row for row in models if isinstance(row, Mapping)] if isinstance(models, list) else []
        )
    if report.get("mode") == "demo":
        profiles = report.get("profiles")
        rows: list[Mapping[str, Any]] = []
        if isinstance(profiles, list):
            for profile in profiles:
                if isinstance(profile, Mapping):
                    rows.append(
                        {
                            "model": profile.get("profile_id"),
                            "runs": profile.get("runs"),
                            "skill_lift": profile.get("skill_lift"),
                            "skill_runs": profile.get("skill_runs"),
                        }
                    )
        return rows
    return [
        {
            "model": report.get("model") or "run",
            "runs": report.get("runs"),
            "skill_lift": report.get("skill_lift"),
            "skill_runs": report.get("skill_runs"),
        }
    ]


def _note_regression(
    tallies: dict[str, dict[str, Any]],
    *,
    case_id: str,
    model: str,
) -> None:
    bucket = tallies.setdefault(case_id, {"case_id": case_id, "regression_count": 0, "models": []})
    bucket["regression_count"] = int(bucket["regression_count"]) + 1
    models = bucket["models"]
    if isinstance(models, list) and model not in models:
        models.append(model)


def top_cross_model_regressions(
    report: Mapping[str, Any], *, limit: int = 5
) -> list[dict[str, Any]]:
    """Rank cases that regress across models, preferring skill-lift hurt flips."""
    tallies: dict[str, dict[str, Any]] = {}
    for row in _matrix_rows(report):
        model = str(row.get("model") or "model")
        comparison = row.get("skill_lift")
        if isinstance(comparison, Mapping):
            for flip in comparison.get("flips") or []:
                if isinstance(flip, Mapping) and str(flip.get("flip_class")) in _REGRESSION_FLIPS:
                    _note_regression(tallies, case_id=str(flip.get("case_id")), model=model)
            continue
        for run in row.get("runs") or []:
            grade = run.get("grade") if isinstance(run, Mapping) else None
            if isinstance(grade, Mapping) and not bool(grade.get("passed")):
                _note_regression(tallies, case_id=str(run.get("case_id")), model=model)
    ranked = sorted(
        tallies.values(),
        key=lambda item: (-int(item["regression_count"]), str(item["case_id"])),
    )
    return ranked[: max(0, limit)]


def format_cross_model_regressions(report: Mapping[str, Any]) -> list[str]:
    """Render the top cross-model case regressions."""
    lines = ["Cross-Model Case Regressions"]
    rows = top_cross_model_regressions(report)
    if not rows:
        lines.append("  none")
        return lines
    for item in rows:
        models = ", ".join(str(name) for name in item.get("models") or [])
        lines.append(
            f"  case_id={item.get('case_id')}  regression_count={item.get('regression_count')}  "
            f"models={models}"
        )
    return lines
