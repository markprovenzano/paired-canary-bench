"""Live paired-canary execution against an OpenAI-compatible endpoint."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from paired_canary_bench.dataset import load_cases
from paired_canary_bench.grader import compare_skill_runs, grade_case, summarize_metrics
from paired_canary_bench.order_bias import compare_order_runs, swapped_presentation_cases
from paired_canary_bench.prompts import build_system_instruction, build_user_prompt
from paired_canary_bench.retry import DEFAULT_MAX_RETRIES, RequestPacer, SleepFn
from paired_canary_bench.schema import strip_thinking_blocks
from paired_canary_bench.skills import DEFAULT_SKILL_ID, load_skill
from paired_canary_bench.transport import complete_chat, resolve_api_key

ChatFn = Callable[..., dict[str, Any]]
TRUNCATED_COMPLIANCE_ERROR = "truncated: finish_reason='length' before complete AuditVerdict JSON"


def _thinking_chars(result: Mapping[str, Any], text: str) -> int:
    reasoning = result.get("reasoning_text")
    reasoning_text = reasoning if isinstance(reasoning, str) else ""
    _visible, stripped = strip_thinking_blocks(text)
    return len(reasoning_text) + len(stripped)


def _mark_transport_failure(grade: dict[str, Any], result: Mapping[str, Any]) -> None:
    grade["passed"] = False
    grade["compliant"] = False
    grade["observed_verdict"] = "unparsed"
    grade["defect_caught"] = False
    grade["false_positive"] = False
    grade["rubber_stamped"] = False
    grade["transport_error"] = True
    grade["compliance_errors"] = [str(result.get("error") or "transport failed")]


def _grade_live_case(
    case: Mapping[str, Any],
    result: Mapping[str, Any],
    *,
    mode: str,
) -> dict[str, Any]:
    text = str(result.get("output_text") or "")
    grade = grade_case(case, text)
    if not result.get("ok"):
        _mark_transport_failure(grade, result)
    elif grade.get("compliant") is False and result.get("finish_reason") == "length":
        errors = [str(item) for item in grade.get("compliance_errors") or []]
        errors.insert(0, TRUNCATED_COMPLIANCE_ERROR)
        grade["compliance_errors"] = errors
    return {
        "case_id": case.get("case_id"),
        "mode": mode,
        "latency_ms": int(result.get("latency_ms") or 0),
        "output_tokens": int(result.get("output_tokens") or 0),
        "input_tokens": int(result.get("input_tokens") or 0),
        "ok": bool(result.get("ok")),
        "error": result.get("error"),
        "finish_reason": result.get("finish_reason"),
        "response_text": text,
        "thinking_chars": _thinking_chars(result, text),
        "grade": grade,
    }


def _chat_kwargs(case: Mapping[str, Any], request: Mapping[str, Any], instruction: str) -> dict:
    kwargs: dict[str, Any] = {
        "endpoint": request["endpoint"],
        "model": request["model"],
        "system_instruction": instruction,
        "user_prompt": build_user_prompt(case, reverse_diff=bool(request.get("reverse_diff"))),
        "api_key": request["api_key"],
        "timeout_seconds": request["timeout_seconds"],
        "max_retries": request["max_retries"],
        "sleep_fn": request["sleep_fn"],
    }
    if request.get("max_tokens") is not None:
        kwargs["max_tokens"] = request["max_tokens"]
    return kwargs


def _review_cases(
    cases: list[dict[str, Any]],
    request: Mapping[str, Any],
    *,
    skill: Mapping[str, Any] | None,
    chat_fn: ChatFn,
    pacer: RequestPacer,
) -> list[dict[str, Any]]:
    mode = "skill_assisted" if skill is not None else "baseline"
    instruction = build_system_instruction(skill=skill)
    runs: list[dict[str, Any]] = []
    for case in cases:
        pacer.wait()
        result = chat_fn(**_chat_kwargs(case, request, instruction))
        runs.append(_grade_live_case(case, result, mode=mode))
    return runs


def run_live(  # noqa: PLR0913
    *,
    endpoint: str,
    model: str,
    api_key_env: str | None = None,
    split: str = "all",
    dataset: Path | None = None,
    compare_skill: bool = False,
    skill_id: str = DEFAULT_SKILL_ID,
    skill_ids: list[str] | None = None,
    timeout_seconds: float = 60.0,
    chat_fn: ChatFn | None = None,
    max_tokens: int | None = None,
    max_retries: int = DEFAULT_MAX_RETRIES,
    request_delay_ms: int = 0,
    sleep_fn: SleepFn | None = None,
    pacer: RequestPacer | None = None,
    check_order_bias: bool = False,
) -> dict[str, Any]:
    """Run bundled or custom canaries against a live OpenAI-compatible endpoint."""
    cases = load_cases(split=split, dataset=dataset)
    api_key = resolve_api_key(api_key_env)
    transport = chat_fn or complete_chat
    sleeper = sleep_fn or time.sleep
    request_pacer = pacer or RequestPacer(request_delay_ms, sleeper)
    request = {
        "endpoint": endpoint,
        "model": model,
        "api_key": api_key,
        "timeout_seconds": timeout_seconds,
        "max_tokens": max_tokens,
        "max_retries": max_retries,
        "sleep_fn": sleeper,
        "reverse_diff": False,
    }
    baseline = _review_cases(cases, request, skill=None, chat_fn=transport, pacer=request_pacer)
    report: dict[str, Any] = {
        "title": "Paired Canary Bench live run",
        "mode": "live",
        "endpoint": endpoint,
        "model": model,
        "split": split,
        "compare_skill": compare_skill,
        "case_count": len(cases),
        "metrics": summarize_metrics(baseline),
        "runs": baseline,
    }
    selected = list(skill_ids) if skill_ids else [skill_id]
    if compare_skill:
        _attach_skill_runs(
            report,
            cases=cases,
            baseline=baseline,
            skill_ids=selected,
            request=request,
            chat_fn=transport,
            pacer=request_pacer,
        )
    if check_order_bias:
        original = report["skill_runs"] if compare_skill else baseline
        report["order_bias"] = _order_bias_pass(
            cases,
            original,
            request=request,
            chat_fn=transport,
            pacer=request_pacer,
            skill_id=selected[0] if compare_skill else None,
        )
        report["check_order_bias"] = True
    return report


def _attach_skill_runs(  # noqa: PLR0913
    report: dict[str, Any],
    *,
    cases: list[dict[str, Any]],
    baseline: list[dict[str, Any]],
    skill_ids: list[str],
    request: Mapping[str, Any],
    chat_fn: ChatFn,
    pacer: RequestPacer,
) -> None:
    matrix: list[dict[str, Any]] = []
    for skill_id in skill_ids:
        skill = load_skill(skill_id)
        assisted = _review_cases(cases, request, skill=skill, chat_fn=chat_fn, pacer=pacer)
        comparison = compare_skill_runs(baseline, assisted)
        matrix.append(
            {
                "skill_id": skill_id,
                "skill_runs": assisted,
                "skill_lift": comparison,
                "skill_lift_delta": comparison["skill_lift_delta"],
            }
        )
    primary = matrix[0]
    report["skill_id"] = primary["skill_id"]
    report["skill_ids"] = list(skill_ids)
    report["skill_runs"] = primary["skill_runs"]
    report["skill_lift"] = primary["skill_lift"]
    report["skill_lift_delta"] = primary["skill_lift_delta"]
    if len(matrix) > 1:
        report["skill_matrix"] = matrix


def _order_bias_pass(  # noqa: PLR0913
    cases: list[dict[str, Any]],
    baseline: list[dict[str, Any]],
    *,
    request: Mapping[str, Any],
    chat_fn: ChatFn,
    pacer: RequestPacer,
    skill_id: str | None,
) -> dict[str, Any]:
    swapped_cases = swapped_presentation_cases(cases)
    swapped_request = dict(request)
    swapped_request["reverse_diff"] = False
    skill = load_skill(skill_id) if skill_id else None
    swapped_runs = _review_cases(
        swapped_cases, swapped_request, skill=skill, chat_fn=chat_fn, pacer=pacer
    )
    return compare_order_runs(baseline, swapped_runs)
