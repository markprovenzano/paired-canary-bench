"""Live paired-canary execution against an OpenAI-compatible endpoint."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from paired_canary_bench.dataset import load_cases
from paired_canary_bench.grader import compare_skill_runs, grade_case, summarize_metrics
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
        "user_prompt": build_user_prompt(case),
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
    timeout_seconds: float = 60.0,
    chat_fn: ChatFn | None = None,
    max_tokens: int | None = None,
    max_retries: int = DEFAULT_MAX_RETRIES,
    request_delay_ms: int = 0,
    sleep_fn: SleepFn | None = None,
    pacer: RequestPacer | None = None,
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
    if compare_skill:
        skill = load_skill(skill_id)
        assisted = _review_cases(
            cases, request, skill=skill, chat_fn=transport, pacer=request_pacer
        )
        comparison = compare_skill_runs(baseline, assisted)
        report["skill_id"] = skill_id
        report["skill_runs"] = assisted
        report["skill_lift"] = comparison
        report["skill_lift_delta"] = comparison["skill_lift_delta"]
    return report
