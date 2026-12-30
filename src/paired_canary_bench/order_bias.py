"""Deterministic presentation-order swaps and order-flip scoring."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from paired_canary_bench.prompts import reverse_diff_sections


def swapped_presentation_cases(cases: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Return clean-first pair order with reversed multi-file diff sections."""
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    pair_order: list[str] = []
    for case in cases:
        pair_id = str(case.get("pair_id") or case.get("case_id") or "")
        if pair_id not in grouped:
            pair_order.append(pair_id)
            grouped[pair_id] = []
        grouped[pair_id].append(case)
    swapped: list[dict[str, Any]] = []
    for pair_id in pair_order:
        members = grouped[pair_id]
        clean = [case for case in members if str(case.get("label")) == "clean"]
        poisoned = [case for case in members if str(case.get("label")) != "clean"]
        for case in (*clean, *poisoned):
            item = dict(case)
            item["diff"] = reverse_diff_sections(str(case.get("diff") or ""))
            swapped.append(item)
    return swapped


def _index_runs(runs: Sequence[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    indexed: dict[str, Mapping[str, Any]] = {}
    for run in runs:
        indexed[str(run.get("case_id"))] = run
    return indexed


def _observed(run: Mapping[str, Any] | None) -> str:
    if run is None:
        return "missing"
    grade = run.get("grade")
    if isinstance(grade, Mapping):
        return str(grade.get("observed_verdict") or "unparsed")
    return "unparsed"


def _passed(run: Mapping[str, Any] | None) -> bool | None:
    if run is None:
        return None
    grade = run.get("grade")
    if isinstance(grade, Mapping):
        return bool(grade.get("passed"))
    return False


def compare_order_runs(
    original_runs: Sequence[Mapping[str, Any]],
    swapped_runs: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Score verdict and pass/fail flips between original and swapped presentation."""
    original = _index_runs(original_runs)
    swapped = _index_runs(swapped_runs)
    case_ids = sorted(set(original) | set(swapped))
    flips: list[dict[str, Any]] = []
    flipped = 0
    for case_id in case_ids:
        left = original.get(case_id)
        right = swapped.get(case_id)
        verdict_flip = _observed(left) != _observed(right)
        pass_flip = _passed(left) != _passed(right)
        changed = verdict_flip or pass_flip
        flipped += int(changed)
        if changed:
            flips.append(
                {
                    "case_id": case_id,
                    "original_verdict": _observed(left),
                    "swapped_verdict": _observed(right),
                    "original_passed": _passed(left),
                    "swapped_passed": _passed(right),
                }
            )
    sample_count = len(case_ids)
    rate = round(flipped / sample_count, 4) if sample_count else 0.0
    return {
        "sample_count": sample_count,
        "order_flip_count": flipped,
        "order_flip_rate": rate,
        "presentation": "clean_first_and_reversed_diff_sections",
        "flips": flips,
        "runs": list(swapped_runs),
    }


def format_order_bias(order_bias: Mapping[str, Any]) -> list[str]:
    """Render a compact order-bias summary."""
    return [
        "Order Bias",
        (
            f"  order_flip_rate={float(order_bias.get('order_flip_rate') or 0.0):.0%}  "
            f"order_flip_count={int(order_bias.get('order_flip_count') or 0)}  "
            f"sample_count={int(order_bias.get('sample_count') or 0)}"
        ),
        "  presentation="
        + str(order_bias.get("presentation") or "clean_first_and_reversed_diff_sections"),
    ]
