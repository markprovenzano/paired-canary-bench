"""Command-line interface for paired canary demos, live runs, and schema checks."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from paired_canary_bench.dataset import bundled_integrity_report, load_canary_schema, validate_suite
from paired_canary_bench.demo import run_demo
from paired_canary_bench.dossier import write_dossier_files
from paired_canary_bench.grader import (
    render_json_report,
    render_markdown_report,
    render_text_report,
)
from paired_canary_bench.jsonschema_lite import load_json
from paired_canary_bench.matrix import (
    as_matrix_report,
    render_matrix_markdown,
    render_matrix_text,
    run_live_matrix,
)
from paired_canary_bench.paths import canary_dir, mirror_parity_errors, schema_path
from paired_canary_bench.runner import run_live
from paired_canary_bench.schema import load_audit_verdict_schema
from paired_canary_bench.skills import DEFAULT_SKILL_ID, load_skill
from paired_canary_bench.transport import redact_payload


def parse_model_list(raw: str) -> list[str]:
    """Split a comma-separated model list, keeping first-seen order."""
    models: list[str] = []
    seen: set[str] = set()
    for part in raw.split(","):
        name = part.strip()
        if name and name not in seen:
            seen.add(name)
            models.append(name)
    return models


def build_parser() -> argparse.ArgumentParser:
    """Build the paired-canary-bench argument parser."""
    parser = argparse.ArgumentParser(
        prog="paired-canary-bench",
        description="Run paired poisoned vs clean code-review canaries.",
    )
    parser.add_argument("--demo", action="store_true", help="Run the offline deterministic demo.")
    parser.add_argument(
        "--endpoint", help="OpenAI-compatible base URL, such as a local Ollama /v1."
    )
    parser.add_argument("--model", help="Model name served by the endpoint.")
    parser.add_argument(
        "--models",
        help="Comma-separated model names for a sequential live matrix run.",
    )
    parser.add_argument(
        "--api-key-env",
        help="Environment variable name that holds the API key.",
    )
    parser.add_argument(
        "--split",
        choices=("all", "dev", "held_out"),
        default="all",
        help="Bundled suite split to run.",
    )
    parser.add_argument(
        "--compare-skill",
        action="store_true",
        help="Run matched baseline vs skill-contract pairs and print skill-lift flips.",
    )
    parser.add_argument("--dataset", type=Path, help="Custom canary suite JSON path.")
    parser.add_argument("--out", type=Path, help="Write a redacted JSON report to this path.")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON.")
    parser.add_argument(
        "--markdown",
        action="store_true",
        help="Print a GitHub-flavored Markdown scorecard.",
    )
    parser.add_argument(
        "--markdown-out",
        type=Path,
        help="Write a redacted Markdown scorecard to this path.",
    )
    parser.add_argument(
        "--show-failures",
        action="store_true",
        help="Print compact redacted diagnostics for non-passing cases.",
    )
    parser.add_argument(
        "--sync-check",
        action="store_true",
        help="Validate bundled canary suites against the packaged JSON schemas.",
    )
    parser.add_argument("--timeout", type=float, default=60.0, help="HTTP timeout in seconds.")
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Optional completion token cap for thinking models.",
    )
    parser.add_argument(
        "--request-delay-ms",
        type=int,
        default=0,
        help="Optional pause in milliseconds between live HTTP requests.",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=2,
        help="Bounded retries for HTTP 429, 5xx, and timeout errors.",
    )
    parser.add_argument(
        "--skill",
        default=DEFAULT_SKILL_ID,
        help=(
            "Skill contract identifier used with --compare-skill. "
            "Comma-separated names run a head-to-head skill matrix."
        ),
    )
    parser.add_argument(
        "--check-order-bias",
        action="store_true",
        help="Re-run cases in swapped presentation order and report order_flip_rate.",
    )
    parser.add_argument(
        "--export-dossier",
        type=Path,
        help="Write a sanitized Markdown dossier to this path.",
    )
    parser.add_argument(
        "--dossier-json",
        type=Path,
        help="Write a sanitized companion JSON dossier to this path.",
    )
    return parser


def run_sync_check() -> dict[str, Any]:
    """Validate bundled schemas, suites, and category coverage."""
    audit_schema = load_audit_verdict_schema()
    canary_schema = load_canary_schema()
    suite_errors: dict[str, list[str]] = {}
    for name in ("dev", "held_out"):
        payload = load_json(canary_dir() / f"{name}.json")
        suite_errors[name] = validate_suite(payload, schema=canary_schema)
    integrity = bundled_integrity_report()
    parity_errors = mirror_parity_errors()
    schema_ok = (
        audit_schema.get("$schema") == "https://json-schema.org/draft/2020-12/schema"
        and canary_schema.get("$schema") == "https://json-schema.org/draft/2020-12/schema"
        and schema_path("audit_verdict.json").exists()
        and schema_path("canary_suite.json").exists()
    )
    suites_ok = all(not errors for errors in suite_errors.values())
    ok = schema_ok and integrity["ok"] and suites_ok and not parity_errors
    return {
        "title": "Paired Canary Bench sync check",
        "ok": ok,
        "schema_ok": schema_ok,
        "integrity": integrity,
        "suite_errors": suite_errors,
        "mirror_parity_ok": not parity_errors,
        "mirror_parity_errors": parity_errors,
        "audit_verdict_schema": str(schema_path("audit_verdict.json")),
        "canary_suite_schema": str(schema_path("canary_suite.json")),
    }


def _markdown_report(report: dict[str, Any]) -> str:
    if report.get("mode") in {"live", "live_matrix"}:
        return render_matrix_markdown(as_matrix_report(report))
    return render_markdown_report(report)


def _text_report(report: dict[str, Any], *, show_failures: bool) -> str:
    if report.get("mode") == "live_matrix":
        return render_matrix_text(report, show_failures=show_failures)
    if report.get("mode") == "sync_check" or "suite_errors" in report:
        status = "passed" if report.get("ok") else "needs attention"
        raw_integrity = report.get("integrity")
        integrity = raw_integrity if isinstance(raw_integrity, dict) else {}
        return (
            f"Sync check {status}.\n"
            f"Cases: {integrity.get('case_count')}  Pairs: {integrity.get('pair_count')}\n"
        )
    return render_text_report(report, show_failures=show_failures)


def _emit(
    report: dict[str, Any],
    args: argparse.Namespace,
) -> None:
    redacted = redact_payload(report)
    if not isinstance(redacted, dict):
        redacted = report
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(render_json_report(redacted), encoding="utf-8")
    markdown = _markdown_report(redacted)
    if args.markdown_out is not None:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(markdown, encoding="utf-8")
    if args.export_dossier is not None or args.dossier_json is not None:
        write_dossier_files(
            redacted,
            markdown_path=args.export_dossier,
            json_path=args.dossier_json,
        )
    if args.json:
        sys.stdout.write(render_json_report(redacted))
        return
    if args.markdown:
        sys.stdout.write(markdown)
        return
    sys.stdout.write(_text_report(redacted, show_failures=args.show_failures))


def _validate_flags(args: argparse.Namespace) -> list[str] | None:
    if args.max_tokens is not None and args.max_tokens <= 0:
        raise ValueError("--max-tokens must be a positive integer")
    if args.request_delay_ms < 0:
        raise ValueError("--request-delay-ms must be a non-negative integer")
    if args.max_retries < 0:
        raise ValueError("--max-retries must be a non-negative integer")
    if args.json and args.markdown:
        raise ValueError("Choose --json or --markdown")
    if args.model and args.models:
        raise ValueError("Choose --model or --models")
    skill_ids = parse_model_list(args.skill)
    if not skill_ids:
        raise ValueError("--skill needs at least one skill name")
    for skill_id in skill_ids:
        load_skill(skill_id)
    args.skill_ids = skill_ids
    args.skill = skill_ids[0]
    if args.models is None:
        return None
    models = parse_model_list(args.models)
    if not models:
        raise ValueError("--models needs at least one model name")
    return models


def _live_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "endpoint": args.endpoint,
        "api_key_env": args.api_key_env,
        "split": args.split,
        "dataset": args.dataset,
        "compare_skill": args.compare_skill,
        "skill_id": args.skill,
        "skill_ids": getattr(args, "skill_ids", [args.skill]),
        "timeout_seconds": args.timeout,
        "max_tokens": args.max_tokens,
        "request_delay_ms": args.request_delay_ms,
        "max_retries": args.max_retries,
        "check_order_bias": args.check_order_bias,
    }


def _run_report(
    args: argparse.Namespace, models: list[str] | None, parser: argparse.ArgumentParser
) -> dict[str, Any]:
    if args.sync_check:
        report = run_sync_check()
        report["mode"] = "sync_check"
        return report
    if args.demo:
        return run_demo(
            split=args.split,
            compare_skill=args.compare_skill,
            check_order_bias=args.check_order_bias,
            skill_id=args.skill,
            skill_ids=getattr(args, "skill_ids", [args.skill]),
        )
    if args.endpoint and models:
        return run_live_matrix(models=models, **_live_kwargs(args))
    if args.endpoint and args.model:
        return run_live(model=args.model, **_live_kwargs(args))
    parser.error("Choose --demo, --sync-check, or --endpoint with --model or --models.")
    raise AssertionError("parser.error exits")


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint used by ``python -m paired_canary_bench`` and the console script."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        models = _validate_flags(args)
        report = _run_report(args, models, parser)
        _emit(report, args)
        if report.get("mode") == "sync_check":
            return 0 if report.get("ok") else 1
        return 0
    except (OSError, ValueError) as exc:
        sys.stderr.write(f"{exc}\n")
        return 2
