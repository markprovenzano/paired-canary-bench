"""Command-line interface for paired canary demos, live runs, and schema checks."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from paired_canary_bench.dataset import bundled_integrity_report, load_canary_schema, validate_suite
from paired_canary_bench.demo import run_demo
from paired_canary_bench.grader import render_json_report, render_text_report
from paired_canary_bench.jsonschema_lite import load_json
from paired_canary_bench.paths import canary_dir, mirror_parity_errors, schema_path
from paired_canary_bench.runner import run_live
from paired_canary_bench.schema import load_audit_verdict_schema
from paired_canary_bench.transport import redact_payload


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
        "--skill",
        default="structured_diff_review",
        help="Skill contract identifier used with --compare-skill.",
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


def _emit(
    report: dict[str, Any],
    *,
    as_json: bool,
    out: Path | None,
    show_failures: bool = False,
) -> None:
    redacted = redact_payload(report)
    if not isinstance(redacted, dict):
        redacted = report
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(render_json_report(redacted), encoding="utf-8")
    if as_json:
        sys.stdout.write(render_json_report(redacted))
        return
    if report.get("mode") == "sync_check" or "suite_errors" in report:
        status = "passed" if report.get("ok") else "needs attention"
        sys.stdout.write(f"Sync check {status}.\n")
        raw_integrity = report.get("integrity")
        integrity = raw_integrity if isinstance(raw_integrity, dict) else {}
        sys.stdout.write(
            f"Cases: {integrity.get('case_count')}  Pairs: {integrity.get('pair_count')}\n"
        )
        return
    sys.stdout.write(render_text_report(redacted, show_failures=show_failures))


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint used by ``python -m paired_canary_bench`` and the console script."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.max_tokens is not None and args.max_tokens <= 0:
            raise ValueError("--max-tokens must be a positive integer")
        if args.sync_check:
            report = run_sync_check()
            report["mode"] = "sync_check"
            _emit(report, as_json=args.json, out=args.out)
            return 0 if report.get("ok") else 1
        if args.demo:
            report = run_demo(split=args.split, compare_skill=args.compare_skill)
            _emit(
                report,
                as_json=args.json,
                out=args.out,
                show_failures=args.show_failures,
            )
            return 0
        if args.endpoint and args.model:
            report = run_live(
                endpoint=args.endpoint,
                model=args.model,
                api_key_env=args.api_key_env,
                split=args.split,
                dataset=args.dataset,
                compare_skill=args.compare_skill,
                skill_id=args.skill,
                timeout_seconds=args.timeout,
                max_tokens=args.max_tokens,
            )
            _emit(
                report,
                as_json=args.json,
                out=args.out,
                show_failures=args.show_failures,
            )
            return 0
        parser.error("Choose --demo, --sync-check, or --endpoint with --model.")
    except (OSError, ValueError) as exc:
        sys.stderr.write(f"{exc}\n")
        return 2
    return 2
