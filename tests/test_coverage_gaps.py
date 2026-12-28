"""Additional offline coverage for transport, schema helpers, CLI, and sync."""

from __future__ import annotations

import io
import json
import unittest
import urllib.request
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from helpers import rejected_verdict, synth_api_key, valid_verdict
from paired_canary_bench.cli import main
from paired_canary_bench.dataset import load_bundled_cases, load_suite_file
from paired_canary_bench.runner import run_live
from paired_canary_bench.schema import (
    clean_str_list,
    extract_structured_verdict_json,
    looks_like_audit_verdict,
    parse_audit_verdict,
    validate_audit_verdict,
)
from paired_canary_bench.skills import load_skill
from paired_canary_bench.transport import complete_chat

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).resolve().parent / "fixtures"


class CoverageGapTests(unittest.TestCase):
    """Cover remaining branches that the primary suites leave thin."""

    def test_approved_requires_agreed_true(self) -> None:
        payload = valid_verdict(agreed=False)
        errors = validate_audit_verdict(payload)
        self.assertTrue(any("requires agreed=true" in item for item in errors))

    def test_schema_helpers(self) -> None:
        self.assertTrue(looks_like_audit_verdict(valid_verdict()))
        self.assertFalse(looks_like_audit_verdict("nope"))
        self.assertEqual(clean_str_list([" a ", "", 3]), ["a"])
        self.assertEqual(clean_str_list("abc"), [])
        self.assertIsNone(extract_structured_verdict_json("   "))
        parsed, errors = parse_audit_verdict(valid_verdict(plain_english_summary="ok"))
        self.assertEqual(errors, [])
        self.assertIsNotNone(parsed)

    def test_invalid_split_and_suite_file(self) -> None:
        with self.assertRaises(ValueError):
            load_bundled_cases("nope")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_text("[]", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_suite_file(path)

    def test_skill_contract_errors(self) -> None:
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            bad = directory / "structured_diff_review.json"
            bad.write_text('{"skill_id": "other", "contract": ["x"]}', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_skill(directory=directory)
            bad.write_text(
                '{"skill_id": "structured_diff_review", "contract": []}', encoding="utf-8"
            )
            with self.assertRaises(ValueError):
                load_skill(directory=directory)

    def test_transport_failure_modes(self) -> None:
        def boom(request: urllib.request.Request, timeout: float) -> tuple[int, str]:
            del request, timeout
            raise TimeoutError(f"slow {synth_api_key()}")

        timed_out = complete_chat(
            endpoint="http://localhost:11434",
            model="synth-model",
            system_instruction="Return JSON.",
            user_prompt="Review.",
            api_key=synth_api_key(),
            http_transport=boom,
            sleep_fn=lambda _delay: None,
        )
        self.assertFalse(timed_out["ok"])
        self.assertNotIn(synth_api_key(), str(timed_out["error"]))

        def not_json(request: urllib.request.Request, timeout: float) -> tuple[int, str]:
            del request, timeout
            return 200, "not-json"

        self.assertEqual(
            complete_chat(
                endpoint="http://localhost:11434/v1",
                model="synth-model",
                system_instruction="Return JSON.",
                user_prompt="Review.",
                http_transport=not_json,
            )["error"],
            "Response body is not JSON",
        )

        def array_json(request: urllib.request.Request, timeout: float) -> tuple[int, str]:
            del request, timeout
            return 200, "[]"

        self.assertEqual(
            complete_chat(
                endpoint="http://localhost:11434/v1",
                model="synth-model",
                system_instruction="Return JSON.",
                user_prompt="Review.",
                http_transport=array_json,
            )["error"],
            "Response JSON must be an object",
        )

        def empty_choices(request: urllib.request.Request, timeout: float) -> tuple[int, str]:
            del request, timeout
            return 200, json.dumps({"choices": [], "usage": "bad"})

        empty = complete_chat(
            endpoint="http://localhost:11434/v1",
            model="synth-model",
            system_instruction="Return JSON.",
            user_prompt="Review.",
            http_transport=empty_choices,
        )
        self.assertTrue(empty["ok"])
        self.assertEqual(empty["output_text"], "")
        self.assertEqual(empty["output_tokens"], 0)

    def test_live_runner_marks_transport_failure(self) -> None:
        def fake_chat(**kwargs: object) -> dict:
            del kwargs
            return {
                "ok": False,
                "output_text": "",
                "latency_ms": 3,
                "input_tokens": 0,
                "output_tokens": 0,
                "error": "endpoint unreachable",
            }

        report = run_live(
            endpoint="http://localhost:11434/v1",
            model="synth-model",
            dataset=FIXTURES / "synth_suite.json",
            chat_fn=fake_chat,
        )
        self.assertEqual(report["metrics"]["verdict_compliance_rate"], 0.0)

    def test_cli_live_and_sync_json(self) -> None:
        def fake_chat(**kwargs: object) -> dict:
            prompt = str(kwargs.get("user_prompt") or "")
            payload = rejected_verdict() if "unsafe()" in prompt else valid_verdict()
            return {
                "ok": True,
                "output_text": json.dumps(payload),
                "latency_ms": 11,
                "input_tokens": 8,
                "output_tokens": 16,
                "error": None,
            }

        stdout = io.StringIO()
        with (
            patch(
                "paired_canary_bench.cli.run_live",
                wraps=lambda **kwargs: run_live(chat_fn=fake_chat, **kwargs),
            ),
            redirect_stdout(stdout),
        ):
            code = main(
                [
                    "--endpoint",
                    "http://localhost:11434/v1",
                    "--model",
                    "synth-model",
                    "--dataset",
                    str(FIXTURES / "synth_suite.json"),
                    "--json",
                ]
            )
        self.assertEqual(code, 0)
        payload = json.loads(stdout.getvalue())
        self.assertEqual(payload["mode"], "live")

        stdout = io.StringIO()
        with redirect_stdout(stdout):
            code = main(["--sync-check", "--json"])
        self.assertEqual(code, 0)
        self.assertTrue(json.loads(stdout.getvalue())["ok"])

    def test_cli_value_error_returns_two(self) -> None:
        code = main(
            [
                "--endpoint",
                "http://localhost:11434/v1",
                "--model",
                "synth-model",
                "--api-key-env",
                "PAIRED_CANARY_MISSING_KEY",
            ]
        )
        self.assertEqual(code, 2)
