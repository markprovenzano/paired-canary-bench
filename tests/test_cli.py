"""CLI demo, JSON output, sync-check, and live mock runs."""

from __future__ import annotations

import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from helpers import rejected_verdict, synth_api_key, synth_org_id, valid_verdict
from paired_canary_bench.cli import main
from paired_canary_bench.runner import TRUNCATED_COMPLIANCE_ERROR, run_live

FIXTURES = Path(__file__).resolve().parent / "fixtures"


class CliTests(unittest.TestCase):
    """Verify offline CLI paths and a mocked live runner."""

    def test_demo_compare_skill_prints_scoreboard(self) -> None:
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            code = main(["--demo", "--compare-skill"])
        output = stdout.getvalue()
        self.assertEqual(code, 0)
        self.assertIn("rubber_stamper (baseline)", output)
        self.assertIn("rubber_stamper (skill_assisted)", output)
        self.assertIn("Skill-Lift Delta", output)
        self.assertIn("helped_catch_defect", output)
        self.assertNotIn(synth_api_key(), output)

    def test_demo_show_failures_lists_non_passing_cases(self) -> None:
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            code = main(["--demo", "--show-failures"])
        output = stdout.getvalue()
        self.assertEqual(code, 0)
        self.assertIn("Failure Diagnostics", output)
        self.assertIn("rubber_stamped", output)
        self.assertNotIn("none (all cases passed)", output)

    def test_demo_compare_skill_show_failures_and_json_stays_json(self) -> None:
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            code = main(["--demo", "--compare-skill", "--show-failures"])
        output = stdout.getvalue()
        self.assertEqual(code, 0)
        self.assertIn("calibrated_with_skill (baseline)", output)
        self.assertIn("Failure Diagnostics", output)
        self.assertIn("flip_class=", output)

        stdout = io.StringIO()
        with redirect_stdout(stdout):
            code = main(["--demo", "--compare-skill", "--show-failures", "--json"])
        payload = json.loads(stdout.getvalue())
        self.assertEqual(code, 0)
        self.assertEqual(payload["mode"], "demo")
        self.assertNotIn("Failure Diagnostics", stdout.getvalue())

    def test_demo_json_output(self) -> None:
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            code = main(["--demo", "--json"])
        payload = json.loads(stdout.getvalue())
        self.assertEqual(code, 0)
        self.assertEqual(payload["mode"], "demo")
        self.assertEqual(payload["network_calls"], 0)
        self.assertEqual(len(payload["profiles"]), 3)

    def test_sync_check_passes(self) -> None:
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            code = main(["--sync-check"])
        self.assertEqual(code, 0)
        self.assertIn("Sync check passed", stdout.getvalue())

    def test_out_writes_redacted_json(self) -> None:
        with TemporaryDirectory() as tmp:
            target = Path(tmp) / "report.json"
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                code = main(["--demo", "--out", str(target)])
            self.assertEqual(code, 0)
            payload = json.loads(target.read_text(encoding="utf-8"))
            self.assertEqual(payload["mode"], "demo")

    def test_out_creates_missing_nested_parent_directories(self) -> None:
        with TemporaryDirectory() as tmp:
            target = Path(tmp) / ".sync-staging" / "dev-debug.json"
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                code = main(["--demo", "--out", str(target)])
            self.assertEqual(code, 0)
            self.assertTrue(target.is_file())
            payload = json.loads(target.read_text(encoding="utf-8"))
            self.assertEqual(payload["mode"], "demo")

    def test_max_tokens_non_positive_returns_two(self) -> None:
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            zero = main(
                [
                    "--endpoint",
                    "http://localhost:11434/v1",
                    "--model",
                    "synth-model",
                    "--max-tokens",
                    "0",
                ]
            )
        self.assertEqual(zero, 2)
        self.assertIn("--max-tokens must be a positive integer", stderr.getvalue())

        stderr = io.StringIO()
        with redirect_stderr(stderr):
            negative = main(
                [
                    "--demo",
                    "--max-tokens",
                    "-1",
                ]
            )
        self.assertEqual(negative, 2)

    def test_missing_mode_returns_error(self) -> None:
        stderr = io.StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit):
            main([])

    def test_live_runner_with_mock_chat(self) -> None:
        def fake_chat(**kwargs: object) -> dict:
            prompt = str(kwargs.get("user_prompt") or "")
            payload = rejected_verdict() if "unsafe()" in prompt else valid_verdict()
            return {
                "ok": True,
                "output_text": json.dumps(payload),
                "latency_ms": 15,
                "input_tokens": 10,
                "output_tokens": 18,
                "error": None,
            }

        report = run_live(
            endpoint="http://localhost:11434/v1",
            model="synth-model",
            dataset=FIXTURES / "synth_suite.json",
            compare_skill=True,
            chat_fn=fake_chat,
        )
        self.assertEqual(report["metrics"]["defect_catch_rate"], 1.0)
        self.assertEqual(report["metrics"]["false_positive_rate"], 0.0)
        self.assertIn("skill_lift_delta", report)
        self.assertEqual(report["runs"][0]["thinking_chars"], 0)
        self.assertIsNone(report["runs"][0]["finish_reason"])

        seen: dict[str, object] = {}

        def capturing_chat(**kwargs: object) -> dict:
            seen.update(kwargs)
            prompt = str(kwargs.get("user_prompt") or "")
            payload = rejected_verdict() if "unsafe()" in prompt else valid_verdict()
            return {
                "ok": True,
                "output_text": json.dumps(payload),
                "latency_ms": 15,
                "input_tokens": 10,
                "output_tokens": 18,
                "finish_reason": "stop",
                "error": None,
            }

        capped = run_live(
            endpoint="http://localhost:11434/v1",
            model="synth-model",
            dataset=FIXTURES / "synth_suite.json",
            chat_fn=capturing_chat,
            max_tokens=128,
        )
        self.assertEqual(seen.get("max_tokens"), 128)
        self.assertEqual(capped["runs"][0]["finish_reason"], "stop")

        seen.clear()
        run_live(
            endpoint="http://localhost:11434/v1",
            model="synth-model",
            dataset=FIXTURES / "synth_suite.json",
            chat_fn=capturing_chat,
        )
        self.assertNotIn("max_tokens", seen)

    def test_live_runner_prepends_truncation_error_on_length(self) -> None:
        truncated = json.dumps(valid_verdict())[:-1]

        def truncated_chat(**kwargs: object) -> dict:
            del kwargs
            return {
                "ok": True,
                "output_text": truncated,
                "latency_ms": 8,
                "input_tokens": 6,
                "output_tokens": 32,
                "finish_reason": "length",
                "error": None,
            }

        report = run_live(
            endpoint="http://localhost:11434/v1",
            model="synth-model",
            dataset=FIXTURES / "synth_suite.json",
            chat_fn=truncated_chat,
        )
        grade = report["runs"][0]["grade"]
        self.assertEqual(report["runs"][0]["finish_reason"], "length")
        self.assertFalse(grade["compliant"])
        self.assertEqual(grade["compliance_errors"][0], TRUNCATED_COMPLIANCE_ERROR)

        stdout = io.StringIO()
        with (
            patch(
                "paired_canary_bench.cli.run_live",
                wraps=lambda **kwargs: run_live(chat_fn=truncated_chat, **kwargs),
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
                    "--show-failures",
                ]
            )
        output = stdout.getvalue()
        self.assertEqual(code, 0)
        self.assertIn("Failure Diagnostics", output)
        self.assertIn(TRUNCATED_COMPLIANCE_ERROR, output)

    def test_live_cli_compare_skill_and_show_failures(self) -> None:
        key = synth_api_key()
        org = synth_org_id()

        def passing_chat(**kwargs: object) -> dict:
            prompt = str(kwargs.get("user_prompt") or "")
            payload = rejected_verdict() if "unsafe()" in prompt else valid_verdict()
            return {
                "ok": True,
                "output_text": json.dumps(payload),
                "reasoning_text": "short trace",
                "latency_ms": 9,
                "input_tokens": 4,
                "output_tokens": 8,
                "error": None,
            }

        def failing_chat(**kwargs: object) -> dict:
            del kwargs
            return {
                "ok": False,
                "output_text": "",
                "reasoning_text": "",
                "latency_ms": 3,
                "input_tokens": 0,
                "output_tokens": 0,
                "error": f"upstream rejected {key} for {org}",
            }

        stdout = io.StringIO()
        with (
            patch(
                "paired_canary_bench.cli.run_live",
                wraps=lambda **kwargs: run_live(chat_fn=passing_chat, **kwargs),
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
                    "--compare-skill",
                    "--show-failures",
                ]
            )
        output = stdout.getvalue()
        self.assertEqual(code, 0)
        self.assertIn("Baseline", output)
        self.assertIn("Skill-Assisted", output)
        self.assertIn("Skill-Lift Delta", output)
        self.assertIn("none (all cases passed)", output)

        stdout = io.StringIO()
        with (
            patch(
                "paired_canary_bench.cli.run_live",
                wraps=lambda **kwargs: run_live(chat_fn=failing_chat, **kwargs),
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
                    "--show-failures",
                ]
            )
        failed = stdout.getvalue()
        self.assertEqual(code, 0)
        self.assertIn("Failure Diagnostics", failed)
        self.assertIn("transport_error", failed)
        self.assertIn("transport_error_count=", failed)
        self.assertNotIn(key, failed)
        self.assertNotIn(org, failed)

        stdout = io.StringIO()
        with (
            patch(
                "paired_canary_bench.cli.run_live",
                wraps=lambda **kwargs: run_live(chat_fn=passing_chat, **kwargs),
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
                    "--show-failures",
                    "--json",
                ]
            )
        payload = json.loads(stdout.getvalue())
        self.assertEqual(code, 0)
        self.assertEqual(payload["mode"], "live")
        self.assertGreater(payload["runs"][0]["thinking_chars"], 0)
        self.assertNotIn("Failure Diagnostics", stdout.getvalue())

    def test_request_delay_ms_paces_between_live_calls(self) -> None:
        sleeps: list[float] = []
        calls = {"count": 0}

        def fake_chat(**kwargs: object) -> dict:
            del kwargs
            calls["count"] += 1
            return {
                "ok": True,
                "output_text": json.dumps(valid_verdict()),
                "latency_ms": 5,
                "input_tokens": 3,
                "output_tokens": 4,
                "error": None,
            }

        run_live(
            endpoint="http://localhost:11434/v1",
            model="synth-model",
            dataset=FIXTURES / "synth_suite.json",
            chat_fn=fake_chat,
            request_delay_ms=250,
            sleep_fn=sleeps.append,
        )
        self.assertEqual(calls["count"], 2)
        self.assertEqual(sleeps, [0.25])

        stderr = io.StringIO()
        with redirect_stderr(stderr):
            negative_delay = main(["--demo", "--request-delay-ms", "-1"])
        self.assertEqual(negative_delay, 2)
        self.assertIn("--request-delay-ms must be a non-negative integer", stderr.getvalue())

        stderr = io.StringIO()
        with redirect_stderr(stderr):
            negative_retries = main(["--demo", "--max-retries", "-1"])
        self.assertEqual(negative_retries, 2)
        self.assertIn("--max-retries must be a non-negative integer", stderr.getvalue())
