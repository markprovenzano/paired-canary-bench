"""CLI demo, JSON output, sync-check, and live mock runs."""

from __future__ import annotations

import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

from helpers import rejected_verdict, synth_api_key, valid_verdict
from paired_canary_bench.cli import main
from paired_canary_bench.runner import run_live

FIXTURES = Path(__file__).resolve().parent / "fixtures"


class CliTests(unittest.TestCase):
    """Verify offline CLI paths and a mocked live runner."""

    def test_demo_compare_skill_prints_scoreboard(self) -> None:
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            code = main(["--demo", "--compare-skill"])
        output = stdout.getvalue()
        self.assertEqual(code, 0)
        self.assertIn("rubber_stamper", output)
        self.assertIn("Skill-Lift Delta", output)
        self.assertIn("helped_catch_defect", output)
        self.assertNotIn(synth_api_key(), output)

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
