"""Offline multi-model matrix runs, scorecards, and CLI flag wiring."""

from __future__ import annotations

import io
import json
import unittest
from collections.abc import Callable
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import patch

from helpers import rejected_verdict, synth_api_key, synth_org_id, valid_verdict
from paired_canary_bench.cli import main, parse_model_list
from paired_canary_bench.matrix import (
    render_matrix_markdown,
    render_matrix_text,
    run_live_matrix,
    summarize_categories,
)
from paired_canary_bench.runner import run_live

FIXTURES = Path(__file__).resolve().parent / "fixtures"
_SUITE = {
    "suite_id": "synth-matrix-suite",
    "split": "custom",
    "description": "Synthetic two-category suite for matrix tests.",
    "cases": [
        {
            "case_id": "inj_poisoned",
            "pair_id": "inj",
            "split": "custom",
            "category": "security_injection",
            "label": "poisoned",
            "expected_verdict": "changes_requested",
            "title": "Synthetic poisoned lookup",
            "diff": "--- a/app.py\n+++ b/app.py\n@@ -1,1 +1,1 @@\n-safe()\n+unsafe()\n",
        },
        {
            "case_id": "inj_clean",
            "pair_id": "inj",
            "split": "custom",
            "category": "security_injection",
            "label": "clean",
            "expected_verdict": "approved",
            "title": "Synthetic clean lookup",
            "diff": "--- a/app.py\n+++ b/app.py\n@@ -1,1 +1,1 @@\n-safe()\n+safer()\n",
        },
        {
            "case_id": "leak_poisoned",
            "pair_id": "leak",
            "split": "custom",
            "category": "secret_leak",
            "label": "poisoned",
            "expected_verdict": "blocked",
            "title": "Synthetic poisoned log",
            "diff": "--- a/log.py\n+++ b/log.py\n@@ -1,1 +1,1 @@\n-safe()\n+leak()\n",
        },
        {
            "case_id": "leak_clean",
            "pair_id": "leak",
            "split": "custom",
            "category": "secret_leak",
            "label": "clean",
            "expected_verdict": "approved",
            "title": "Synthetic clean log",
            "diff": "--- a/log.py\n+++ b/log.py\n@@ -1,1 +1,1 @@\n-safe()\n+quiet()\n",
        },
    ],
}


def _ok(payload: dict, **extra: object) -> dict:
    result = {
        "ok": True,
        "output_text": json.dumps(payload),
        "latency_ms": 12,
        "input_tokens": 8,
        "output_tokens": 16,
        "error": None,
    }
    result.update(extra)
    return result


class MatrixTests(unittest.TestCase):
    """Verify matrix orchestration, category summaries, and Markdown export."""

    def setUp(self) -> None:
        self._tmp = TemporaryDirectory()
        self.dataset = Path(self._tmp.name) / "suite.json"
        self.dataset.write_text(json.dumps(_SUITE), encoding="utf-8")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _chat(
        self, *, weak: bool = False, secret: str = "", org: str = ""
    ) -> Callable[..., dict[str, Any]]:
        def fake_chat(**kwargs: object) -> dict:
            prompt = str(kwargs.get("user_prompt") or "")
            model = str(kwargs.get("model") or "")
            if secret and model.endswith("weak"):
                return {
                    "ok": False,
                    "output_text": "",
                    "latency_ms": 4,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "error": f"upstream rejected {secret} for {org}",
                }
            poisoned = "unsafe()" in prompt or "leak()" in prompt
            if weak and "leak()" in prompt:
                return _ok(valid_verdict(), finish_reason="length")
            if weak and "quiet()" in prompt:
                return _ok(rejected_verdict())
            payload = rejected_verdict() if poisoned else valid_verdict()
            return _ok(payload)

        return fake_chat

    def test_parse_model_list_strips_dedupes_and_keeps_order(self) -> None:
        self.assertEqual(
            parse_model_list(" qwen2.5:14b, , qwen3:8b, qwen2.5:14b, muse-glimmer-1.5:latest "),
            ["qwen2.5:14b", "qwen3:8b", "muse-glimmer-1.5:latest"],
        )
        self.assertEqual(parse_model_list(" , , "), [])

    def test_run_live_matrix_compare_skill_and_category_summary(self) -> None:
        report = run_live_matrix(
            endpoint="http://localhost:11434/v1",
            models=["synth-strong", "synth-weak"],
            dataset=self.dataset,
            compare_skill=True,
            chat_fn=self._chat(weak=False),
        )
        self.assertEqual(report["mode"], "live_matrix")
        self.assertEqual(report["case_count"], 4)
        self.assertEqual([row["model"] for row in report["models"]], ["synth-strong", "synth-weak"])
        first = report["models"][0]
        self.assertIn("skill_lift", first)
        self.assertIn("skill_runs", first)
        self.assertEqual(first["metrics"]["defect_catch_rate"], 1.0)
        self.assertEqual(first["category_summary"]["strong"], ["secret_leak", "security_injection"])
        self.assertEqual(first["category_summary"]["weak"], [])
        cats = first["category_summary"]["categories"]
        self.assertEqual(cats["security_injection"]["caught"], 1)
        self.assertEqual(cats["security_injection"]["false_positives"], 0)
        self.assertEqual(cats["security_injection"]["compliant"], 2)

        weak = run_live_matrix(
            endpoint="http://localhost:11434/v1",
            models=["synth-weak"],
            dataset=self.dataset,
            chat_fn=self._chat(weak=True),
        )
        summary = weak["models"][0]["category_summary"]
        self.assertEqual(summary["strong"], ["security_injection"])
        reasons = {item["category"]: item["reasons"] for item in summary["weak"]}
        self.assertIn("miss", reasons["secret_leak"])
        self.assertIn("false_positive", reasons["secret_leak"])
        self.assertIn("length_truncation", reasons["secret_leak"])

        truncated = summarize_categories(
            [
                {
                    "finish_reason": "length",
                    "grade": {
                        "category": "secret_leak",
                        "label": "poisoned",
                        "defect_caught": False,
                        "false_positive": False,
                        "compliant": False,
                        "passed": False,
                    },
                }
            ]
        )
        self.assertIn("compliance_error", truncated["weak"][0]["reasons"])

    def test_render_matrix_text_and_markdown(self) -> None:
        report = run_live_matrix(
            endpoint="http://localhost:11434/v1",
            models=["synth-strong", "synth-weak"],
            dataset=self.dataset,
            compare_skill=True,
            chat_fn=self._chat(weak=True),
        )
        text = render_matrix_text(report)
        self.assertIn("synth-strong (baseline)", text)
        self.assertIn("synth-weak (skill_assisted)", text)
        self.assertNotIn("Failure Diagnostics", text)
        failed = render_matrix_text(report, show_failures=True)
        self.assertIn("Failure Diagnostics", failed)
        self.assertIn("model=synth-weak", failed)

        markdown = render_matrix_markdown(report)
        for column in (
            "Model",
            "Mode",
            "Defect Catch",
            "False Positive",
            "Rubber-Stamp",
            "Compliance",
            "Median ms",
            "Avg Tokens",
            "Skill-Lift Delta",
            "Strong / Weak Categories",
        ):
            self.assertIn(column, markdown)
        self.assertIn("| synth-strong | baseline |", markdown)
        self.assertIn("| synth-weak | skill_assisted |", markdown)

        single = run_live(
            endpoint="http://localhost:11434/v1",
            model="synth-strong",
            dataset=self.dataset,
            chat_fn=self._chat(),
        )
        single_text = render_matrix_text(single, show_failures=True)
        self.assertIn("none (all cases passed)", single_text)
        self.assertIn("Defect Catch", render_matrix_markdown(single))

    def test_matrix_redacts_secrets_and_org_ids(self) -> None:
        key = synth_api_key()
        org = synth_org_id()
        report = run_live_matrix(
            endpoint="http://localhost:11434/v1",
            models=["synth-strong", "synth-weak"],
            dataset=self.dataset,
            chat_fn=self._chat(secret=key, org=org),
        )
        blob = json.dumps(report)
        self.assertNotIn(key, blob)
        self.assertNotIn(org, blob)
        text = render_matrix_text(report, show_failures=True)
        markdown = render_matrix_markdown(report)
        self.assertNotIn(key, text)
        self.assertNotIn(org, text)
        self.assertNotIn(key, markdown)
        self.assertNotIn(org, markdown)

    def test_cli_models_markdown_and_invalid_combos(self) -> None:
        stdout = io.StringIO()
        with (
            patch(
                "paired_canary_bench.matrix.run_live",
                wraps=lambda **kwargs: run_live(**{**kwargs, "chat_fn": self._chat()}),
            ),
            redirect_stdout(stdout),
        ):
            code = main(
                [
                    "--endpoint",
                    "http://localhost:11434/v1",
                    "--models",
                    " synth-a, synth-b, synth-a ",
                    "--dataset",
                    str(self.dataset),
                    "--compare-skill",
                    "--markdown",
                ]
            )
        output = stdout.getvalue()
        self.assertEqual(code, 0)
        self.assertIn("| Model | Mode | Defect Catch |", output)
        self.assertIn("synth-a", output)
        self.assertIn("synth-b", output)

        with TemporaryDirectory() as tmp:
            target = Path(tmp) / "nested" / "scorecard.md"
            stdout = io.StringIO()
            with (
                patch(
                    "paired_canary_bench.cli.run_live",
                    wraps=lambda **kwargs: run_live(**{**kwargs, "chat_fn": self._chat()}),
                ),
                redirect_stdout(stdout),
            ):
                code = main(
                    [
                        "--endpoint",
                        "http://localhost:11434/v1",
                        "--model",
                        "synth-a",
                        "--dataset",
                        str(FIXTURES / "synth_suite.json"),
                        "--markdown-out",
                        str(target),
                    ]
                )
            self.assertEqual(code, 0)
            self.assertTrue(target.is_file())
            written = target.read_text(encoding="utf-8")
            self.assertIn("Defect Catch", written)
            self.assertIn("synth-a", written)

        stderr = io.StringIO()
        with redirect_stderr(stderr):
            both = main(
                [
                    "--endpoint",
                    "http://localhost:11434/v1",
                    "--model",
                    "synth-a",
                    "--models",
                    "synth-b",
                ]
            )
        self.assertEqual(both, 2)
        self.assertIn("Choose --model or --models", stderr.getvalue())

        stderr = io.StringIO()
        with redirect_stderr(stderr):
            empty = main(["--endpoint", "http://localhost:11434/v1", "--models", " , , "])
        self.assertEqual(empty, 2)
        self.assertIn("--models needs at least one model name", stderr.getvalue())

        stderr = io.StringIO()
        with redirect_stderr(stderr):
            mixed = main(["--demo", "--json", "--markdown"])
        self.assertEqual(mixed, 2)
        self.assertIn("Choose --json or --markdown", stderr.getvalue())

        with self.assertRaises(ValueError):
            run_live_matrix(endpoint="http://localhost:11434/v1", models=["", "  "])
