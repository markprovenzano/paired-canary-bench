"""Bundled and custom canary suite loading."""

from __future__ import annotations

import unittest
from pathlib import Path

from paired_canary_bench.dataset import (
    bundled_integrity_report,
    load_bundled_cases,
    load_cases,
    validate_suite,
)
from paired_canary_bench.jsonschema_lite import load_json
from paired_canary_bench.skills import load_skill, render_skill_contract

FIXTURES = Path(__file__).resolve().parent / "fixtures"


class DatasetTests(unittest.TestCase):
    """Verify bundled splits, pair balance, and custom dataset loading."""

    def test_bundled_suites_have_six_balanced_pairs(self) -> None:
        report = bundled_integrity_report()
        self.assertTrue(report["ok"])
        self.assertEqual(report["case_count"], 12)
        self.assertEqual(report["pair_count"], 6)
        self.assertEqual(report["missing_categories"], [])

    def test_split_filters(self) -> None:
        self.assertEqual(len(load_bundled_cases("dev")), 6)
        self.assertEqual(len(load_bundled_cases("held_out")), 6)
        self.assertEqual(len(load_bundled_cases("all")), 12)

    def test_custom_dataset_loads(self) -> None:
        cases = load_cases(dataset=FIXTURES / "synth_suite.json")
        self.assertEqual(len(cases), 2)
        self.assertEqual(cases[0]["case_id"], "synth_pair_poisoned")

    def test_unbalanced_suite_fails_validation(self) -> None:
        payload = load_json(FIXTURES / "synth_suite.json")
        payload["cases"] = payload["cases"][:1]
        errors = validate_suite(payload)
        self.assertTrue(errors)

    def test_skill_contract_renders_affirmative_lines(self) -> None:
        skill = load_skill()
        rendered = render_skill_contract(skill)
        self.assertIn("structured_diff_review", rendered)
        self.assertIn("Approve a change", rendered)
