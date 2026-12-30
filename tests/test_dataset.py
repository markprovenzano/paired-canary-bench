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
from paired_canary_bench.paths import mirror_parity_errors
from paired_canary_bench.skills import load_skill, render_skill_contract

FIXTURES = Path(__file__).resolve().parent / "fixtures"
ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "paired_canary_bench"


def _relative_files(root: Path) -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            files[path.relative_to(root).as_posix()] = path.read_bytes()
    return files


class DatasetTests(unittest.TestCase):
    """Verify bundled splits, pair balance, and custom dataset loading."""

    def test_bundled_suites_have_nine_balanced_pairs(self) -> None:
        report = bundled_integrity_report()
        self.assertTrue(report["ok"])
        self.assertEqual(report["case_count"], 18)
        self.assertEqual(report["pair_count"], 9)
        self.assertEqual(report["missing_categories"], [])
        self.assertEqual(report["leakage_errors"], [])

    def test_split_filters(self) -> None:
        self.assertEqual(len(load_bundled_cases("dev")), 10)
        self.assertEqual(len(load_bundled_cases("held_out")), 8)
        self.assertEqual(len(load_bundled_cases("all")), 18)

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

    def test_root_and_package_mirrors_are_byte_identical(self) -> None:
        for folder in ("data", "schemas"):
            root_files = _relative_files(ROOT / folder)
            package_files = _relative_files(PACKAGE / folder)
            self.assertEqual(set(root_files), set(package_files))
            self.assertEqual(root_files, package_files)
        self.assertEqual(mirror_parity_errors(), [])
