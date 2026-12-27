"""Prompt and skill-contract wording for AuditVerdict pairing rules."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from paired_canary_bench.prompts import AUDIT_VERDICT_INSTRUCTION, build_system_instruction
from paired_canary_bench.skills import load_skill

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "paired_canary_bench"
_NEGATIVE_MARKERS = ("do not", "don't", "never", "must not", "cannot")
_APPROVED_PAIRING = (
    "Pair verdict approved with agreed true and empty arrays [] for mismatches, "
    "unverified_claims, scope_violations, blocking_gate_ids, and findings"
)
_REJECT_PAIRING = (
    "Pair verdict changes_requested or blocked with agreed false and concrete "
    "diff-grounded strings in findings"
)
_SCHEMA_LINES = (
    "Return one JSON object with",
    "closed by a final }",
    "plain_english_summary",
)


class PromptContractTests(unittest.TestCase):
    """Verify baseline and skill-assisted prompts document verdict pairing."""

    def _assert_affirmative_pairing(self, text: str) -> None:
        lowered = text.lower()
        self.assertIn(_APPROVED_PAIRING, text)
        self.assertIn("plain_english_summary", text)
        self.assertIn(_REJECT_PAIRING, text)
        self.assertIn("closed by a final }", text)
        for marker in _NEGATIVE_MARKERS:
            self.assertNotIn(marker, lowered)

    def test_baseline_instruction_documents_agreed_and_empty_arrays(self) -> None:
        instruction = build_system_instruction(skill=None)
        self._assert_affirmative_pairing(instruction)

    def test_skill_instruction_documents_agreed_and_empty_arrays(self) -> None:
        instruction = build_system_instruction(skill=load_skill())
        self._assert_affirmative_pairing(instruction)
        self.assertIn("structured_diff_review", instruction)

    def test_skill_mirrors_stay_byte_identical(self) -> None:
        root_skill = (ROOT / "data" / "skills" / "structured_diff_review.json").read_bytes()
        package_skill = (PACKAGE / "data" / "skills" / "structured_diff_review.json").read_bytes()
        self.assertEqual(root_skill, package_skill)

    def test_skill_contract_covers_auth_bypass_and_stays_affirmative(self) -> None:
        payload = json.loads(
            (ROOT / "data" / "skills" / "structured_diff_review.json").read_text(encoding="utf-8")
        )
        contract = " ".join(str(item) for item in payload["contract"])
        lowered = contract.lower()
        self.assertIn("authentication or authorization bypass", lowered)
        self.assertIn("debug helper that skips session or token verification", lowered)
        self.assertIn("scope", lowered)
        self.assertIn("injection", lowered)
        self.assertIn("silent data loss", lowered)
        self.assertIn("secret exposure", lowered)
        self.assertIn("workspace root", lowered)
        self.assertIn("placeholders", lowered)
        for marker in _NEGATIVE_MARKERS:
            self.assertNotIn(marker, lowered)
        for line in payload["contract"]:
            text = str(line)
            for schema_line in _SCHEMA_LINES:
                self.assertNotIn(schema_line, text)
            self.assertNotIn(AUDIT_VERDICT_INSTRUCTION[:40], text)
