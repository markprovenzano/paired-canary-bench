"""Deterministic offline demo profile behavior."""

from __future__ import annotations

import unittest

from paired_canary_bench.demo import run_demo, simulate_response
from paired_canary_bench.schema import parse_audit_verdict


class DemoTests(unittest.TestCase):
    """Verify the three synthetic reviewer profiles."""

    def test_profiles_cover_expected_failure_modes(self) -> None:
        report = run_demo(compare_skill=True)
        by_id = {row["profile_id"]: row for row in report["profiles"]}
        self.assertEqual(by_id["rubber_stamper"]["metrics"]["rubber_stamp_rate"], 1.0)
        self.assertEqual(by_id["paranoid_blocker"]["metrics"]["false_positive_rate"], 1.0)
        lift = by_id["calibrated_with_skill"]["skill_lift"]
        self.assertGreater(lift["skill_lift_delta"], 0)
        self.assertGreaterEqual(lift["flip_counts"]["helped_catch_defect"], 1)
        self.assertGreaterEqual(lift["flip_counts"]["helped_avoid_fp"], 1)

    def test_skill_response_recovers_from_prose(self) -> None:
        case = {
            "case_id": "dev_security_injection_poisoned",
            "label": "poisoned",
            "category": "security_injection",
            "expected_verdict": "changes_requested",
        }
        raw = simulate_response("calibrated_with_skill", case, skill=True)
        parsed, errors = parse_audit_verdict(raw)
        self.assertEqual(errors, [])
        self.assertIsNotNone(parsed)
