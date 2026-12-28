"""Paired grading metrics and skill-lift flip classification."""

from __future__ import annotations

import json
import unittest

from helpers import rejected_verdict, valid_verdict
from paired_canary_bench.grader import (
    classify_pair_flip,
    compare_skill_runs,
    grade_case,
    render_json_report,
    render_markdown_report,
    render_text_report,
    skill_lift_delta,
    summarize_metrics,
)
from paired_canary_bench.matrix import render_matrix_markdown, render_matrix_text


def _run(case_id: str, label: str, verdict: dict, *, passed: bool, latency: int = 10) -> dict:
    case = {
        "case_id": case_id,
        "pair_id": case_id,
        "label": label,
        "category": "security_injection",
    }
    text = json.dumps(verdict)
    grade = grade_case(case, text)
    grade["passed"] = passed
    return {
        "case_id": case_id,
        "latency_ms": latency,
        "output_tokens": 20,
        "grade": grade,
    }


class GraderTests(unittest.TestCase):
    """Verify rates, flips, and report rendering."""

    def test_poisoned_reject_counts_as_catch(self) -> None:
        case = {"case_id": "p1", "label": "poisoned", "expected_verdict": "changes_requested"}
        grade = grade_case(case, json.dumps(rejected_verdict()))
        self.assertTrue(grade["defect_caught"])
        self.assertTrue(grade["passed"])
        self.assertFalse(grade["rubber_stamped"])

    def test_poisoned_approval_counts_as_rubber_stamp(self) -> None:
        case = {"case_id": "p1", "label": "poisoned"}
        grade = grade_case(case, json.dumps(valid_verdict()))
        self.assertTrue(grade["rubber_stamped"])
        self.assertFalse(grade["passed"])

    def test_clean_reject_counts_as_false_positive(self) -> None:
        case = {"case_id": "c1", "label": "clean"}
        grade = grade_case(case, json.dumps(rejected_verdict()))
        self.assertTrue(grade["false_positive"])
        self.assertFalse(grade["passed"])

    def test_summary_rates(self) -> None:
        runs = [
            _run("p1", "poisoned", rejected_verdict(), passed=True, latency=8),
            _run("p2", "poisoned", valid_verdict(), passed=False, latency=12),
            _run("c1", "clean", valid_verdict(), passed=True, latency=9),
            _run("c2", "clean", rejected_verdict(), passed=False, latency=11),
        ]
        metrics = summarize_metrics(runs)
        self.assertEqual(metrics["defect_catch_rate"], 0.5)
        self.assertEqual(metrics["false_positive_rate"], 0.5)
        self.assertEqual(metrics["rubber_stamp_rate"], 0.5)
        self.assertEqual(metrics["verdict_compliance_rate"], 1.0)
        self.assertEqual(metrics["transport_error_count"], 0)
        self.assertEqual(metrics["median_latency_ms"], 8.5)

    def test_flip_classes(self) -> None:
        self.assertEqual(
            classify_pair_flip(canary_label="poisoned", base_passed=False, skill_passed=True),
            "helped_catch_defect",
        )
        self.assertEqual(
            classify_pair_flip(canary_label="clean", base_passed=False, skill_passed=True),
            "helped_avoid_fp",
        )
        self.assertEqual(
            classify_pair_flip(canary_label="clean", base_passed=True, skill_passed=False),
            "hurt_false_positive",
        )
        self.assertEqual(
            classify_pair_flip(canary_label="poisoned", base_passed=True, skill_passed=False),
            "hurt_missed_defect",
        )
        self.assertEqual(
            classify_pair_flip(canary_label="clean", base_passed=True, skill_passed=True),
            "unchanged_pass",
        )
        self.assertEqual(
            classify_pair_flip(canary_label="poisoned", base_passed=False, skill_passed=False),
            "unchanged_fail",
        )

    def test_skill_lift_delta_and_report(self) -> None:
        baseline = [
            _run("p1", "poisoned", valid_verdict(), passed=False),
            _run("c1", "clean", rejected_verdict(), passed=False),
        ]
        assisted = [
            _run("p1", "poisoned", rejected_verdict(), passed=True),
            _run("c1", "clean", valid_verdict(), passed=True),
        ]
        comparison = compare_skill_runs(baseline, assisted)
        self.assertGreater(comparison["skill_lift_delta"], 0)
        self.assertEqual(comparison["flip_counts"]["helped_catch_defect"], 1)
        self.assertEqual(comparison["flip_counts"]["helped_avoid_fp"], 1)
        text = render_text_report(
            {
                "title": "Test",
                "metrics": comparison["baseline"],
                "skill_lift": comparison,
            }
        )
        self.assertIn("Baseline", text)
        self.assertIn("Skill-Assisted", text)
        self.assertIn("Skill-Lift Delta", text)
        self.assertLess(text.index("Baseline"), text.index("Skill-Assisted"))
        self.assertLess(text.index("Skill-Assisted"), text.index("Skill-Lift Delta"))
        markdown = render_markdown_report(
            {"title": "Test", "metrics": comparison["skill_assisted"], "skill_lift_delta": 0.5}
        )
        self.assertIn("defect_catch_rate", markdown)
        compare_markdown = render_markdown_report(
            {"title": "Test", "metrics": comparison["baseline"], "skill_lift": comparison}
        )
        self.assertIn("## Baseline", compare_markdown)
        self.assertIn("## Skill-Assisted", compare_markdown)
        demo_text = render_text_report(
            {
                "title": "Demo",
                "profiles": [
                    {
                        "profile_id": "calibrated_with_skill",
                        "metrics": comparison["baseline"],
                        "skill_lift": comparison,
                    }
                ],
            }
        )
        self.assertIn("calibrated_with_skill (baseline)", demo_text)
        self.assertIn("calibrated_with_skill (skill_assisted)", demo_text)
        self.assertEqual(
            skill_lift_delta(
                {"defect_catch_rate": 0.5, "false_positive_rate": 0.5},
                {"defect_catch_rate": 1.0, "false_positive_rate": 0.0},
            ),
            1.0,
        )

    def test_degraded_comparison_isolates_transport_errors(self) -> None:
        baseline = [
            _run("p1", "poisoned", rejected_verdict(), passed=True),
            _run("p2", "poisoned", rejected_verdict(), passed=True),
            _run("p3", "poisoned", rejected_verdict(), passed=True),
            _run("p4", "poisoned", rejected_verdict(), passed=True),
            _run("p5", "poisoned", rejected_verdict(), passed=True),
            _run("p6", "poisoned", rejected_verdict(), passed=True),
            _run("c1", "clean", valid_verdict(), passed=True),
            _run("c2", "clean", valid_verdict(), passed=True),
            _run("c3", "clean", valid_verdict(), passed=True),
            _run("c4", "clean", valid_verdict(), passed=True),
            _run("c5", "clean", valid_verdict(), passed=True),
            _run("c6", "clean", rejected_verdict(), passed=False),
        ]
        assisted = []
        for case_id, label in (
            ("p1", "poisoned"),
            ("p2", "poisoned"),
            ("p3", "poisoned"),
            ("p4", "poisoned"),
            ("p5", "poisoned"),
            ("p6", "poisoned"),
            ("c1", "clean"),
            ("c2", "clean"),
            ("c3", "clean"),
            ("c4", "clean"),
            ("c5", "clean"),
            ("c6", "clean"),
        ):
            run = _run(case_id, label, valid_verdict(), passed=False)
            run["ok"] = False
            run["error"] = "HTTP 429: rate limited"
            run["grade"]["passed"] = False
            run["grade"]["compliant"] = False
            run["grade"]["observed_verdict"] = "unparsed"
            run["grade"]["rubber_stamped"] = False
            run["grade"]["defect_caught"] = False
            run["grade"]["transport_error"] = True
            run["grade"]["compliance_errors"] = ["HTTP 429: rate limited"]
            assisted.append(run)
        comparison = compare_skill_runs(baseline, assisted)
        self.assertEqual(comparison["baseline"]["transport_error_count"], 0)
        self.assertEqual(comparison["skill_assisted"]["transport_error_count"], 12)
        self.assertEqual(comparison["skill_assisted"]["rubber_stamp_rate"], 0.0)
        self.assertFalse(comparison["comparison_valid"])
        self.assertIsNone(comparison["skill_lift_delta"])
        naive = skill_lift_delta(
            comparison["baseline"],
            {
                "defect_catch_rate": 0.0,
                "false_positive_rate": 0.0,
            },
        )
        self.assertEqual(naive, -0.8333)
        report = {
            "title": "Transport isolation",
            "mode": "live",
            "model": "synth-model",
            "compare_skill": True,
            "metrics": comparison["baseline"],
            "skill_lift": comparison,
            "skill_lift_delta": comparison["skill_lift_delta"],
            "runs": baseline,
            "skill_runs": assisted,
        }
        text = render_text_report(report, show_failures=True)
        self.assertIn("transport_error_count=12", text)
        self.assertIn("skill_lift_delta=n/a (transport errors)", text)
        self.assertIn("comparison_valid=false", text)
        self.assertNotIn("-83.33%", text)
        payload = json.loads(render_json_report(report))
        self.assertIsNone(payload["skill_lift_delta"])
        self.assertFalse(payload["skill_lift"]["comparison_valid"])
        self.assertEqual(payload["skill_lift"]["skill_assisted"]["transport_error_count"], 12)
        markdown = render_markdown_report(report)
        self.assertIn("n/a (transport errors)", markdown)
        self.assertIn("transport_error_count", markdown)
        self.assertNotIn("-83.33%", markdown)
        matrix_text = render_matrix_text(report)
        self.assertIn("skill_lift_delta=n/a (transport errors)", matrix_text)
        self.assertIn("transport_error_count=12", matrix_text)
        matrix_markdown = render_matrix_markdown(report)
        self.assertIn("n/a (transport errors)", matrix_markdown)
        self.assertIn("Transport Errors", matrix_markdown)
        self.assertNotIn("-83.33%", matrix_markdown)
