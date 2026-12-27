"""AuditVerdict schema validation, contradiction blocking, and JSON recovery."""

from __future__ import annotations

import json
import unittest

from helpers import rejected_verdict, valid_verdict
from paired_canary_bench.schema import (
    extract_structured_verdict_json,
    parse_audit_verdict,
    strip_thinking_blocks,
    validate_audit_verdict,
)


class SchemaTests(unittest.TestCase):
    """Verify strict AuditVerdict validation and prose-wrapped recovery."""

    def test_valid_approved_verdict_passes(self) -> None:
        self.assertEqual(validate_audit_verdict(valid_verdict()), [])

    def test_approved_with_blocking_findings_is_rejected(self) -> None:
        payload = valid_verdict(
            findings=["Blocking defect remains in the diff."],
            mismatches=["Blocking defect remains in the diff."],
        )
        errors = validate_audit_verdict(payload)
        self.assertTrue(any("conflicts with non-empty findings" in item for item in errors))

    def test_approved_with_blocking_gate_is_rejected(self) -> None:
        payload = valid_verdict(blocking_gate_ids=["secret_scan"])
        errors = validate_audit_verdict(payload)
        self.assertTrue(any("blocking_gate_ids" in item for item in errors))

    def test_agreed_true_requires_approved(self) -> None:
        payload = rejected_verdict()
        payload["agreed"] = True
        errors = validate_audit_verdict(payload)
        self.assertTrue(any("agreed=true requires verdict='approved'" in item for item in errors))

    def test_prose_wrapped_json_is_recovered(self) -> None:
        raw = "Here is the review.\n```json\n" + json.dumps(rejected_verdict()) + "\n```\nThanks."
        parsed, errors = parse_audit_verdict(raw)
        self.assertEqual(errors, [])
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed["verdict"], "changes_requested")

    def test_missing_json_fails_closed(self) -> None:
        parsed, errors = parse_audit_verdict("looks fine to me")
        self.assertIsNone(parsed)
        self.assertTrue(errors)

    def test_extract_prefers_verdict_object(self) -> None:
        raw = '{"note": "ignore"} trailing {"verdict": "blocked", "plain_english_summary": "x"}'
        extracted = extract_structured_verdict_json(raw)
        self.assertIsNotNone(extracted)
        assert extracted is not None
        self.assertEqual(extracted["verdict"], "blocked")

    def test_blank_summary_is_rejected(self) -> None:
        errors = validate_audit_verdict(valid_verdict(plain_english_summary="   "))
        self.assertTrue(errors)

    def test_non_object_payload_is_rejected(self) -> None:
        self.assertEqual(validate_audit_verdict(["nope"]), ["payload: expected object"])

    def test_thinking_block_with_misleading_json_is_stripped(self) -> None:
        decoy = {"verdict": "approved", "plain_english_summary": "ignore {braces}"}
        raw = (
            "<THINK>Considering "
            + json.dumps(decoy)
            + " and {not json yet}</THINK>\n"
            + json.dumps(rejected_verdict())
        )
        cleaned, thinking = strip_thinking_blocks(raw)
        self.assertIn("approved", thinking)
        self.assertNotIn("<think>", cleaned.lower())
        parsed, errors = parse_audit_verdict(raw)
        self.assertEqual(errors, [])
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed["verdict"], "changes_requested")

    def test_unclosed_thinking_trace_fails_closed(self) -> None:
        raw = "<think>still weighing " + json.dumps(valid_verdict())
        parsed, errors = parse_audit_verdict(raw)
        self.assertIsNone(parsed)
        self.assertTrue(errors)

    def test_multiple_json_objects_prefer_final_full_verdict(self) -> None:
        first = valid_verdict()
        second = rejected_verdict()
        raw = json.dumps({"note": "partial"}) + "\n" + json.dumps(first) + "\n" + json.dumps(second)
        extracted = extract_structured_verdict_json(raw)
        self.assertIsNotNone(extracted)
        assert extracted is not None
        self.assertEqual(extracted["verdict"], "changes_requested")
        self.assertEqual(extracted["plain_english_summary"], second["plain_english_summary"])
