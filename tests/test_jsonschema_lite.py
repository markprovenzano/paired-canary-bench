"""Focused JSON Schema subset checks."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from paired_canary_bench.jsonschema_lite import load_json, load_schema, validate_instance


class JsonSchemaLiteTests(unittest.TestCase):
    """Verify type, enum, bounds, and additional-property checks."""

    def test_additional_properties_are_rejected(self) -> None:
        schema = {
            "type": "object",
            "additionalProperties": False,
            "required": ["name"],
            "properties": {"name": {"type": "string", "minLength": 1}},
        }
        errors = validate_instance({"name": "ok", "extra": 1}, schema)
        self.assertTrue(any("unexpected key extra" in item for item in errors))

    def test_numeric_bounds_and_array_items(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                "tags": {"type": "array", "minItems": 1, "items": {"type": "string"}},
            },
        }
        errors = validate_instance({"confidence": 1.5, "tags": []}, schema)
        self.assertTrue(any("above maximum" in item for item in errors))
        self.assertTrue(any("minItems" in item for item in errors))

    def test_load_schema_rejects_non_object(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_text("[1, 2]", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_schema(path)
            self.assertEqual(load_json(path), [1, 2])
