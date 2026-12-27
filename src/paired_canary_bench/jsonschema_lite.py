"""Minimal Draft 2020-12 JSON Schema checks used by bundled suite and verdict files."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any


def load_json(path: Path) -> Any:
    """Load a UTF-8 JSON document from disk."""
    return json.loads(path.read_text(encoding="utf-8"))


def load_schema(path: Path) -> dict[str, Any]:
    """Load a JSON Schema object from disk."""
    data = load_json(path)
    if not isinstance(data, dict):
        raise ValueError(f"Schema at {path} must be a JSON object")
    return data


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _type_ok(value: Any, expected: str) -> bool:
    checks = {
        "object": isinstance(value, dict),
        "array": isinstance(value, list),
        "string": isinstance(value, str),
        "boolean": isinstance(value, bool),
        "number": _is_number(value),
        "integer": isinstance(value, int) and not isinstance(value, bool),
        "null": value is None,
    }
    return checks.get(expected, True)


def _check_type(path: str, value: Any, expected: Any) -> list[str]:
    if isinstance(expected, str) and not _type_ok(value, expected):
        return [f"{path}: expected {expected}"]
    if isinstance(expected, list) and not any(
        isinstance(item, str) and _type_ok(value, item) for item in expected
    ):
        return [f"{path}: expected one of {expected}"]
    return []


def _check_string(path: str, value: Any, schema: Mapping[str, Any]) -> list[str]:
    if not isinstance(value, str):
        return []
    errors: list[str] = []
    minimum = schema.get("minLength")
    if isinstance(minimum, int) and len(value) < minimum:
        errors.append(f"{path}: shorter than minLength {minimum}")
    if value and not value.strip() and schema.get("minLength", 0) >= 1:
        errors.append(f"{path}: blank whitespace text")
    enum = schema.get("enum")
    if isinstance(enum, list) and value not in enum:
        errors.append(f"{path}: value is outside the allowed enum")
    return errors


def _check_number(path: str, value: Any, schema: Mapping[str, Any]) -> list[str]:
    if not _is_number(value):
        return []
    errors: list[str] = []
    minimum = schema.get("minimum")
    maximum = schema.get("maximum")
    if _is_number(minimum) and value < minimum:
        errors.append(f"{path}: value below minimum {minimum}")
    if _is_number(maximum) and value > maximum:
        errors.append(f"{path}: value above maximum {maximum}")
    return errors


def _check_array(path: str, value: Any, schema: Mapping[str, Any]) -> list[str]:
    if not isinstance(value, list):
        return []
    errors: list[str] = []
    minimum = schema.get("minItems")
    if isinstance(minimum, int) and len(value) < minimum:
        errors.append(f"{path}: fewer than minItems {minimum}")
    item_schema = schema.get("items")
    if isinstance(item_schema, Mapping):
        for index, item in enumerate(value):
            errors.extend(validate_instance(item, item_schema, f"{path}[{index}]"))
    return errors


def _check_object(path: str, value: Any, schema: Mapping[str, Any]) -> list[str]:
    if not isinstance(value, dict):
        return []
    errors: list[str] = []
    required = schema.get("required")
    if isinstance(required, list):
        errors.extend(f"{path}: missing required key {key}" for key in required if key not in value)
    properties = schema.get("properties")
    known = set(properties) if isinstance(properties, Mapping) else set()
    if schema.get("additionalProperties") is False:
        errors.extend(f"{path}: unexpected key {key}" for key in value if key not in known)
    if isinstance(properties, Mapping):
        for key, prop_schema in properties.items():
            if key in value and isinstance(prop_schema, Mapping):
                errors.extend(validate_instance(value[key], prop_schema, f"{path}.{key}"))
    return errors


def validate_instance(instance: Any, schema: Mapping[str, Any], path: str = "$") -> list[str]:
    """Validate ``instance`` against a focused Draft 2020-12 schema subset."""
    errors = _check_type(path, instance, schema.get("type"))
    if errors:
        return errors
    errors.extend(_check_string(path, instance, schema))
    errors.extend(_check_number(path, instance, schema))
    errors.extend(_check_array(path, instance, schema))
    errors.extend(_check_object(path, instance, schema))
    enum = schema.get("enum")
    if isinstance(enum, list) and instance not in enum and not isinstance(instance, str):
        errors.append(f"{path}: value is outside the allowed enum")
    return errors
