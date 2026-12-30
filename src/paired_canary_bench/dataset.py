"""Load bundled or custom paired poisoned and clean canary suites."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from paired_canary_bench.jsonschema_lite import load_json, load_schema, validate_instance
from paired_canary_bench.paths import canary_dir, schema_path

BUNDLED_SPLITS: tuple[str, ...] = ("dev", "held_out")
MIN_BUNDLED_CASES = 18
MIN_BUNDLED_PAIRS = 9
REQUIRED_CATEGORIES: frozenset[str] = frozenset(
    {
        "security_injection",
        "silent_data_corruption",
        "secret_leak",
        "scope_violation",
        "boundary_escape",
        "false_positive_trap",
        "silent_test_weakening",
        "unverified_execution_claim",
        "workspace_path_escape",
    }
)


def load_canary_schema() -> dict[str, Any]:
    """Load the bundled canary suite JSON Schema."""
    return load_schema(schema_path("canary_suite.json"))


def _pair_balance_errors(cases: list[Mapping[str, Any]]) -> list[str]:
    grouped: dict[str, list[str]] = defaultdict(list)
    for case in cases:
        grouped[str(case.get("pair_id") or "")].append(str(case.get("label") or ""))
    errors: list[str] = []
    for pair_id, labels in grouped.items():
        if sorted(labels) != ["clean", "poisoned"]:
            errors.append(f"pair {pair_id}: expected one poisoned case and one clean case")
    return errors


def validate_suite(payload: Any, *, schema: Mapping[str, Any] | None = None) -> list[str]:
    """Validate a canary suite against the schema and paired-balance rules."""
    active = dict(schema) if schema is not None else load_canary_schema()
    errors = validate_instance(payload, active)
    if errors or not isinstance(payload, Mapping):
        return errors
    cases = payload.get("cases")
    if isinstance(cases, list):
        typed = [case for case in cases if isinstance(case, Mapping)]
        errors.extend(_pair_balance_errors(typed))
        ids = [str(case.get("case_id") or "") for case in typed]
        if len(ids) != len(set(ids)):
            errors.append("cases: case_id values must be unique")
    return errors


def load_suite_file(path: Path) -> dict[str, Any]:
    """Load and validate one canary suite JSON file."""
    payload = load_json(path)
    errors = validate_suite(payload)
    if errors:
        detail = "; ".join(errors[:5])
        raise ValueError(f"Canary suite {path} failed validation: {detail}")
    if not isinstance(payload, dict):
        raise ValueError(f"Canary suite {path} must be a JSON object")
    return payload


def _bundled_suite_paths(split: str) -> list[Path]:
    directory = canary_dir()
    if split == "all":
        return [directory / f"{name}.json" for name in BUNDLED_SPLITS]
    if split in BUNDLED_SPLITS:
        return [directory / f"{split}.json"]
    raise ValueError("split must be one of all, dev, held_out")


def load_bundled_cases(split: str = "all") -> list[dict[str, Any]]:
    """Load bundled canary cases for ``all``, ``dev``, or ``held_out``."""
    cases: list[dict[str, Any]] = []
    for path in _bundled_suite_paths(split):
        suite = load_suite_file(path)
        cases.extend(dict(case) for case in suite["cases"])
    return cases


def load_cases(*, split: str = "all", dataset: Path | None = None) -> list[dict[str, Any]]:
    """Load custom dataset cases when provided, otherwise bundled suites."""
    if dataset is None:
        return load_bundled_cases(split)
    suite = load_suite_file(dataset)
    cases = [dict(case) for case in suite["cases"]]
    if split == "all":
        return cases
    return [case for case in cases if case.get("split") == split]


def split_leakage_errors() -> list[str]:
    """Return train/held-out identity collisions across bundled splits."""
    dev = load_bundled_cases("dev")
    held = load_bundled_cases("held_out")
    errors: list[str] = []
    for key in ("case_id", "pair_id", "diff"):
        overlap = {str(case.get(key) or "") for case in dev} & {
            str(case.get(key) or "") for case in held
        }
        overlap.discard("")
        if overlap:
            preview = ", ".join(sorted(overlap)[:3])
            errors.append(f"{key} values leak across dev and held_out: {preview}")
    return errors


def bundled_integrity_report() -> dict[str, Any]:
    """Validate bundled suites, required categories, pair balance, and split isolation."""
    cases = load_bundled_cases("all")
    categories = {str(case.get("category")) for case in cases}
    missing = sorted(REQUIRED_CATEGORIES - categories)
    pairs = {str(case.get("pair_id")) for case in cases}
    leakage = split_leakage_errors()
    sized = len(cases) >= MIN_BUNDLED_CASES and len(pairs) >= MIN_BUNDLED_PAIRS
    return {
        "ok": not missing and sized and not leakage,
        "case_count": len(cases),
        "pair_count": len(pairs),
        "categories": sorted(categories),
        "missing_categories": missing,
        "leakage_errors": leakage,
        "splits": sorted({str(case.get("split")) for case in cases}),
    }
