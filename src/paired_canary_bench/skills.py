"""Load bundled affirmative review skill contracts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from paired_canary_bench.jsonschema_lite import load_json
from paired_canary_bench.paths import skill_dir

DEFAULT_SKILL_ID = "structured_diff_review"
SECOND_SKILL_ID = "claim_and_boundary_verification"


def list_bundled_skill_ids(*, directory: Path | None = None) -> list[str]:
    """Return bundled skill identifiers in stable filename order."""
    root = directory or skill_dir()
    return sorted(path.stem for path in root.glob("*.json") if path.is_file())


def load_skill(
    skill_id: str = DEFAULT_SKILL_ID, *, directory: Path | None = None
) -> dict[str, Any]:
    """Load one bundled skill contract by identifier."""
    path = (directory or skill_dir()) / f"{skill_id}.json"
    if not path.is_file():
        known = ", ".join(list_bundled_skill_ids(directory=directory)) or "none"
        raise ValueError(f"Unknown skill {skill_id}. Bundled skills: {known}")
    payload = load_json(path)
    if not isinstance(payload, dict):
        raise ValueError(f"Skill contract {path} must be a JSON object")
    if str(payload.get("skill_id") or "") != skill_id:
        raise ValueError(f"Skill contract {path} skill_id must equal {skill_id}")
    contract = payload.get("contract")
    if not isinstance(contract, list) or not contract:
        raise ValueError(f"Skill contract {path} needs a non-empty contract list")
    return payload


def render_skill_contract(skill: dict[str, Any]) -> str:
    """Render a compact affirmative skill contract for the reviewer prompt."""
    lines = [f"Skill contract: {skill['skill_id']}", str(skill.get("purpose") or "").strip()]
    lines.extend(f"- {item}" for item in skill.get("contract") or [] if str(item).strip())
    return "\n".join(line for line in lines if line)
