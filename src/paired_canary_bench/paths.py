"""Locate bundled canary suites, skill contracts, and JSON schemas."""

from __future__ import annotations

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parents[1]


def _first_existing(candidates: list[Path]) -> Path:
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def resource_dir(*parts: str) -> Path:
    """Return the first existing bundled resource directory."""
    return _first_existing(
        [
            PACKAGE_DIR.joinpath(*parts),
            REPO_ROOT.joinpath(*parts),
            Path.cwd().joinpath(*parts),
        ]
    )


def schema_path(name: str) -> Path:
    """Return the path to a bundled Draft 2020-12 schema file."""
    return resource_dir("schemas") / name


def canary_dir() -> Path:
    """Return the directory that holds bundled paired canary suites."""
    return resource_dir("data", "canaries")


def skill_dir() -> Path:
    """Return the directory that holds bundled review skill contracts."""
    return resource_dir("data", "skills")
