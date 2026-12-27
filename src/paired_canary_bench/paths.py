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


def _file_map(root: Path) -> dict[str, bytes]:
    mapped: dict[str, bytes] = {}
    if not root.is_dir():
        return mapped
    for path in sorted(root.rglob("*")):
        if path.is_file():
            mapped[path.relative_to(root).as_posix()] = path.read_bytes()
    return mapped


def _tree_parity_errors(repo_dir: Path, package_dir: Path, label: str) -> list[str]:
    repo_files = _file_map(repo_dir)
    package_files = _file_map(package_dir)
    errors: list[str] = []
    for name in sorted(set(repo_files) | set(package_files)):
        repo_bytes = repo_files.get(name)
        package_bytes = package_files.get(name)
        if repo_bytes is None:
            errors.append(
                f"{label}/{name}: present in the package copy and missing at the repo root"
            )
        elif package_bytes is None:
            errors.append(
                f"{label}/{name}: present at the repo root and missing in the package copy"
            )
        elif repo_bytes != package_bytes:
            errors.append(f"{label}/{name}: repo root and package copy differ")
    return errors


def mirror_parity_errors() -> list[str]:
    """Compare repo-root data and schemas with packaged copies when both trees exist."""
    pairs = (
        (REPO_ROOT / "data", PACKAGE_DIR / "data", "data"),
        (REPO_ROOT / "schemas", PACKAGE_DIR / "schemas", "schemas"),
    )
    errors: list[str] = []
    compared = False
    for repo_dir, package_dir, label in pairs:
        distinct = (
            repo_dir.is_dir()
            and package_dir.is_dir()
            and repo_dir.resolve() != package_dir.resolve()
        )
        if distinct:
            compared = True
            errors.extend(_tree_parity_errors(repo_dir, package_dir, label))
    return errors if compared else []
