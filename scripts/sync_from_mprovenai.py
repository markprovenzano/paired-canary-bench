"""Read-only helper that compares or stages public mprovenAI canary fixtures and schemas."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path
from typing import Any

AUDIT_SCHEMA_REL = Path("catalogs/schemas/audit_verdict.json")
CANARY_JSON_CANDIDATES = (
    Path("data/canaries/dev.json"),
    Path("data/canaries/held_out.json"),
    Path("catalogs/eval_benchmarks/paired_canaries.json"),
)
RAW_GITHUB_PREFIX = "https://raw.githubusercontent.com/markprovenzano/mprovenAI/"


def _read_text(source: str, relative: Path) -> str | None:
    if source.startswith("http://") or source.startswith("https://"):
        url = source.rstrip("/") + "/" + relative.as_posix()
        request = urllib.request.Request(
            url, headers={"User-Agent": "paired-canary-bench-sync/0.1.0"}
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return response.read().decode("utf-8")
        except OSError:
            return None
    path = Path(source) / relative
    if not path.is_file():
        return None
    return path.read_text(encoding="utf-8")


def load_upstream_schema(source: str) -> dict[str, Any] | None:
    """Load the upstream AuditVerdict schema from a checkout or raw URL prefix."""
    text = _read_text(source, AUDIT_SCHEMA_REL)
    if text is None:
        return None
    payload = json.loads(text)
    return payload if isinstance(payload, dict) else None


def load_upstream_canaries(source: str) -> dict[str, Any]:
    """Load any public JSON canary fixtures found at the upstream source."""
    found: dict[str, Any] = {}
    for relative in CANARY_JSON_CANDIDATES:
        text = _read_text(source, relative)
        if text is None:
            continue
        payload = json.loads(text)
        found[relative.as_posix()] = payload
    return found


def compare_schema(local: dict[str, Any], upstream: dict[str, Any]) -> dict[str, Any]:
    """Compare required keys and verdict enums between local and upstream schemas."""
    local_required = list(local.get("required") or [])
    upstream_required = list(upstream.get("required") or [])
    local_enum = list(((local.get("properties") or {}).get("verdict") or {}).get("enum") or [])
    upstream_enum = list(
        ((upstream.get("properties") or {}).get("verdict") or {}).get("enum") or []
    )
    return {
        "required_match": local_required == upstream_required,
        "verdict_enum_match": local_enum == upstream_enum,
        "local_required": local_required,
        "upstream_required": upstream_required,
        "local_extra_properties": sorted(
            set(local.get("properties") or {}) - set(upstream.get("properties") or {})
        ),
    }


def stage_import(
    *,
    source: str,
    dest: Path,
    local_schema_path: Path,
) -> dict[str, Any]:
    """Write a human-review staging bundle without mutating the source checkout."""
    dest.mkdir(parents=True, exist_ok=True)
    local_schema = json.loads(local_schema_path.read_text(encoding="utf-8"))
    upstream_schema = load_upstream_schema(source)
    canaries = load_upstream_canaries(source)
    report: dict[str, Any] = {
        "source": source,
        "schema_found": upstream_schema is not None,
        "canary_files": sorted(canaries),
        "comparison": compare_schema(local_schema, upstream_schema) if upstream_schema else None,
    }
    if upstream_schema is not None:
        (dest / "audit_verdict.upstream.json").write_text(
            json.dumps(upstream_schema, indent=2) + "\n", encoding="utf-8"
        )
    for name, payload in canaries.items():
        target = dest / Path(name).name
        target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (dest / "sync_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def build_parser() -> argparse.ArgumentParser:
    """Build the sync helper argument parser."""
    parser = argparse.ArgumentParser(
        description="Stage public mprovenAI schema and canary updates."
    )
    parser.add_argument(
        "--source",
        required=True,
        help="Local mprovenAI checkout path or GitHub raw URL prefix.",
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=Path(".sync-staging"),
        help="Directory that receives staged files for human PR review.",
    )
    parser.add_argument(
        "--local-schema",
        type=Path,
        default=Path("schemas/audit_verdict.json"),
        help="Local AuditVerdict schema used for comparison.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for the read-only upstream sync helper."""
    args = build_parser().parse_args(argv)
    source = args.source
    if source.startswith("github:"):
        source = RAW_GITHUB_PREFIX + source.split(":", 1)[1].strip("/") + "/"
    try:
        report = stage_import(source=source, dest=args.dest, local_schema_path=args.local_schema)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        sys.stderr.write(f"{exc}\n")
        return 2
    sys.stdout.write(json.dumps(report, indent=2) + "\n")
    return 0 if report.get("schema_found") else 1


if __name__ == "__main__":
    raise SystemExit(main())
