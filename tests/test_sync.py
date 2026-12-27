"""Read-only upstream sync helper using synthetic fixtures."""

from __future__ import annotations

import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import sync_from_mprovenai as sync  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "synth_upstream"


class SyncHelperTests(unittest.TestCase):
    """Verify schema comparison and staged import from a synthetic checkout."""

    def test_compare_schema_matches_required_keys(self) -> None:
        local = json.loads((ROOT / "schemas" / "audit_verdict.json").read_text(encoding="utf-8"))
        upstream = json.loads(
            (FIXTURES / "catalogs" / "schemas" / "audit_verdict.json").read_text(encoding="utf-8")
        )
        comparison = sync.compare_schema(local, upstream)
        self.assertTrue(comparison["required_match"])
        self.assertTrue(comparison["verdict_enum_match"])
        self.assertIn("findings", comparison["local_extra_properties"])

    def test_stage_import_writes_review_bundle(self) -> None:
        with TemporaryDirectory() as tmp:
            dest = Path(tmp) / "staging"
            report = sync.stage_import(
                source=str(FIXTURES),
                dest=dest,
                local_schema_path=ROOT / "schemas" / "audit_verdict.json",
            )
            self.assertTrue(report["schema_found"])
            self.assertTrue((dest / "audit_verdict.upstream.json").is_file())
            self.assertTrue((dest / "dev.json").is_file())
            self.assertTrue((dest / "sync_report.json").is_file())

    def test_cli_reports_missing_schema(self) -> None:
        with TemporaryDirectory() as tmp:
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                code = sync.main(["--source", tmp, "--dest", str(Path(tmp) / "out")])
            self.assertEqual(code, 1)

    def test_cli_success_path(self) -> None:
        with TemporaryDirectory() as tmp:
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                code = sync.main(
                    [
                        "--source",
                        str(FIXTURES),
                        "--dest",
                        str(Path(tmp) / "out"),
                        "--local-schema",
                        str(ROOT / "schemas" / "audit_verdict.json"),
                    ]
                )
            self.assertEqual(code, 0)
            self.assertIn("schema_found", stdout.getvalue())
