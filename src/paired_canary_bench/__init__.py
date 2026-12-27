"""Paired poisoned vs clean code-review canary benchmark."""

from paired_canary_bench.grader import grade_runs, skill_lift_delta
from paired_canary_bench.schema import parse_audit_verdict, validate_audit_verdict

__version__ = "0.1.1"

__all__ = [
    "__version__",
    "grade_runs",
    "parse_audit_verdict",
    "skill_lift_delta",
    "validate_audit_verdict",
]
