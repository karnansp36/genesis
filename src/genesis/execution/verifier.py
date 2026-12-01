"""Independent Outcome Evaluation & Acceptance Verifier for Genesis / Ziya.

Ensures that work is only marked completed when its formal success criteria
have been independently checked and verified, rather than trusting unverified agent outputs.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from genesis.core.dynamic_orchestrator import ActionNode, ActionStatus

logger = logging.getLogger("genesis.execution.verifier")


@dataclass
class VerificationCheckResult:
    """Outcome of a single success criteria check."""
    check_name: str
    passed: bool
    details: str


@dataclass
class OutcomeVerificationReport:
    """Comprehensive evaluation report for an action or entire task."""
    action_id: str
    overall_passed: bool
    checks: list[VerificationCheckResult] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


class OutcomeVerifier:
    """Adversarially validates node outputs against declared success criteria."""

    def verify_action_node(self, node: ActionNode) -> OutcomeVerificationReport:
        """Verify a single completed ActionNode."""
        report = OutcomeVerificationReport(
            action_id=node.action_id,
            overall_passed=True,
        )

        if node.status != ActionStatus.COMPLETED:
            report.overall_passed = False
            report.errors.append(f"Node is in non-completed state: {node.status.value}")
            return report

        if node.output is None:
            report.overall_passed = False
            report.errors.append("Node output is None")
            return report

        output = node.output

        for criterion in node.success_criteria:
            field_name = criterion.get("field")
            if not field_name:
                continue

            if not isinstance(output, dict):
                report.overall_passed = False
                report.errors.append("Output is not a structured dictionary")
                break

            val = output.get(field_name)

            # Check existence
            if val is None:
                report.overall_passed = False
                report.checks.append(
                    VerificationCheckResult(
                        check_name=f"field_exists_{field_name}",
                        passed=False,
                        details=f"Required field '{field_name}' is missing in output",
                    )
                )
                report.errors.append(f"Field '{field_name}' missing")
                continue

            # Check min length
            if "min_length" in criterion:
                min_len = criterion["min_length"]
                actual_len = len(str(val))
                passed = actual_len >= min_len
                report.checks.append(
                    VerificationCheckResult(
                        check_name=f"min_length_{field_name}",
                        passed=passed,
                        details=f"Expected min length {min_len}, got {actual_len}",
                    )
                )
                if not passed:
                    report.overall_passed = False
                    report.errors.append(f"Field '{field_name}' length {actual_len} < {min_len}")

            # Check specific value
            if "value" in criterion:
                expected_val = criterion["value"]
                passed = val == expected_val
                report.checks.append(
                    VerificationCheckResult(
                        check_name=f"value_match_{field_name}",
                        passed=passed,
                        details=f"Expected '{expected_val}', got '{val}'",
                    )
                )
                if not passed:
                    report.overall_passed = False
                    report.errors.append(f"Field '{field_name}' value mismatch")

            # Check list type
            if criterion.get("is_list"):
                passed = isinstance(val, list) and len(val) > 0
                report.checks.append(
                    VerificationCheckResult(
                        check_name=f"is_list_{field_name}",
                        passed=passed,
                        details=f"Field is list with {len(val) if isinstance(val, list) else 0} elements",
                    )
                )
                if not passed:
                    report.overall_passed = False
                    report.errors.append(f"Field '{field_name}' is not a non-empty list")

        logger.info(
            "Verified action %s: overall_passed=%s (%d checks)",
            node.action_id,
            report.overall_passed,
            len(report.checks),
        )
        return report
