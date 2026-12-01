"""Unit Tests for Python Controlled Evolution and Human Approval Gate"""

import pytest
from genesis.cognitive.evolution import (
    FailureCapture,
    RegressionGenerator,
    HumanApprovalGate,
)


def test_failure_capture_and_regression_generation():
    capture = FailureCapture()
    fail = capture.capture(
        turn_id="turn_42",
        user_input="Deploy to unknown target",
        error_class="unhandled_ambiguity",
        diagnostic_context={"ambiguity_score": 0.85},
    )

    assert fail["error_class"] == "unhandled_ambiguity"
    assert len(capture.get_failures()) == 1

    generator = RegressionGenerator()
    suite = generator.generate_suite(capture.get_failures())
    assert len(suite) == 1
    assert suite[0]["must_not_fail_with"] == "unhandled_ambiguity"


def test_human_approval_gate_rule_13():
    gate = HumanApprovalGate(approval_secret="secure-test-secret-2026")

    proposal = gate.submit_proposal({
        "id": "prop_v2_py",
        "title": "Upgrade Semantic Lexicon",
        "description": "Expanded entities with 50 terms",
    })

    assert proposal["status"] == "pending_human_approval"
    # Autonomous production deployment must be blocked
    assert gate.can_deploy_to_production("prop_v2_py") is False

    # Unauthorized signature rejected
    bad_auth = gate.verify_and_authorize("prop_v2_py", "attacker@rogue.ai", "invalid_sig")
    assert bad_auth["authorized"] is False
    assert gate.can_deploy_to_production("prop_v2_py") is False

    # Authorized sign-off
    valid_sig = gate.sign_approval("prop_v2_py", "architect@genesis.ai")
    auth = gate.verify_and_authorize("prop_v2_py", "architect@genesis.ai", valid_sig)
    assert auth["authorized"] is True
    assert gate.can_deploy_to_production("prop_v2_py") is True
