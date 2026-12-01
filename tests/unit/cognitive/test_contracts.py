"""Unit Tests for Python Cognitive AI Contracts (Pydantic v2 Models)"""

import pytest
from pydantic import ValidationError
from genesis.cognitive.contracts import (
    UserMessage,
    NormalizedInput,
    SemanticRepresentation,
    IntentHypothesis,
    CognitiveState,
    MemoryRecord,
    Goal,
    GoalPlan,
    ReasoningEvidence,
    ResponsePlan,
    ValidationResult,
    EntityItem,
    TripleItem,
    LexicalSenseItem,
)


def test_user_message_valid_and_immutable():
    msg = UserMessage(
        message_id="msg-001",
        session_id="sess-abc",
        raw_text="What is Python?",
        timestamp=1795268000.0,
        channel="web",
    )
    assert msg.message_id == "msg-001"
    assert msg.raw_text == "What is Python?"

    # Immutability check (frozen=True)
    with pytest.raises(ValidationError):
        msg.raw_text = "Mutated!"


def test_user_message_rejects_missing_or_invalid():
    with pytest.raises(ValidationError):
        UserMessage(
            message_id="msg-001",
            session_id="sess-abc",
            # missing raw_text
            timestamp=1795268000.0,
        )

    with pytest.raises(ValidationError):
        UserMessage(
            message_id="msg-001",
            session_id="sess-abc",
            raw_text="Hello",
            timestamp=1795268000.0,
            channel="invalid_channel",  # type: ignore
        )


def test_normalized_input_preserves_raw_text():
    norm = NormalizedInput(
        message_id="msg-002",
        raw_text="Im tiired",
        normalized_text="I'm tired",
        tokens=["I'm", "tired"],
        corrections={"tiired": "tired", "Im": "I'm"},
        preserved_punctuation="",
    )
    assert norm.raw_text == "Im tiired"
    assert norm.normalized_text == "I'm tired"
    assert norm.corrections["tiired"] == "tired"


def test_intent_hypothesis_validates_bounds():
    valid = IntentHypothesis(
        intent_id="technical_troubleshooting",
        domain="programming",
        confidence=0.95,
        evidence_tokens=["react", "component"],
        is_clarification_required=False,
    )
    assert valid.confidence == 0.95

    with pytest.raises(ValidationError):
        IntentHypothesis(
            intent_id="invalid",
            domain="test",
            confidence=1.5,  # > 1.0 invalid
            evidence_tokens=[],
        )


def test_goal_enforces_lifecycle_enum():
    goal = Goal(
        goal_id="goal-123",
        description="Debug pipeline",
        status="hypothesized",
        confidence=0.88,
        sub_goals=[],
    )
    assert goal.status == "hypothesized"

    with pytest.raises(ValidationError):
        Goal(
            goal_id="goal-123",
            description="Bad status",
            status="unsupported_status",  # type: ignore
            confidence=0.88,
        )


def test_reasoning_evidence_enforces_max_5_iterations():
    ev = ReasoningEvidence(
        derivation_steps=["Step 1"],
        premises=["Premise 1"],
        formal_model="O(1)",
        epistemic_confidence=0.98,
        iteration_count=3,
    )
    assert ev.iteration_count == 3

    with pytest.raises(ValidationError):
        ReasoningEvidence(
            derivation_steps=["Infinite loop"],
            premises=[],
            epistemic_confidence=0.5,
            iteration_count=6,  # > 5 violates bounded reasoning
        )


def test_validation_result_flags():
    res = ValidationResult(
        is_valid=True,
        quality_score=0.99,
        has_metadata_leak=False,
        has_dictionary_artifact_leak=False,
        sanitized_output="Hello! How can I help you?",
    )
    assert res.is_valid is True
    assert res.has_metadata_leak is False
