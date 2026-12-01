"""Unit tests verifying Cognitive Awareness, Autonomous Exploration, Continuous Feedback Validation,
Pure Natural Language Synthesis (Zero References), and Attentive Dialogue Replay.
"""

from __future__ import annotations

import re

import pytest

from genesis.communication.orchestrator import ConversationalOrchestrator, InteractionCategory


@pytest.fixture
def orchestrator() -> ConversationalOrchestrator:
    return ConversationalOrchestrator()


def test_01_cognitive_directive_activation(orchestrator: ConversationalOrchestrator):
    """Verify that directive to create awareness, explore, learn, validate feedback, and speak naturally is recognized."""
    session_id = "test_directive_session"
    prompt = (
        "i need that .  need to create the awarness ,  explore, to learn, knowledge, "
        "with continouse feedback,, validating the correct information..  "
        "on answer need to be natural language..  no references..need to answer all the message with proper replay.."
    )
    resp = orchestrator.process(prompt, session_id=session_id)
    assert resp.category == InteractionCategory.GENERAL_CONVERSATION
    assert resp.intent == "dynamic_awareness_exploration"

    # Must address all 5 core elements naturally
    reply_low = resp.reply.lower()
    assert "awareness" in reply_low
    assert "explore" in reply_low or "exploration" in reply_low
    assert "feedback" in reply_low
    assert "validat" in reply_low  # validate or validation
    assert "natural" in reply_low

    # Zero mechanical references or citations
    assert "sqlite-wal" not in reply_low
    assert "confidence:" not in reply_low
    assert "• **" not in resp.reply
    assert "source:" not in reply_low


def test_02_natural_language_no_references(orchestrator: ConversationalOrchestrator):
    """Verify that knowledge explanations contain zero robotic citations, source tags, or triple dumps."""
    session_id = "test_natural_nl"
    resp = orchestrator.process("What is conversation?", session_id=session_id)

    reply_low = resp.reply.lower()
    assert "conversation" in reply_low

    # Must be fluent natural language without metadata leaks
    assert "sqlite-wal" not in reply_low
    assert "confidence" not in reply_low
    assert "100%" not in reply_low
    assert "• **" not in resp.reply
    assert "verified memory" not in reply_low
    assert "source:" not in reply_low


def test_03_continuous_feedback_and_validation(orchestrator: ConversationalOrchestrator):
    """Verify that human corrections and feedback are validated, confirmed, and integrated into understanding."""
    session_id = "test_feedback_loop"

    # Step 1: Query a topic
    r1 = orchestrator.process("What is quantum computing?", session_id=session_id)
    assert "quantum" in r1.reply.lower()

    # Step 2: Human provides corrective feedback
    correction = "Actually quantum computers use superposition and entanglement to solve hard problems."
    r2 = orchestrator.process(correction, session_id=session_id)

    # Must validate and confirm the correction
    r2_low = r2.reply.lower()
    assert "correction" in r2_low or "right" in r2_low
    assert "superposition" in r2_low
    assert "entanglement" in r2_low
    assert "validated" in r2_low or "understanding" in r2_low


def test_04_dialogue_replay_and_context_continuity(orchestrator: ConversationalOrchestrator):
    """Verify multi-turn conversation maintains discourse memory and context across turns."""
    session_id = "test_context_replay"

    # Turn 1: Discuss concept
    r1 = orchestrator.process("What is empathy?", session_id=session_id)
    assert "empathy" in r1.reply.lower()

    # Turn 2: Follow up with anaphoric reference
    r2 = orchestrator.process("Can it improve human connection?", session_id=session_id)
    assert r2.reply is not None
    # Must not give generic parser errors or blank deflections
    assert "could not identify" not in r2.reply.lower()
    assert "connection" in r2.reply.lower() or "empathy" in r2.reply.lower()
