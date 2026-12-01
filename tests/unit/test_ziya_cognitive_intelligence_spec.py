"""Unit and Integration Tests for Ziya Autonomous Cognitive Intelligence System Specification.

Verifies:
1. Social communication (Greetings, Nice to meet you, Thank you, Goodbye).
2. Non-keyword-trap code review ("Give me feedback on this Python code").
3. Technical code generation ("Generate a Python guessing game", "Write a Python function").
4. Follow-up communication and reference resolution ("What is the output?", "Why?").
5. Typo normalizer preserves core conversational vocabulary without spurious mutation.
"""

from __future__ import annotations

import pytest

from genesis.communication.orchestrator import ConversationalOrchestrator, InteractionCategory
from genesis.communication.semantics.normalizer import ContextAwareNormalizer


@pytest.fixture
def orchestrator():
    return ConversationalOrchestrator()


def test_normalizer_preserves_social_and_technical_vocab():
    normalizer = ContextAwareNormalizer()
    norm_meet, corr_meet = normalizer.normalize("Nice to meet you")
    assert norm_meet == "Nice to meet you"
    assert corr_meet == {}

    norm_code, corr_code = normalizer.normalize("Review this Python code and give me feedback")
    assert "Review" in norm_code
    assert "feedback" in norm_code


def test_social_introduction(orchestrator):
    resp = orchestrator.process("Nice to meet you", session_id="test_spec_intro")
    assert resp.category == InteractionCategory.GENERAL_CONVERSATION
    assert resp.intent == "social_introduction"
    assert "Nice to meet you too" in resp.reply
    assert "Genesis" in resp.reply


def test_social_gratitude(orchestrator):
    resp = orchestrator.process("Thank you!", session_id="test_spec_thanks")
    assert resp.category == InteractionCategory.GENERAL_CONVERSATION
    assert resp.intent == "social_gratitude"
    assert any(w in resp.reply.lower() for w in ["welcome", "glad to help", "happy to help", "anytime"])


def test_social_farewell(orchestrator):
    resp = orchestrator.process("Goodbye, see you later", session_id="test_spec_bye")
    assert resp.category == InteractionCategory.GENERAL_CONVERSATION
    assert resp.intent == "social_farewell"
    assert "Goodbye" in resp.reply


def test_code_review_not_codebase_introspection(orchestrator):
    user_code = "Give me feedback on this Python code:\ndef add(a, b):\n    return a + b"
    resp = orchestrator.process(user_code, session_id="test_spec_code_review")

    assert resp.category == InteractionCategory.PROBLEM_SOLVING
    assert resp.intent == "code_review"
    assert "Code Review" in resp.reply
    assert "add" in resp.reply
    assert "Time Complexity" in resp.reply
    # Must NOT dump Genesis self-code awareness blueprint
    assert "Self-Code Awareness Blueprint" not in resp.reply
    assert "Total Architecture Files" not in resp.reply


def test_code_generation_and_follow_up_output(orchestrator):
    sid = "test_spec_codegen_flow"
    r1 = orchestrator.process("Generate a Python guessing game", session_id=sid)

    assert r1.category == InteractionCategory.PROBLEM_SOLVING
    assert r1.intent == "code_generation"
    assert "```python" in r1.reply
    assert "number_guessing_game" in r1.reply or "random" in r1.reply

    # Follow-up: What is the output?
    r2 = orchestrator.process("What is the output?", session_id=sid)
    assert r2.category == InteractionCategory.TECHNICAL_CLARIFICATION
    assert r2.intent == "follow_up_output"
    assert "Expected Output" in r2.reply
    assert "Guessing Game" in r2.reply
    # Must NOT return raw dictionary entries
    assert "is noun:" not in r2.reply


def test_follow_up_why_explanation(orchestrator):
    sid = "test_spec_why_flow"
    orchestrator.process("Explain Python recursion", session_id=sid)
    r_why = orchestrator.process("Why does it work like that?", session_id=sid)

    assert r_why.category == InteractionCategory.TECHNICAL_CLARIFICATION
    assert r_why.intent == "follow_up_explanation"
    assert "Deep Dive" in r_why.reply
    assert "is noun:" not in r_why.reply


def test_friendly_social_casual_greeting(orchestrator):
    resp = orchestrator.process("Hi!", session_id="test_spec_hi")
    assert resp.category == InteractionCategory.GENERAL_CONVERSATION
    assert resp.intent == "social_casual_greeting"
    assert any(w in resp.reply.lower() for w in ["hey", "hi", "how's it going", "what's up"])


def test_friendly_social_greeting_wellness(orchestrator):
    resp = orchestrator.process("How are you?", session_id="test_spec_how_are_you")
    assert resp.category == InteractionCategory.GENERAL_CONVERSATION
    assert resp.intent == "social_greeting_wellness"
    assert any(w in resp.reply.lower() for w in ["doing well", "ready to chat", "doing great", "how about you", "how are you"])


def test_friendly_social_fatigue_support(orchestrator):
    resp = orchestrator.process("I'm tired", session_id="test_spec_tired")
    assert resp.category == InteractionCategory.GENERAL_CONVERSATION
    assert resp.intent == "social_fatigue_support"
    assert any(w in resp.reply.lower() for w in ["long day", "rest", "talk about it", "take it easy", "unwind"])


def test_friendly_social_excitement_appreciation(orchestrator):
    resp = orchestrator.process("That's amazing!", session_id="test_spec_amazing")
    assert resp.category == InteractionCategory.GENERAL_CONVERSATION
    assert resp.intent == "social_excitement_appreciation"
    assert any(w in resp.reply.lower() for w in ["right", "exciting", "awesome", "cool", "satisfying"])


def test_friendly_social_confusion_support(orchestrator):
    resp = orchestrator.process("I'm confused", session_id="test_spec_confused")
    assert resp.category == InteractionCategory.GENERAL_CONVERSATION
    assert resp.intent == "social_confusion_support"
    assert any(w in resp.reply.lower() for w in ["no worries", "break it down", "together", "step by step"])


def test_friendly_social_humor_laughter(orchestrator):
    resp = orchestrator.process("Haha", session_id="test_spec_humor")
    assert resp.category == InteractionCategory.GENERAL_CONVERSATION
    assert resp.intent == "social_humor_laughter"
    assert any(w in resp.reply.lower() for w in ["haha", "laugh", "smile"])
    # Must NEVER look up South Korean entertainer Ha Dong-hoon
    assert "Dong-hoon" not in resp.reply
    assert "entertainer" not in resp.reply
    assert "Running Man" not in resp.reply


def test_friendly_social_farewell_night(orchestrator):
    resp = orchestrator.process("Good night", session_id="test_spec_night")
    assert resp.category == InteractionCategory.GENERAL_CONVERSATION
    assert resp.intent == "social_farewell_night"
    assert any(w in resp.reply.lower() for w in ["good night", "rest", "sleep well"])


def test_friendly_technical_troubleshooting(orchestrator):
    resp = orchestrator.process("My React component isn't rendering", session_id="test_spec_react_debug")
    assert resp.category == InteractionCategory.PROBLEM_SOLVING
    assert resp.intent == "technical_troubleshooting"
    # Friendly collaborative troubleshooting guidance
    assert any(w in resp.reply.lower() for w in ["track it down", "completely blank", "rendering but not showing"])
    # Must NOT crawl the web or return external search articles
    assert "Wikipedia" not in resp.reply
    assert "DDGS" not in resp.reply
