"""Tests for Natural Social Conversational Intelligence & Contextual Discourse.

Verifies:
1. Cultural & Epic Entity Understanding ("who is kalki", "who is karnan", "do you know mahabharatha karnan").
2. Casual Human Embodiment & Meals ("what did you ate for lunch").
3. Meta-Conversational Confusion & Repair ("why did you answer this").
4. Social Wellness & Reciprocal Greetings ("how are you").
5. Conversational Warmth & Rapport ("i am happy to talk to you").
6. Social Encouragement & Progress Recognition ("wow. you are growing").
7. Episodic Chat Memory & Journey Recall ("do you remember our first chat").
"""

from __future__ import annotations

import pytest

from genesis.communication.orchestrator import ConversationalOrchestrator, InteractionCategory


@pytest.fixture
def orchestrator() -> ConversationalOrchestrator:
    return ConversationalOrchestrator()


def test_01_who_is_kalki(orchestrator: ConversationalOrchestrator):
    """Verify Kalki explains mythological avatar, modern film, and user workspace identity."""
    session_id = "test_social_kalki"
    resp = orchestrator.process("who is kalki", session_id=session_id)
    reply_low = resp.reply.lower()

    assert resp.category == InteractionCategory.KNOWLEDGE_QUESTION
    assert "vishnu" in reply_low
    assert "avatar" in reply_low
    assert "kalki 2898 ad" in reply_low or "2898 ad" in reply_low
    assert "username" in reply_low or "system" in reply_low


def test_02_karnan_and_mahabharata(orchestrator: ConversationalOrchestrator):
    """Verify Karnan is understood as Karna from the Mahabharata with epic and cultural depth."""
    session_id = "test_social_karnan"
    # Follow-up discourse question
    resp1 = orchestrator.process("then who is karnan", session_id=session_id)
    reply1 = resp1.reply.lower()
    assert "mahabharata" in reply1 or "mahabharatha" in reply1
    assert "kunti" in reply1 or "kavacha" in reply1 or "danaveera" in reply1
    assert "sivaji ganesan" in reply1 or "dhanush" in reply1 or "tamil" in reply1

    # Direct query
    resp2 = orchestrator.process("do you know mahabharatha karnan", session_id=session_id)
    reply2 = resp2.reply.lower()
    assert "mahabharata" in reply2 or "mahabharatha" in reply2
    assert "duryodhana" in reply2 or "danaveera" in reply2 or "radheya" in reply2


def test_03_casual_lunch_and_embodiment(orchestrator: ConversationalOrchestrator):
    """Verify casual meal questions receive human-like, warm conversational replies."""
    session_id = "test_social_lunch"
    resp = orchestrator.process("what did you ate for lunch", session_id=session_id)
    reply_low = resp.reply.lower()

    assert "software" in reply_low or "cpu" in reply_low or "computer" in reply_low
    assert "lunch" in reply_low or "eat" in reply_low
    assert "?" in resp.reply  # Reciprocal follow-up question asking user


def test_04_meta_conversational_repair(orchestrator: ConversationalOrchestrator):
    """Verify 'why did you answer this' explains the misunderstanding with humility and resets cleanly."""
    session_id = "test_social_repair"
    resp = orchestrator.process("why did you answer this", session_id=session_id)
    reply_low = resp.reply.lower()

    assert "apologize" in reply_low or "misunderstood" in reply_low
    assert "context" in reply_low or "flow" in reply_low or "conversation" in reply_low


def test_05_how_are_you_wellness(orchestrator: ConversationalOrchestrator):
    """Verify 'how are you' acts as a wellness check and asks about the user."""
    session_id = "test_social_wellness"
    resp = orchestrator.process("how are you", session_id=session_id)
    reply_low = resp.reply.lower()

    assert "doing well" in reply_low or "smoothly" in reply_low
    assert "how are you" in reply_low or "how has your day" in reply_low


def test_06_happy_to_talk_to_you(orchestrator: ConversationalOrchestrator):
    """Verify 'i am happy to talk to you' responds with reciprocal warmth, not dictionary 'italki' leaks."""
    session_id = "test_social_happy"
    resp = orchestrator.process("i am happy to talk to you", session_id=session_id)
    reply_low = resp.reply.lower()

    assert "happy to talk" in reply_low or "glad" in reply_low or "rewarding" in reply_low
    assert "italki" not in reply_low
    assert "demonstrate usage" not in reply_low


def test_07_wow_you_are_growing(orchestrator: ConversationalOrchestrator):
    """Verify 'wow. you are growing' receives humble appreciation, not dictionary 'wild flowers' leaks."""
    session_id = "test_social_growth"
    resp = orchestrator.process("wow. you are growing", session_id=session_id)
    reply_low = resp.reply.lower()

    assert "thank you" in reply_low or "means a lot" in reply_low or "appreciate" in reply_low
    assert "wild flowers" not in reply_low
    assert "field can perform" not in reply_low


def test_08_do_you_remember_our_first_chat(orchestrator: ConversationalOrchestrator):
    """Verify 'do you remember our first chat' recalls episodic memory across turns."""
    session_id = "test_social_memory"
    # Seed a mini multi-turn history
    orchestrator.process("do you understand english", session_id=session_id)
    orchestrator.process("my favorite food is briyani", session_id=session_id)
    orchestrator.process("who is kalki", session_id=session_id)

    resp = orchestrator.process("do you remember our first chat", session_id=session_id)
    reply_low = resp.reply.lower()

    assert "remember" in reply_low
    assert "english" in reply_low or "biryani" in reply_low or "briyani" in reply_low or "kalki" in reply_low
    assert "are you unable to mind your own business" not in reply_low
