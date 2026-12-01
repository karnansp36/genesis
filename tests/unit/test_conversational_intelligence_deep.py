"""Deep multi-turn tests for Genesis Conversational Intelligence.

Tests open-ended human conversation across 5 distinct modes:
1. Casual Conversation & Social Rapport
2. Professional & Technical Discussions (Toulmin Argumentation)
3. Emotional Disclosure & Empathy (EmpatheticDialogues Appraisal)
4. Socratic Pedagogical Tutoring (Analogies & Guiding Scaffolding)
5. Pragmatics, Indirect Speech Acts, and Playful Banter
"""

from __future__ import annotations

import pytest

from genesis.communication.gateway import CommunicationGateway
from genesis.communication.dialogue.affect import EmotionCategory, EmpathyStrategy
from genesis.communication.dialogue.pragmatics import IllocutionaryForce


@pytest.fixture
def gateway():
    gw = CommunicationGateway()
    gw.reset_session()
    return gw


def test_casual_multi_turn_flow(gateway: CommunicationGateway):
    """Test natural multi-turn casual conversation with reciprocal engagement."""
    # Turn 1: Check-in
    reply1 = gateway.process("Hey there! How are you doing today?")
    assert "doing well" in reply1.lower() or "great" in reply1.lower()
    trace1 = gateway.get_pipeline_trace()
    assert trace1["evaluation"]["dict_leak"] is False

    # Turn 2: Rapport on activities
    reply2 = gateway.process("I was just relaxing and listening to music.")
    assert "music" in reply2.lower()
    assert trace1["evaluation"]["dict_leak"] is False

    # Turn 3: Farewell
    reply3 = gateway.process("Thanks for the nice chat, goodbye!")
    assert any(w in reply3.lower() for w in ["goodbye", "pleasure", "wonderful", "take care"])


def test_emotional_conversation_and_empathy(gateway: CommunicationGateway):
    """Test empathetic response to emotional disclosures (EmpatheticDialogues model)."""
    # Turn 1: User discloses exhaustion and burnout
    reply1 = gateway.process("I am so exhausted and burned out from work today.")
    trace1 = gateway.get_pipeline_trace()

    assert trace1["affect"]["emotion"] == EmotionCategory.EXHAUSTED.value
    assert trace1["affect"]["strategy"] == EmpathyStrategy.SUPPORTIVE_INQUIRY.value
    assert any(w in reply1.lower() for w in ["rest", "recharge", "demanding", "exhausting", "empty"])
    assert trace1["evaluation"]["dict_leak"] is False

    # Turn 2: Follow-up validation
    reply2 = gateway.process("Yeah, I had three back-to-back project deadlines.")
    assert len(reply2.split()) > 5
    assert trace1["evaluation"]["dict_leak"] is False


def test_technical_discussion_toulmin_argumentation(gateway: CommunicationGateway):
    """Test professional discussion with claim-evidence-counterperspective-synthesis."""
    reply = gateway.process("What do you think about static typing vs dynamic typing?")
    reply_low = reply.lower()

    # Toulmin structure checks
    assert "static type" in reply_low or "typing" in reply_low
    assert "compile-time" in reply_low or "proponents" in reply_low or "error" in reply_low
    assert "on the other hand" in reply_low or "dynamic" in reply_low or "alternative" in reply_low
    assert "perspective" in reply_low or "balance" in reply_low or "consensus" in reply_low


def test_socratic_pedagogical_tutoring(gateway: CommunicationGateway):
    """Test Socratic explanation with analogies, mechanisms, and checking questions."""
    reply = gateway.process("Can you explain recursion to me? I don't really understand it.")
    reply_low = reply.lower()

    # Should provide an intuitive analogy (nesting dolls or mirrors)
    assert "nesting dolls" in reply_low or "mirrors" in reply_low or "step by step" in reply_low
    # Should explain base case / subproblems
    assert "base case" in reply_low or "calls itself" in reply_low
    # Should not be a bare dictionary definition
    assert "part of speech" not in reply_low
    assert "is a noun" not in reply_low


def test_pragmatics_and_banter(gateway: CommunicationGateway):
    """Test playful banter and indirect speech act understanding."""
    # Playful banter tease
    reply_banter = gateway.process("Be honest, are you Skynet in disguise?")
    assert "skynet" in reply_banter.lower() or "overlords" in reply_banter.lower() or "learning" in reply_banter.lower()
    trace_b = gateway.get_pipeline_trace()
    assert trace_b["pragmatics"]["force"] == IllocutionaryForce.BANTER_HUMOR.value

    # Physical boundary check
    reply_phys = gateway.process("Can you make a fresh espresso for me?")
    assert any(w in reply_phys.lower() for w in ["physical", "body", "brew", "espresso", "recipe"])


def test_multi_turn_anaphoric_reference_resolution(gateway: CommunicationGateway):
    """Test resolving 'it' and 'that' across multi-turn topic transitions."""
    # Turn 1: Discuss Quantum Computing
    reply1 = gateway.process("Tell me about quantum computing.")
    assert "quantum" in reply1.lower()

    # Turn 2: Query using pronoun 'it'
    reply2 = gateway.process("What are the advantages of it?")
    # 'it' should be resolved to quantum computing
    assert "quantum" in reply2.lower() or "qubit" in reply2.lower() or "complexity" in reply2.lower()

    # Turn 3: Topic shift
    reply3 = gateway.process("Anyway, on another note, tell me about tea.")
    assert "tea" in reply3.lower()

    # Turn 4: Query about tea using pronoun
    reply4 = gateway.process("How do you brew it?")
    assert "tea" in reply4.lower() or "steep" in reply4.lower() or "water" in reply4.lower()


def test_pipeline_trace_metrics(gateway: CommunicationGateway):
    """Verify latency, zero dictionary leak, and quality score in pipeline trace."""
    gateway.process("Good morning! Let's talk about machine learning.")
    trace = gateway.get_pipeline_trace()

    assert "affect" in trace
    assert "pragmatics" in trace
    assert "evaluation" in trace
    assert trace["evaluation"]["quality_score"] >= 0.70
    assert trace["evaluation"]["dict_leak"] is False
    assert trace["latency_ms"] < 250.0  # Ultra-fast CPU execution
