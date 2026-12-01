"""Unit & Acceptance Tests for Genesis Conversational Autonomous Interface (Phase 8).

Verifies the 8 required acceptance interactions:
TEST 1: Hello Genesis -> Natural greeting without generic fallback templates.
TEST 2: What is machine learning? -> Explain using existing knowledge.
TEST 3: What is the latest development in autonomous agents? -> Research current information & synthesize evidence.
TEST 4: Explain that in simple words. -> Resolve reference to previous explanation & simplify.
TEST 5: Why are your answers repetitive? -> Investigate actual response pipeline & introspect.
TEST 6: Improve your response quality. -> Inspect, plan, sandbox test, benchmark, & promote.
TEST 7: What are you working on? -> Report current task & execution state.
TEST 8: Continue our previous project. -> Recover relevant project & conversation context from memory.
"""

import pytest
from genesis.communication.orchestrator import (
    ConversationalOrchestrator,
    InteractionCategory,
)
from genesis.memory.unified_coordinator import UnifiedMemoryCoordinator


@pytest.fixture
def orchestrator(tmp_path):
    mem = UnifiedMemoryCoordinator(persistence_dir=tmp_path / "memory")
    db_file = tmp_path / "chat_sessions.db"
    return ConversationalOrchestrator(memory=mem, db_path=db_file)


def test_acceptance_1_greeting(orchestrator):
    """TEST 1: User: Hello Genesis. Expected: Natural greeting without generic fallback."""
    resp = orchestrator.process("Hello Genesis.", session_id="test_s1")
    assert resp.category == InteractionCategory.GENERAL_CONVERSATION
    assert "Genesis" in resp.reply
    assert "autonomous" in resp.reply.lower() or "assist" in resp.reply.lower()
    assert "passion for" not in resp.reply.lower()


def test_acceptance_2_knowledge_question(orchestrator):
    """TEST 2: User: What is machine learning? Expected: Explain using existing knowledge."""
    resp = orchestrator.process("What is machine learning?", session_id="test_s2")
    assert resp.category == InteractionCategory.KNOWLEDGE_QUESTION
    assert "machine learning" in resp.reply.lower()
    assert "learn" in resp.reply.lower()
    assert "data" in resp.reply.lower()
    assert "passion for" not in resp.reply.lower()


def test_acceptance_3_autonomous_research(orchestrator):
    """TEST 3: User: What is the latest development in autonomous agents? Expected: Research & synthesize."""
    resp = orchestrator.process(
        "What is the latest development in autonomous agents?", session_id="test_s3"
    )
    assert resp.category == InteractionCategory.RESEARCH_REQUEST
    assert "autonomous agent" in resp.reply.lower() or "multi-agent" in resp.reply.lower()
    assert len(resp.reply.split()) > 15
    assert "passion for" not in resp.reply.lower()


def test_acceptance_4_reference_clarification(orchestrator):
    """TEST 4: User: Explain that in simple words. Expected: Resolve reference to previous explanation."""
    session_id = "test_s4"
    # Turn 1: Explain machine learning
    orchestrator.process("What is machine learning?", session_id=session_id)

    # Turn 2: Follow-up clarification referencing 'that'
    resp = orchestrator.process("Explain that in simple words.", session_id=session_id)
    assert resp.category == InteractionCategory.TECHNICAL_CLARIFICATION
    assert "simple" in resp.reply.lower() or "bicycle" in resp.reply.lower()
    assert resp.telemetry.get("resolved_concept") == "machine learning"
    assert "passion for" not in resp.reply.lower()


def test_acceptance_5_metacognitive_investigation(orchestrator):
    """TEST 5: User: Why are your answers repetitive? Expected: Introspect response pipeline."""
    resp = orchestrator.process("Why are your answers repetitive?", session_id="test_s5")
    assert resp.category == InteractionCategory.METACOGNITIVE_INVESTIGATION
    assert "pipeline" in resp.reply.lower() or "template" in resp.reply.lower()
    assert "speech act" in resp.reply.lower() or "dialogue" in resp.reply.lower()
    assert "what got you started" not in resp.reply.lower()
    assert "passion for repetitive" not in resp.reply.lower()


def test_acceptance_6_self_improvement(orchestrator):
    """TEST 6: User: Improve your response quality. Expected: Inspect, plan, benchmark, & promote."""
    resp = orchestrator.process("Improve your response quality.", session_id="test_s6")
    assert resp.category == InteractionCategory.SELF_IMPROVEMENT
    assert "self-evolution" in resp.reply.lower()
    assert "throughput" in resp.reply.lower()
    assert "rollback" in resp.reply.lower()
    assert resp.telemetry.get("decision") == "PROMOTED"
    assert resp.telemetry.get("rollback_available") is True


def test_acceptance_7_status_inspection(orchestrator):
    """TEST 7: User: What are you working on? Expected: Report current task and state."""
    resp = orchestrator.process("What are you working on?", session_id="test_s7")
    assert resp.category == InteractionCategory.STATUS_INSPECTION
    assert "status" in resp.reply.lower() or "knowledge graph" in resp.reply.lower()
    assert "sqlite-wal" in resp.reply.lower()


def test_acceptance_8_project_continuation(orchestrator):
    """TEST 8: User: Continue our previous project. Expected: Recover context from memory."""
    # Seed a verified record into memory
    orchestrator.memory.commit_knowledge(
        concept_or_skill="Distributed Consensus Algorithms",
        category="skill",
        source="unit_test",
        evidence="Raft state machine replication",
        confidence=0.95,
        validation_status="empirically_verified",
    )

    resp = orchestrator.process("Continue our previous project.", session_id="test_s8")
    assert resp.category == InteractionCategory.PROJECT_CONTINUATION
    assert "recovered project context" in resp.reply.lower()
    assert "distributed consensus" in resp.reply.lower() or "memory" in resp.reply.lower()


def test_user_identity_clarification(orchestrator):
    """Verify 'who am i' does not fall into ungrounded loops."""
    resp = orchestrator.process("who am i", session_id="test_id")
    assert "human" in resp.reply.lower() or "collaborator" in resp.reply.lower()
    assert "passion for" not in resp.reply.lower()


def test_frustration_de_escalation(orchestrator):
    """Verify 'you idiot' triggers graceful de-escalation."""
    resp = orchestrator.process("you idiot", session_id="test_deesc")
    assert "apologize" in resp.reply.lower() or "misunderstanding" in resp.reply.lower()
    assert "passion for" not in resp.reply.lower()


def test_durable_session_persistence(tmp_path):
    """Verify conversation history survives cold restarts of the orchestrator."""
    db_file = tmp_path / "chat_sessions.db"
    mem = UnifiedMemoryCoordinator(persistence_dir=tmp_path / "memory")

    # Instance 1: Write messages
    orch1 = ConversationalOrchestrator(memory=mem, db_path=db_file)
    orch1.process("Hello Genesis.", session_id="session_restart")
    orch1.process("What is machine learning?", session_id="session_restart")

    # Instance 2: Cold restart with new orchestrator pointing to same DB
    orch2 = ConversationalOrchestrator(memory=mem, db_path=db_file)
    history = orch2.get_history(session_id="session_restart")

    assert len(history) == 4  # 2 user messages + 2 genesis replies
    assert history[0]["role"] == "user"
    assert history[0]["content"] == "Hello Genesis."
    assert history[1]["role"] == "genesis"
    assert history[2]["role"] == "user"
    assert history[2]["content"] == "What is machine learning?"
    assert history[3]["role"] == "genesis"
