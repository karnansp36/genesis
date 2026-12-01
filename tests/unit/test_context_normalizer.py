"""Unit tests for Genesis Context-Aware Utterance Normalizer, Typo Corrector, and Discourse Resolver."""

from pathlib import Path
import pytest

from genesis.communication.orchestrator import ConversationalOrchestrator, InteractionCategory
from genesis.communication.semantics.normalizer import (
    ContextAwareNormalizer,
    damerau_levenshtein_distance,
    global_context_normalizer,
)
from genesis.memory.unified_coordinator import UnifiedMemoryCoordinator


def test_damerau_levenshtein_transpositions_and_substitutions():
    """Verify Damerau-Levenshtein correctly calculates single-character transpositions and substitutions."""
    assert damerau_levenshtein_distance("teh", "the") == 1
    assert damerau_levenshtein_distance("convarsation", "conversation") == 1
    assert damerau_levenshtein_distance("listning", "listening") == 1
    assert damerau_levenshtein_distance("undarstanding", "understanding") == 1
    assert damerau_levenshtein_distance("cretes", "creates") == 1
    assert damerau_levenshtein_distance("misunderstnding", "misunderstanding") == 1


def test_phonetic_and_slang_normalization():
    """Verify phonetic shortcuts and common typing contractions are expanded."""
    normalizer = ContextAwareNormalizer()
    text = "Wat is convarsation? Wy do peopl pretend to lisn?"
    norm, corrs = normalizer.normalize(text)
    assert "What is conversation?" in norm
    assert "Why do people pretend to listen?" in norm
    assert corrs.get("Wat") == "what"
    assert corrs.get("Wy") == "why"
    assert corrs.get("peopl") == "people"
    assert corrs.get("lisn") == "listen"


def test_discourse_context_prioritization():
    """Verify words appearing in recent conversation context are favored during typo correction."""
    normalizer = ContextAwareNormalizer()
    history = [
        {"role": "user", "content": "I am interested in machine learning and neural networks."},
        {"role": "genesis", "content": "Machine learning develops predictive models from experience."},
    ]
    # Typo on "machine"
    norm, corrs = normalizer.normalize(
        "Explain machne in simple words.",
        recent_history=history,
        active_concept="machine learning",
    )
    assert "machine" in norm
    assert corrs.get("machne") == "machine"


def test_pronoun_coreference_resolution():
    """Verify deictic pronouns ('it', 'that') resolve to active concept from previous turns."""
    normalizer = ContextAwareNormalizer()
    norm, corrs = normalizer.normalize(
        "Can it create misunderstandings?",
        active_concept="listening without understanding",
    )
    assert "Can listening without understanding create misunderstandings?" in norm
    assert corrs.get("it") == "listening without understanding"


def test_end_to_end_orchestrator_typo_resilience(tmp_path: Path):
    """Verify ConversationalOrchestrator successfully processes and answers queries containing typos."""
    mem = UnifiedMemoryCoordinator(persistence_dir=tmp_path / "memory")
    db_file = tmp_path / "chat_sessions.db"
    orchestrator = ConversationalOrchestrator(memory=mem, db_path=db_file)
    session_id = "test_typo_e2e"

    # Query 1 with typos: "Wat is convarsation?"
    r1 = orchestrator.process("Wat is convarsation?", session_id=session_id)
    assert r1.category == InteractionCategory.KNOWLEDGE_QUESTION
    assert "conversation" in r1.reply.lower()
    assert r1.telemetry.get("normalized_input") == "What is conversation?"

    # Query 2 with typos: "Listning without undarstanding cretes misunderstnding"
    r2 = orchestrator.process("Listning without undarstanding cretes misunderstnding", session_id=session_id)
    assert r2.category == InteractionCategory.GENERAL_CONVERSATION
    assert "listening" in r2.reply.lower() or "creates" in r2.reply.lower()

    # Query 3: Follow-up question with pronoun: "Can it happen often?"
    r3 = orchestrator.process("Why do peopl pretend to lisn?", session_id=session_id)
    assert r3.category == InteractionCategory.KNOWLEDGE_QUESTION
    assert "pretend" in r3.reply.lower()
