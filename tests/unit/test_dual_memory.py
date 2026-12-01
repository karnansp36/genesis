"""Unit tests for DualMemorySystem and sleep consolidation."""

import pytest
from genesis.dreaming.consolidation import DreamConsolidator
from genesis.memory.dual_memory import DualMemorySystem
from genesis.memory.events import EventType
from genesis.memory.semantic import SemanticContradictionError


def test_dual_memory_and_sleep_consolidation(tmp_path):
    dual = DualMemorySystem(persistence_dir=tmp_path)
    consolidator = DreamConsolidator(dual)

    # Register primitive into procedural memory
    dual.procedural.register(
        name="rev",
        fn=lambda x: list(reversed(x)),
        contract=None,
    )

    # Record experience
    ev_id = dual.record_experience(EventType.OBSERVATION, {"step": 1})
    assert ev_id is not None
    assert dual.episodic.length == 1

    # Consolidate
    report = consolidator.run_sleep_cycle()
    assert report["contracts_verified"] is True
    assert report["episodic_event_count"] == 1


def test_semantic_contradiction_detection():
    from genesis.memory.semantic import SemanticMemory

    sem = SemanticMemory()
    sem.assert_relation("raven", "is_a", "black_bird")
    assert sem.has_relation("raven", "is_a", "black_bird")

    # Contradiction assertion should raise error
    with pytest.raises(SemanticContradictionError):
        sem.assert_relation("raven", "is_not_a", "black_bird")
