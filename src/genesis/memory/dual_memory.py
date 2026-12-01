"""Complementary Learning Systems (CLS) Dual-Memory Engine."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from genesis.memory.events import EventType
from genesis.memory.ledger import EpisodicLedger
from genesis.memory.meta import MetaMemory
from genesis.memory.procedural import ProceduralMemory
from genesis.memory.semantic import SemanticMemory
from genesis.memory.working import WorkingMemory


class DualMemorySystem:
    """Integrated Complementary Learning System: Fast Episodic + Slow Consolidated."""

    def __init__(self, persistence_dir: Path | str | None = None) -> None:
        self.base_dir = Path(persistence_dir) if persistence_dir else None
        ledger_path = self.base_dir / "episodic_ledger.jsonl" if self.base_dir else None

        self.episodic = EpisodicLedger(persistence_path=ledger_path)
        self.procedural = ProceduralMemory()
        self.semantic = SemanticMemory()
        self.working = WorkingMemory()
        self.meta = MetaMemory()

    def record_experience(
        self,
        event_type: EventType,
        payload: dict[str, Any],
        actor: str = "genesis_core",
        provenance: dict[str, Any] | None = None,
    ) -> str:
        """Capture an episodic experience immediately in the fast ledger."""
        ev = self.episodic.append(
            event_type=event_type,
            payload=payload,
            actor=actor,
            provenance=provenance,
        )
        return ev.id

    def consolidate(self, replay_all_contracts: bool = True) -> dict[str, Any]:
        """Perform offline memory consolidation cycle ('sleep').

        Verifies procedural contracts to ensure 0% catastrophic forgetting,
        and logs consolidation event.
        """
        all_passed = True
        if replay_all_contracts:
            all_passed = self.procedural.verify_all_contracts()

        report = {
            "episodic_event_count": self.episodic.length,
            "procedural_primitives_count": len(self.procedural.primitive_names),
            "semantic_relations_count": self.semantic.total_relations,
            "contracts_verified": all_passed,
        }

        self.episodic.append(
            event_type=EventType.CONSOLIDATION,
            payload=report,
            actor="dual_memory_consolidator",
        )

        return report
