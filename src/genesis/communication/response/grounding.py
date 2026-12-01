"""CCS Knowledge Grounder (Subsystem 7 & 12).

Verifies whether claims and generated responses are grounded in empirical memory records,
preventing hallucinated facts or ungrounded assertions.
"""

from __future__ import annotations

import re

from genesis.memory.unified_coordinator import UnifiedMemoryCoordinator, global_unified_memory


class KnowledgeGrounding:
    """Verifies proposition grounding against memory and knowledge graphs."""

    def __init__(self, memory: UnifiedMemoryCoordinator | None = None) -> None:
        self.memory = memory or global_unified_memory

    def ground(self, claim: str, knowledge_base: dict | None = None) -> tuple[bool, float]:
        """Return (is_grounded, confidence) for a given claim."""
        claim_clean = claim.strip().lower()
        if not claim_clean:
            return False, 0.0

        # Check in provided dict knowledge base
        if knowledge_base:
            for k, v in knowledge_base.items():
                if k.lower() in claim_clean:
                    return True, 0.90

        # Check in Unified Memory
        tokens = [w for w in re.findall(r"\b\w+\b", claim_clean) if len(w) > 3]
        for t in tokens[:3]:
            records = self.memory.retrieve(t, top_k=1)
            if records:
                return True, float(records[0].confidence)

        return False, 0.0


global_knowledge_grounding = KnowledgeGrounding()
