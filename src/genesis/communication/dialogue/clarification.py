"""CCS Clarification Engine. (Stub — C3)"""
from __future__ import annotations


class ClarificationEngine:
    """Generate clarification requests when input is ambiguous.
    TODO C3: Implement clarification strategy selection.
    """

    def needs_clarification(self, confidence: float, threshold: float = 0.6) -> bool:
        return confidence < threshold

    def generate_clarification(self, ambiguities: list[str]) -> str:
        if ambiguities:
            return f"Could you clarify what you mean by '{ambiguities[0]}'?"
        return "Could you rephrase that for me?"
