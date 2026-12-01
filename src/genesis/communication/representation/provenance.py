"""CCS Provenance Tracking. (Stub — C2)"""
from __future__ import annotations
from dataclasses import dataclass, field


@dataclass
class Provenance:
    """Tracks the origin and confidence of knowledge.
    TODO C2: Implement full provenance chain.
    """
    source: str
    turn: int = 0
    confidence: float = 1.0
    supporting_evidence: list[str] = field(default_factory=list)
