"""CCS Concept Representation. (Stub — C2)"""
from __future__ import annotations
from dataclasses import dataclass, field


@dataclass
class Concept:
    """A grounded cognitive concept.
    TODO C2: Implement full concept representation with semantic features.
    """
    name: str
    category: str = "unknown"
    features: dict = field(default_factory=dict)
    confidence: float = 1.0
