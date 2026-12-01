"""CCS Proposition Representation. (Stub — C2)"""
from __future__ import annotations
from dataclasses import dataclass


@dataclass
class Proposition:
    """A logical proposition (subject, predicate, object).
    TODO C2: Implement full propositional logic.
    """
    subject: str
    predicate: str
    object_val: str
    confidence: float = 1.0
    negated: bool = False
