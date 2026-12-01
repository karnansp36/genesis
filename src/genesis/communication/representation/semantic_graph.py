"""CCS Semantic Graph. (Stub — C2)"""
from __future__ import annotations
from .concepts import Concept
from .propositions import Proposition


class SemanticGraph:
    """A graph of concepts connected by propositions.
    TODO C2: Implement graph-based semantic memory.
    """

    def __init__(self) -> None:
        self.concepts: dict[str, Concept] = {}
        self.propositions: list[Proposition] = []

    def add_concept(self, concept: Concept) -> None:
        self.concepts[concept.name] = concept

    def add_proposition(self, prop: Proposition) -> None:
        self.propositions.append(prop)

    def query(self, subject: str) -> list[Proposition]:
        return [p for p in self.propositions if p.subject == subject]
