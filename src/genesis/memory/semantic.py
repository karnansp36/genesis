"""Semantic Memory: Invariant relational knowledge and contradiction checking."""

from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field


class SemanticRelation(BaseModel):
    """An invariant relational assertion: (subject, predicate, object)."""

    subject: str
    predicate: str
    target: str
    confidence: float = 1.0
    provenance: dict[str, Any] = Field(default_factory=dict)


class SemanticContradictionError(Exception):
    """Raised when an assertion directly contradicts established semantic axioms."""
    pass


class SemanticMemory:
    """Relational knowledge graph with contradiction detection."""

    def __init__(self) -> None:
        # Map: subject -> predicate -> set of targets
        self._graph: dict[str, dict[str, set[str]]] = {}
        # Inverted contradictory pairs: e.g. ("is_a", "is_not_a"), ("causes", "prevents")
        self._contradictory_predicates: set[tuple[str, str]] = {
            ("is_a", "is_not_a"),
            ("causes", "prevents"),
            ("opposite_of", "same_as"),
            ("greater_than", "less_than"),
            ("precedes", "succeeds"),
        }
        self._assertions: list[SemanticRelation] = []

    @property
    def total_relations(self) -> int:
        return len(self._assertions)

    def assert_relation(
        self,
        subject: str,
        predicate: str,
        target: str,
        confidence: float = 1.0,
        provenance: dict[str, Any] | None = None,
    ) -> SemanticRelation:
        """Add an assertion, verifying it does not contradict existing knowledge."""
        # Check direct contradictions
        for p1, p2 in self._contradictory_predicates:
            opp = None
            if predicate == p1:
                opp = p2
            elif predicate == p2:
                opp = p1

            if opp and target in self._graph.get(subject, {}).get(opp, set()):
                raise SemanticContradictionError(
                    f"Contradiction: cannot assert ({subject}, {predicate}, {target}) "
                    f"when ({subject}, {opp}, {target}) is established."
                )

        rel = SemanticRelation(
            subject=subject,
            predicate=predicate,
            target=target,
            confidence=confidence,
            provenance=provenance or {},
        )
        self._assertions.append(rel)

        if subject not in self._graph:
            self._graph[subject] = {}
        if predicate not in self._graph[subject]:
            self._graph[subject][predicate] = set()
        self._graph[subject][predicate].add(target)

        return rel

    def query(self, subject: str, predicate: str) -> set[str]:
        """Find all targets for a given (subject, predicate)."""
        return set(self._graph.get(subject, {}).get(predicate, set()))

    def has_relation(self, subject: str, predicate: str, target: str) -> bool:
        return target in self.query(subject, predicate)

    def get_all_assertions(self) -> list[SemanticRelation]:
        return list(self._assertions)
