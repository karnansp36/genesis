"""CCS Relationship Extractor (Subsystem 2: Semantic Interpretation).

Extracts formal (subject, predicate, object) semantic triples, causal links,
subsumption relations, and functional dependencies from natural text or syntax trees.
"""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field


class SemanticRelation(BaseModel):
    """A formal semantic proposition connecting two concepts."""

    subject: str
    predicate: str
    object: str
    is_negated: bool = False
    modality: str = "indicative"  # indicative, possible, necessary, conditional
    confidence: float = 0.85
    provenance: str = "sentence_extraction"
    metadata: dict[str, Any] = Field(default_factory=dict)


class RelationshipExtractor:
    """Extracts formal relational assertions from sentences."""

    RELATION_PATTERNS = [
        # Subsumption / Definition ("X is a Y", "X refers to Y", "X is defined as Y")
        (r"\b([a-z0-9_\-\s]{2,30})\s+(?:is\s+a|is\s+an|are)\s+([a-z0-9_\-\s]{2,40})\b", "is_a"),
        (r"\b([a-z0-9_\-\s]{2,30})\s+(?:refers\s+to|means|signifies)\s+([a-z0-9_\-\s]{2,40})\b", "refers_to"),
        (r"\b([a-z0-9_\-\s]{2,30})\s+(?:is\s+defined\s+as)\s+([a-z0-9_\-\s]{2,40})\b", "defined_as"),

        # Compositional / Part-Whole ("X is composed of Y", "X consists of Y", "X contains Y")
        (r"\b([a-z0-9_\-\s]{2,30})\s+(?:is\s+composed\s+of|consists\s+of|is\s+made\s+of)\s+([a-z0-9_\-\s]{2,40})\b", "composed_of"),
        (r"\b([a-z0-9_\-\s]{2,30})\s+(?:contains|includes|encompasses)\s+([a-z0-9_\-\s]{2,40})\b", "includes"),

        # Functional / Causal ("X enables Y", "X causes Y", "X improves Y", "X requires Y")
        (r"\b([a-z0-9_\-\s]{2,30})\s+(?:enables|allows|facilitates)\s+([a-z0-9_\-\s]{2,40})\b", "enables"),
        (r"\b([a-z0-9_\-\s]{2,30})\s+(?:causes|leads\s+to|results\s+in)\s+([a-z0-9_\-\s]{2,40})\b", "causes"),
        (r"\b([a-z0-9_\-\s]{2,30})\s+(?:requires|depends\s+on|needs)\s+([a-z0-9_\-\s]{2,40})\b", "requires"),
        (r"\b([a-z0-9_\-\s]{2,30})\s+(?:improves|optimizes|enhances)\s+([a-z0-9_\-\s]{2,40})\b", "improves"),
        (r"\b([a-z0-9_\-\s]{2,30})\s+(?:uses|utilizes|employs)\s+([a-z0-9_\-\s]{2,40})\b", "uses"),
    ]

    def __init__(self) -> None:
        pass

    def extract(self, text: str) -> list[SemanticRelation]:
        """Extract relational assertions from text."""
        relations: list[SemanticRelation] = []
        sentences = [s.strip() for s in re.split(r"[.!?]\s+", text) if len(s.strip()) > 6]

        for sent in sentences:
            sent_low = sent.lower()
            is_negated = any(w in sent_low for w in ["not", "never", "cannot", "isnt", "arent"])

            for pattern, pred in self.RELATION_PATTERNS:
                matches = re.finditer(pattern, sent_low)
                for m in matches:
                    subj = m.group(1).strip()
                    obj = m.group(2).strip()

                    # Filter out pronouns and trivial words
                    stopwords = {"this", "that", "it", "these", "those", "something", "anything", "what", "which"}
                    if subj in stopwords or obj in stopwords:
                        continue
                    if len(subj.split()) > 5 or len(obj.split()) > 6:
                        continue

                    relations.append(
                        SemanticRelation(
                            subject=subj,
                            predicate=pred,
                            object=obj,
                            is_negated=is_negated,
                            confidence=0.88,
                            provenance=sent[:60],
                        )
                    )

        return relations


global_relationship_extractor = RelationshipExtractor()
