"""Event Frame and Cognitive Semantic Representation for Genesis.

Implements deep semantic structure representing events, participants, tense,
polarity, modality, discourse intent, and confidence without hardcoding sentences.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any
from genesis.communication.generation.grammar import IRREGULAR_VERBS

PAST_VERB_FORMS = frozenset(
    {forms["past"] for forms in IRREGULAR_VERBS.values() if "past" in forms}
    | {"did", "was", "were", "had", "yesterday", "ago", "last", "earlier", "previously"}
)


class SemanticPolarity(str, Enum):
    POSITIVE = "positive"
    NEGATIVE = "negative"
    UNCERTAIN = "uncertain"


class GrammaticalTense(str, Enum):
    PRESENT = "present"
    PAST = "past"
    FUTURE = "future"
    HABITUAL = "habitual"
    UNKNOWN = "unknown"


@dataclass
class TemporalReference:
    """Temporal anchoring for events."""

    tense: GrammaticalTense = GrammaticalTense.PRESENT
    expression: str = ""
    aspect: str = "simple"  # simple, continuous, perfect


@dataclass
class EventFrame:
    """A structured cognitive representation of an event or proposition."""

    action: str  # Verb lemma (e.g. 'eat', 'speak', 'explore')
    agent: str = "speaker"  # Subject entity (e.g. 'speaker', 'user', 'genesis', 'boy')
    object_target: str = ""  # Direct object or topic (e.g. 'rice', 'machine learning')
    recipient: str = ""  # Indirect object / beneficiary
    temporal: TemporalReference = field(default_factory=TemporalReference)
    polarity: SemanticPolarity = SemanticPolarity.POSITIVE
    modality: str = "indicative"  # indicative, interrogative, conditional, imperative
    is_question: bool = False
    question_type: str | None = None  # 'what', 'who', 'yes_no', None
    confidence: float = 0.90
    source_attribution: str = "user_statement"  # user_statement, memory_retrieval, empirical_research
    context_tags: list[str] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        """Convert event frame to a clean serializable dictionary."""
        return {
            "action": self.action,
            "agent": self.agent,
            "object": self.object_target,
            "recipient": self.recipient,
            "temporal_reference": {
                "tense": self.temporal.tense.value,
                "expression": self.temporal.expression,
                "aspect": self.temporal.aspect,
            },
            "polarity": self.polarity.value,
            "modality": self.modality,
            "is_question": self.is_question,
            "question_type": self.question_type,
            "confidence": self.confidence,
            "source": self.source_attribution,
        }

    @classmethod
    def from_analysis(cls, tokens: list[str], subject: str | None, predicate: str | None, objects: list[str], is_question: bool = False, q_word: str | None = None) -> EventFrame:
        """Construct an EventFrame from linguistic analysis components."""
        tokens_lower = [t.lower() for t in tokens]

        # Determine agent/subject
        agent = subject or "unknown"
        if agent in {"i", "me", "my"}:
            agent = "speaker"
        elif agent in {"you", "your"}:
            agent = "addressee"

        # Determine action
        action = (predicate or "state").lower()

        # Determine polarity
        polarity = SemanticPolarity.NEGATIVE if any(neg in tokens_lower for neg in {"not", "n't", "never", "no", "nothing", "didn't", "don't", "cannot"}) else SemanticPolarity.POSITIVE

        # Determine tense
        tense = GrammaticalTense.PRESENT
        temporal_expr = ""
        future_markers = {"will", "shall", "tomorrow", "soon", "later"}

        is_past = any(
            w in PAST_VERB_FORMS or (w.endswith("ed") and len(w) > 4)
            for w in tokens_lower
        )
        if is_past:
            tense = GrammaticalTense.PAST
            for p in ["yesterday", "last night", "last week", "earlier"]:
                if p in " ".join(tokens_lower):
                    temporal_expr = p
        elif any(w in tokens_lower for w in future_markers):
            tense = GrammaticalTense.FUTURE

        obj_target = objects[0] if objects else ""

        return cls(
            action=action,
            agent=agent,
            object_target=obj_target,
            temporal=TemporalReference(tense=tense, expression=temporal_expr),
            polarity=polarity,
            modality="interrogative" if is_question else "indicative",
            is_question=is_question,
            question_type=q_word,
            confidence=0.88,
            source_attribution="user_statement",
        )
