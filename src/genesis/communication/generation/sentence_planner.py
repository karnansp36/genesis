"""CCS Sentence & Discourse Planner (Subsystem 10 & 11: NLG).

Plans communicative discourse structure, selects discourse markers, and organizes
conceptual claims into coherent multi-sentence logical sequences.
"""

from __future__ import annotations

from enum import Enum
from typing import Any
from pydantic import BaseModel, Field


class DiscourseRelation(str, Enum):
    """Rhetorical Structure Theory (RST) discourse relations."""

    ELABORATION = "elaboration"
    CONTRAST = "contrast"
    CAUSE_EFFECT = "cause_effect"
    ANALOGY = "analogy"
    EVIDENCE = "evidence"
    SUMMARY = "summary"
    CLARIFICATION = "clarification"


class SentencePlan(BaseModel):
    """Structure plan for a single communicative sentence."""

    relation: DiscourseRelation
    discourse_marker: str = ""
    core_assertion: str
    tone: str = "objective"  # objective, intuitive, empathetic, introspective
    metadata: dict[str, Any] = Field(default_factory=dict)


class SentencePlanner:
    """Plans coherent discourse progression from conceptual propositions."""

    DISCOURSE_MARKERS = {
        DiscourseRelation.ELABORATION: ["Specifically,", "Furthermore,", "In addition,", "Beyond that,"],
        DiscourseRelation.CONTRAST: ["In contrast,", "However,", "On the other hand,", "Unlike traditional approaches,"],
        DiscourseRelation.CAUSE_EFFECT: ["As a result,", "Consequently,", "Because of this,", "This enables"],
        DiscourseRelation.ANALOGY: ["In everyday terms,", "Think of it like", "To put it simply,", "A helpful comparison is"],
        DiscourseRelation.EVIDENCE: ["Recent research indicates that", "Based on verified empirical evidence,", "Observations show that"],
        DiscourseRelation.SUMMARY: ["In summary,", "Ultimately,", "To bring it together,"],
        DiscourseRelation.CLARIFICATION: ["To clarify,", "In other words,", "More plainly,"],
    }

    def __init__(self) -> None:
        pass

    def plan(
        self,
        claims: list[str],
        primary_relation: DiscourseRelation = DiscourseRelation.ELABORATION,
        include_analogy: bool = False,
    ) -> list[SentencePlan]:
        """Convert a list of raw propositions into an ordered discourse sentence plan."""
        plans: list[SentencePlan] = []

        for i, claim in enumerate(claims):
            clean_claim = claim.strip()
            if not clean_claim:
                continue

            if i == 0:
                # Topic sentence (no initial discourse connective)
                plans.append(
                    SentencePlan(
                        relation=DiscourseRelation.ELABORATION,
                        discourse_marker="",
                        core_assertion=clean_claim,
                    )
                )
            elif i == 1 and include_analogy:
                plans.append(
                    SentencePlan(
                        relation=DiscourseRelation.ANALOGY,
                        discourse_marker="Think of it like",
                        core_assertion=clean_claim,
                        tone="intuitive",
                    )
                )
            else:
                marker = self.DISCOURSE_MARKERS[primary_relation][i % len(self.DISCOURSE_MARKERS[primary_relation])]
                plans.append(
                    SentencePlan(
                        relation=primary_relation,
                        discourse_marker=marker,
                        core_assertion=clean_claim,
                    )
                )

        return plans


global_sentence_planner = SentencePlanner()
