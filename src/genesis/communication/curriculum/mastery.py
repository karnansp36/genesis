"""Rigorous Multi-Stage Mastery Engine for Genesis/AURA.

Replaces binary completion with a 6-stage cognitive state machine:
DISCOVERED ➔ LEARNING ➔ PRACTICING ➔ VALIDATING ➔ MASTERED ➔ NEEDS_REVIEW

Mastery requires:
1. Sufficient validated knowledge (minimum verified relations & facts).
2. Correct concept relationships (zero unresolved contradictions).
3. Successful practical exercises (>= 80% pass rate).
4. Generalization to unseen/held-out examples (>= 80% score).
5. Zero critical contradictions in semantic memory.
"""

from __future__ import annotations

import time
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class MasteryState(str, Enum):
    """The 6 progressive stages of genuine learning mastery."""

    DISCOVERED = "discovered"      # Identified as a learning goal or topic
    LEARNING = "learning"          # Ingesting definitions, senses, and triples
    PRACTICING = "practicing"      # Executing practical exercises and sentence construction
    VALIDATING = "validating"      # Testing against unseen, held-out examples
    MASTERED = "mastered"          # Passed all quantitative verification & generalization gates
    NEEDS_REVIEW = "needs_review"  # Regressed or encountered unresolved contradiction


class ModuleMasteryRecord(BaseModel):
    """Audit trail and quantitative metrics of curriculum module mastery."""

    module_id: int
    title: str
    state: MasteryState = MasteryState.DISCOVERED
    facts_validated: int = 0
    words_mastered: int = 0
    exercise_pass_rate: float = 0.0
    generalization_score: float = 0.0
    unresolved_contradictions_count: int = 0
    transition_history: list[dict[str, Any]] = Field(default_factory=list)
    last_evaluated_at: float = Field(default_factory=time.time)


class MasteryEvaluationEngine:
    """Evaluates whether a curriculum module satisfies the 5 rigorous mastery gates."""

    MIN_VALIDATED_FACTS: int = 3
    MIN_MASTERED_WORDS: int = 1
    MIN_EXERCISE_PASS_RATE: float = 0.80
    MIN_GENERALIZATION_SCORE: float = 0.80

    def evaluate_state(
        self,
        facts_count: int,
        words_count: int,
        exercise_pass_rate: float,
        generalization_score: float,
        contradictions_count: int = 0,
        current_state: MasteryState = MasteryState.DISCOVERED,
    ) -> tuple[MasteryState, str]:
        """Compute the next state based on quantitative evidence."""
        # 1. Contradiction gate: immediate demotion to NEEDS_REVIEW
        if contradictions_count > 0:
            return MasteryState.NEEDS_REVIEW, f"Demoted: {contradictions_count} unresolved critical contradictions."

        # 2. Check DISCOVERED -> LEARNING
        if facts_count == 0 and words_count == 0:
            return MasteryState.DISCOVERED, "No validated facts or vocabulary acquired yet."

        if facts_count < self.MIN_VALIDATED_FACTS or words_count < self.MIN_MASTERED_WORDS:
            return MasteryState.LEARNING, f"In learning: {facts_count}/{self.MIN_VALIDATED_FACTS} facts, {words_count}/{self.MIN_MASTERED_WORDS} words."

        # 3. Check LEARNING -> PRACTICING
        if exercise_pass_rate < self.MIN_EXERCISE_PASS_RATE:
            return MasteryState.PRACTICING, f"In practice: exercise pass rate {exercise_pass_rate * 100:.1f}% (required {self.MIN_EXERCISE_PASS_RATE * 100:.0f}%)."

        # 4. Check PRACTICING -> VALIDATING
        if generalization_score < self.MIN_GENERALIZATION_SCORE:
            return MasteryState.VALIDATING, f"In validation: held-out generalization score {generalization_score * 100:.1f}% (required {self.MIN_GENERALIZATION_SCORE * 100:.0f}%)."

        # 5. All gates satisfied -> MASTERED
        return MasteryState.MASTERED, "MASTERED: All 5 quantitative verification and generalization gates passed."
