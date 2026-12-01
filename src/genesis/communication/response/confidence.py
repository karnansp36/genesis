"""CCS Epistemic Confidence Evaluator (Subsystem 8 & 12).

Calculates formal epistemic certainty for knowledge assertions and responses,
calibrating confidence based on empirical verification, source consensus, and contradiction checks.
"""

from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field


class EpistemicScore(BaseModel):
    """Calculated epistemic certainty report."""

    confidence: float = 0.5  # 0.0 (total unknown) to 1.0 (empirically proven)
    certainty_level: str = "moderate"  # speculative, tentative, moderate, high, verified
    supporting_evidence_count: int = 0
    contradictions_detected: int = 0
    source_reliability: float = 0.5
    epistemic_rationale: str = ""
    factors: dict[str, Any] = Field(default_factory=dict)


class ConfidenceEvaluator:
    """Evaluates epistemic confidence and flags unwarranted certainty or hallucination risks."""

    def __init__(self) -> None:
        pass

    def evaluate(
        self,
        supporting_sources: int = 1,
        source_reliability: float = 0.8,
        contradictions: int = 0,
        is_empirically_verified: bool = False,
    ) -> EpistemicScore:
        """Compute calibrated epistemic confidence score."""
        # Baseline confidence from source count and reliability
        base = min(1.0, 0.4 + (0.15 * min(supporting_sources, 4))) * source_reliability

        # Penalize for detected contradictions
        if contradictions > 0:
            penalty = 0.35 * contradictions
            base = max(0.1, base - penalty)

        # Boost if verified through empirical sandbox execution or mathematical check
        if is_empirically_verified:
            base = min(0.99, base + 0.25)

        # Categorize certainty level
        if base >= 0.90:
            level = "verified"
        elif base >= 0.75:
            level = "high"
        elif base >= 0.50:
            level = "moderate"
        elif base >= 0.30:
            level = "tentative"
        else:
            level = "speculative"

        rationale = (
            f"Evaluated with {supporting_sources} supporting sources (reliability: {source_reliability:.2f}) "
            f"and {contradictions} contradictions. Verification: {is_empirically_verified}."
        )

        return EpistemicScore(
            confidence=round(base, 3),
            certainty_level=level,
            supporting_evidence_count=supporting_sources,
            contradictions_detected=contradictions,
            source_reliability=source_reliability,
            epistemic_rationale=rationale,
            factors={
                "base_score": base,
                "is_empirically_verified": is_empirically_verified,
            },
        )


global_confidence_evaluator = ConfidenceEvaluator()
ConfidenceManager = ConfidenceEvaluator

