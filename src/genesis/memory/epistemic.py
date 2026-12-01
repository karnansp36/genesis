"""Epistemic Intelligence System for Genesis.

Tracks evidence, provenance, confidence, uncertainty entropy, contradictions,
and validation status across four distinct epistemic tiers:
1. OBSERVATION: Raw perceptual or extracted evidence
2. HYPOTHESIS: Unverified conjectures and candidate theories
3. BELIEF: Tentative inferences supported by initial patterns
4. VALIDATED_KNOWLEDGE: Formally proven or experimentally validated facts
"""

from __future__ import annotations

import math
import time
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class EpistemicTier(str, Enum):
    """The four-tier epistemic validation hierarchy."""

    OBSERVATION = "observation"          # Raw data from external sources/tools
    HYPOTHESIS = "hypothesis"            # Unverified conjecture or candidate rule
    BELIEF = "belief"                    # Corroborated inference with confidence
    VALIDATED_KNOWLEDGE = "validated"    # Formally or experimentally confirmed knowledge


class EpistemicRecord(BaseModel):
    """A tracked assertion with complete epistemic provenance and uncertainty."""

    record_id: str
    subject: str
    predicate: str
    target: str
    tier: EpistemicTier
    confidence: float = 0.5  # 0.0 to 1.0
    uncertainty_entropy: float = 1.0  # Shannon entropy approximation
    evidence: list[dict[str, Any]] = Field(default_factory=list)
    provenance_chain: list[str] = Field(default_factory=list)
    dependencies: list[str] = Field(default_factory=list)
    validation_status: str = "pending"  # "pending", "confirmed", "falsified", "superseded"
    experimental_outcomes: list[dict[str, Any]] = Field(default_factory=list)
    created_at: float = Field(default_factory=time.time)
    updated_at: float = Field(default_factory=time.time)


class EpistemicTracker:
    """Manages knowledge validation state, evidence chains, and uncertainty metrics."""

    def __init__(self) -> None:
        self._records: dict[str, EpistemicRecord] = {}
        self._subject_index: dict[str, set[str]] = {}

    def _calc_entropy(self, p: float) -> float:
        """Calculate binary Shannon entropy for uncertainty tracking."""
        p_clamped = max(1e-6, min(1.0 - 1e-6, p))
        return -(p_clamped * math.log2(p_clamped) + (1.0 - p_clamped) * math.log2(1.0 - p_clamped))

    def record_observation(
        self,
        subject: str,
        predicate: str,
        target: str,
        source: str,
        raw_evidence: str = "",
    ) -> EpistemicRecord:
        """Log a new raw perceptual observation with initial evidence."""
        rec_id = f"obs_{subject}_{predicate}_{target}_{int(time.time() * 1000)}"
        conf = 0.60
        rec = EpistemicRecord(
            record_id=rec_id,
            subject=subject,
            predicate=predicate,
            target=target,
            tier=EpistemicTier.OBSERVATION,
            confidence=conf,
            uncertainty_entropy=self._calc_entropy(conf),
            evidence=[{"source": source, "excerpt": raw_evidence[:200], "timestamp": time.time()}],
            provenance_chain=[source],
            validation_status="observed",
        )
        self._store_record(rec)
        return rec

    def form_hypothesis(
        self,
        subject: str,
        predicate: str,
        target: str,
        rationale: str,
        parent_observation_ids: list[str] | None = None,
    ) -> EpistemicRecord:
        """Formulate a testable hypothesis derived from observations."""
        rec_id = f"hyp_{subject}_{predicate}_{target}_{int(time.time() * 1000)}"
        conf = 0.50
        rec = EpistemicRecord(
            record_id=rec_id,
            subject=subject,
            predicate=predicate,
            target=target,
            tier=EpistemicTier.HYPOTHESIS,
            confidence=conf,
            uncertainty_entropy=self._calc_entropy(conf),
            evidence=[{"type": "rationale", "content": rationale}],
            provenance_chain=parent_observation_ids or [],
            dependencies=parent_observation_ids or [],
            validation_status="untested_hypothesis",
        )
        self._store_record(rec)
        return rec

    def elevate_to_belief(
        self,
        record_id: str,
        corroborating_evidence: dict[str, Any],
        confidence_boost: float = 0.25,
    ) -> EpistemicRecord:
        """Elevate a hypothesis or observation to a corroborated belief."""
        rec = self._records.get(record_id)
        if not rec:
            raise KeyError(f"Epistemic record '{record_id}' not found.")

        rec.tier = EpistemicTier.BELIEF
        rec.confidence = min(0.90, rec.confidence + confidence_boost)
        rec.uncertainty_entropy = self._calc_entropy(rec.confidence)
        rec.evidence.append(corroborating_evidence)
        rec.validation_status = "corroborated_belief"
        rec.updated_at = time.time()
        return rec

    def promote_to_validated_knowledge(
        self,
        record_id: str,
        experimental_outcome: dict[str, Any],
    ) -> EpistemicRecord:
        """Promote an assertion to formally/experimentally validated knowledge."""
        rec = self._records.get(record_id)
        if not rec:
            raise KeyError(f"Epistemic record '{record_id}' not found.")

        rec.tier = EpistemicTier.VALIDATED_KNOWLEDGE
        rec.confidence = 0.99
        rec.uncertainty_entropy = self._calc_entropy(0.99)
        rec.experimental_outcomes.append(experimental_outcome)
        rec.validation_status = "experimentally_confirmed"
        rec.updated_at = time.time()
        return rec

    def invalidate_on_falsification(
        self,
        record_id: str,
        falsification_evidence: dict[str, Any],
    ) -> EpistemicRecord:
        """Mark an assertion as falsified and invalidate dependent records."""
        rec = self._records.get(record_id)
        if not rec:
            raise KeyError(f"Epistemic record '{record_id}' not found.")

        rec.confidence = 0.01
        rec.uncertainty_entropy = self._calc_entropy(0.01)
        rec.validation_status = "falsified"
        rec.evidence.append(falsification_evidence)
        rec.updated_at = time.time()

        # Invalidate dependent beliefs
        for other_id, other_rec in self._records.items():
            if record_id in other_rec.dependencies and other_rec.validation_status != "falsified":
                other_rec.validation_status = "dependency_invalidated"
                other_rec.confidence = max(0.1, other_rec.confidence * 0.5)
                other_rec.uncertainty_entropy = self._calc_entropy(other_rec.confidence)

        return rec

    def _store_record(self, record: EpistemicRecord) -> None:
        self._records[record.record_id] = record
        subj = record.subject.lower()
        if subj not in self._subject_index:
            self._subject_index[subj] = set()
        self._subject_index[subj].add(record.record_id)

    def get_records_by_tier(self, tier: EpistemicTier) -> list[EpistemicRecord]:
        """Filter records by epistemic tier."""
        return [r for r in self._records.values() if r.tier == tier]

    def get_epistemic_summary(self) -> dict[str, Any]:
        """Aggregate summary of epistemic state across all tiers."""
        counts = {tier.value: 0 for tier in EpistemicTier}
        for r in self._records.values():
            counts[r.tier.value] += 1

        avg_conf = (
            sum(r.confidence for r in self._records.values()) / len(self._records)
            if self._records
            else 0.0
        )

        return {
            "total_assertions": len(self._records),
            "tier_breakdown": counts,
            "average_confidence": round(avg_conf, 3),
            "validated_knowledge_count": counts[EpistemicTier.VALIDATED_KNOWLEDGE.value],
        }
