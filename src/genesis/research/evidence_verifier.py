"""Evidence Verification and Structured Research Engine (Section 5.2 & Priority 4).

Replaces generic finding generation with formal evidence extraction, cross-source
verification, contradiction detection, and multi-tier evidentiary classification:
- DIRECT_OBSERVATION: Concrete data observed directly by tools or perceptual sensors.
- SOURCE_CLAIM: Assertion made by an external reference or document.
- INFERRED_RELATIONSHIP: Logical or statistical derivation linking two concepts.
- HYPOTHESIS: Predictive proposition awaiting empirical falsification.
- VALIDATED_KNOWLEDGE: Corroborated, non-contradicted findings confirmed by tests.
- CONTRADICTORY_EVIDENCE: Conflicting data refuting an existing claim.
"""

from __future__ import annotations

from enum import Enum
import hashlib
import re
import time

from pydantic import BaseModel, Field


class EvidenceType(str, Enum):
    """Rigorous classification of research evidence (plan.md Priority 4)."""

    DIRECT_OBSERVATION = "direct_observation"
    SOURCE_CLAIM = "source_claim"
    INFERRED_RELATIONSHIP = "inferred_relationship"
    HYPOTHESIS = "hypothesis"
    VALIDATED_KNOWLEDGE = "validated_knowledge"
    CONTRADICTORY_EVIDENCE = "contradictory_evidence"


class EvidenceItem(BaseModel):
    """A structured, verifiable evidence unit with provenance and calibration."""

    evidence_id: str
    evidence_type: EvidenceType
    claim: str
    subject: str
    predicate: str = "asserts"
    object_target: str = ""
    source: str
    source_reliability: float = Field(default=0.8, ge=0.0, le=1.0)
    supporting_observations: list[str] = Field(default_factory=list)
    counter_evidence: list[str] = Field(default_factory=list)
    verified: bool = False
    verification_method: str = "unverified"
    timestamp: float = Field(default_factory=time.time)


class VerificationReport(BaseModel):
    """Result of cross-source evidence comparison and contradiction audit."""

    is_accepted: bool
    confidence_score: float
    supporting_count: int
    contradiction_count: int
    evidence_type: EvidenceType
    contradiction_details: list[str] = Field(default_factory=list)
    verification_rationale: str = ""


class EvidenceVerifier:
    """Performs rigorous cross-source corroboration and contradiction detection."""

    def __init__(self) -> None:
        self.evidence_pool: dict[str, EvidenceItem] = {}

    def _generate_id(self, claim: str, source: str) -> str:
        raw = f"{claim.strip().lower()}|{source.strip().lower()}"
        return f"ev_{hashlib.sha256(raw.encode()).hexdigest()[:12]}"

    def extract_evidence(
        self,
        text: str,
        source: str = "document",
        evidence_type: EvidenceType = EvidenceType.SOURCE_CLAIM,
        source_reliability: float = 0.8,
    ) -> list[EvidenceItem]:
        """Extract structured evidence propositions from ingested text."""
        items: list[EvidenceItem] = []
        raw_sentences = [s.strip() for s in re.split(r"[.!?]\s+", text) if len(s.strip()) > 8]
        clauses = []
        for s in raw_sentences:
            parts = re.split(r"\s+and\s+|;\s*", s)
            for p in parts:
                if len(p.strip()) > 5:
                    clauses.append(p.strip())

        # Invariant relation extractors: is_a, causes, requires, prevents
        rel_patterns = [
            (r"\b([a-zA-Z\s_-]+?)\s+(?:prevents|stops|inhibits)\s+([a-zA-Z\s_-]+)", "prevents"),
            (r"\b([a-zA-Z\s_-]+?)\s+(?:causes|leads to|results in|damages)\s+([a-zA-Z\s_-]+)", "causes"),
            (r"\b([a-zA-Z\s_-]+?)\s+(?:requires|depends on|needs)\s+([a-zA-Z\s_-]+)", "requires"),
            (r"\b([a-zA-Z\s_-]+?)\s+(?:is a|is an|are|refers to)\s+([a-zA-Z\s_-]+)", "is_a"),
        ]

        for clause in clauses:
            found_rel = False
            for pat, pred in rel_patterns:
                m = re.search(pat, clause, re.IGNORECASE)
                if m:
                    subj = m.group(1).strip()
                    obj = m.group(2).strip()
                    ev_id = self._generate_id(clause, source)
                    item = EvidenceItem(
                        evidence_id=ev_id,
                        evidence_type=evidence_type,
                        claim=clause,
                        subject=subj,
                        predicate=pred,
                        object_target=obj,
                        source=source,
                        source_reliability=source_reliability,
                        supporting_observations=[clause],
                    )
                    items.append(item)
                    self.evidence_pool[ev_id] = item
                    found_rel = True
                    break

            if not found_rel:
                # Capture as generalized descriptive claim
                ev_id = self._generate_id(clause, source)
                tokens = clause.split()
                subj = tokens[0] if tokens else "subject"
                item = EvidenceItem(
                    evidence_id=ev_id,
                    evidence_type=evidence_type,
                    claim=clause,
                    subject=subj,
                    predicate="describes",
                    object_target=clause,
                    source=source,
                    source_reliability=source_reliability,
                    supporting_observations=[clause],
                )
                items.append(item)
                self.evidence_pool[ev_id] = item

        return items

    def verify_hypothesis(
        self,
        candidate_claim: str,
        subject: str,
        predicate: str,
        object_target: str,
        evidence_subset: list[EvidenceItem] | None = None,
    ) -> VerificationReport:
        """Compare candidate claim against accumulated evidence to accept or refute."""
        pool = evidence_subset if evidence_subset is not None else list(self.evidence_pool.values())

        supporting: list[EvidenceItem] = []
        contradicting: list[EvidenceItem] = []

        # Predicate opposition axioms
        opposing_predicates = {
            "causes": {"prevents", "inhibits", "stops"},
            "prevents": {"causes", "enables", "leads to"},
            "is_a": {"is_not_a", "excludes"},
            "requires": {"independent_of", "excludes"},
        }

        subj_norm = subject.lower().strip()
        obj_norm = object_target.lower().strip()

        for item in pool:
            i_subj = item.subject.lower().strip()
            i_obj = item.object_target.lower().strip()

            # Exact or token-overlap match on entities
            if (subj_norm in i_subj or i_subj in subj_norm) and (obj_norm in i_obj or i_obj in obj_norm):
                # Check predicate compatibility
                if item.predicate == predicate:
                    supporting.append(item)
                elif item.predicate in opposing_predicates.get(predicate, set()):
                    contradicting.append(item)
                elif "not" in item.claim.lower() and "not" not in candidate_claim.lower():
                    contradicting.append(item)
                else:
                    # Uncorrelated predicate
                    pass

        support_count = len(supporting)
        contra_count = len(contradicting)

        # Calculate calibrated confidence
        if support_count == 0 and contra_count == 0:
            return VerificationReport(
                is_accepted=False,
                confidence_score=0.40,
                supporting_count=0,
                contradiction_count=0,
                evidence_type=EvidenceType.HYPOTHESIS,
                verification_rationale="No direct supporting or contradicting evidence found; remains unconfirmed hypothesis.",
            )

        if contra_count > 0 and support_count == 0:
            return VerificationReport(
                is_accepted=False,
                confidence_score=0.10,
                supporting_count=0,
                contradiction_count=contra_count,
                evidence_type=EvidenceType.CONTRADICTORY_EVIDENCE,
                contradiction_details=[c.claim for c in contradicting],
                verification_rationale=f"Directly refuted by {contra_count} contradicting evidence items.",
            )

        # Weighted confidence calculation
        avg_support_reliability = (
            sum(s.source_reliability for s in supporting) / max(1, support_count)
        )
        conf = min(0.98, avg_support_reliability * (1.0 - (contra_count * 0.4)))

        if contra_count > 0:
            return VerificationReport(
                is_accepted=False,
                confidence_score=conf,
                supporting_count=support_count,
                contradiction_count=contra_count,
                evidence_type=EvidenceType.CONTRADICTORY_EVIDENCE,
                contradiction_details=[c.claim for c in contradicting],
                verification_rationale="Evidence conflict detected. Multiple sources offer contradictory relations.",
            )

        # Corroborated with zero contradictions
        is_acc = conf >= 0.70
        ev_type = EvidenceType.VALIDATED_KNOWLEDGE if is_acc else EvidenceType.SOURCE_CLAIM
        return VerificationReport(
            is_accepted=is_acc,
            confidence_score=conf,
            supporting_count=support_count,
            contradiction_count=0,
            evidence_type=ev_type,
            verification_rationale=f"Corroborated across {support_count} consistent sources with zero contradictions.",
        )


global_evidence_verifier = EvidenceVerifier()
