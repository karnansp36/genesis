"""Unit tests for Evidence Verification Engine (Priority 4)."""

import pytest
from genesis.research.evidence_verifier import (
    EvidenceVerifier,
    EvidenceType,
)


@pytest.fixture
def verifier():
    return EvidenceVerifier()


def test_extract_evidence_relations(verifier):
    sample_text = (
        "Supervised learning requires labeled training data. "
        "Overfitting prevents model generalization to unseen test sets. "
        "Regularization is a technique that penalizes excessive complexity."
    )
    items = verifier.extract_evidence(sample_text, source="ml_handbook.pdf")
    assert len(items) >= 3

    predicates = {item.predicate for item in items}
    assert "requires" in predicates or "prevents" in predicates or "is_a" in predicates


def test_verify_hypothesis_corroboration(verifier):
    text = "Photosynthesis causes oxygen release into the atmosphere."
    verifier.extract_evidence(text, source="botany_journal_a")

    report = verifier.verify_hypothesis(
        candidate_claim="Photosynthesis produces oxygen",
        subject="Photosynthesis",
        predicate="causes",
        object_target="oxygen release",
    )
    assert report.is_accepted is True
    assert report.supporting_count >= 1
    assert report.contradiction_count == 0
    assert report.evidence_type == EvidenceType.VALIDATED_KNOWLEDGE


def test_verify_hypothesis_contradiction(verifier):
    text = "Smoking inhibits lung function and causes tissue degradation."
    verifier.extract_evidence(text, source="medical_registry")

    # Contradicting claim
    report = verifier.verify_hypothesis(
        candidate_claim="Smoking enhances lung function",
        subject="Smoking",
        predicate="causes",
        object_target="lung function",
    )
    assert report.is_accepted is False
    assert report.contradiction_count >= 1
    assert report.evidence_type == EvidenceType.CONTRADICTORY_EVIDENCE
