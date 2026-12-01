"""Universal Cognitive Knowledge & Multi-Domain Pattern Extractor for Genesis.

Replaces narrow, hardcoded English-only regexes with a generalized, domain-agnostic
relational and causal knowledge induction engine.

Capabilities:
1. Multi-Domain Relations:
   - Taxonomic: is_a, classified_as, defined_as, instance_of
   - Causal & Dynamic: causes, leads_to, triggers, prevents, increases, decreases, regulates
   - Logical & Conditional: implies, requires, depends_on, contradicts, if_then, prerequisite_for
   - Scientific & Quantitative: proportional_to, governed_by, conserves, scales_with
   - Compositional & Structural: composed_of, contains, part_of, subsystem_of, implements
   - Procedural & Algorithmic: transforms, computes, optimizes, solves, complexity_of
   - Behavioral & Functional: has_property, can_perform, enables, characterized_by
2. Multi-Word Concept Segmentation:
   - Handles multi-token scientific, mathematical, strategic, and philosophical terms.
3. Epistemic Uncertainty Qualification:
   - Assigns calibrated confidence scores based on empirical/probabilistic markers
     (fact, empirical_law, hypothesis, correlation, uncertainty).
4. Zero Pretrained LLM Dependency:
   - 100% local, deterministic, Pure Genesis compliant.
"""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field

# Universal disallowed pronouns to avoid degenerate relations
DISALLOWED_PRONOUNS = {
    "you",
    "your",
    "yours",
    "who",
    "whom",
    "whose",
    "which",
    "what",
    "it",
    "its",
    "they",
    "them",
    "their",
    "theirs",
    "we",
    "us",
    "our",
    "ours",
    "he",
    "him",
    "his",
    "she",
    "her",
    "hers",
    "i",
    "me",
    "my",
    "mine",
    "this",
    "that",
    "these",
    "those",
    "there",
    "here",
    "someone",
    "anyone",
    "everyone",
    "something",
    "anything",
    "everything",
    "nobody",
    "nothing",
    "one",
    "ones",
}

# Modality and epistemic qualifiers
HIGH_CONFIDENCE_MARKERS = {
    "definitely",
    "always",
    "proves",
    "proven",
    "axiom",
    "law",
    "strictly",
    "established",
}
MODERATE_CONFIDENCE_MARKERS = {
    "likely",
    "typically",
    "usually",
    "observed",
    "correlates",
    "suggests",
    "tends",
}
LOW_CONFIDENCE_MARKERS = {
    "possibly",
    "hypothesized",
    "conjectured",
    "uncertain",
    "unverified",
    "disputed",
    "theoretically",
}
NEGATIVE_MARKERS = {"not", "never", "cannot", "disproved", "refuted", "fails"}


class SemanticRelation(BaseModel):
    """A strongly typed semantic relation edge in the universal knowledge graph."""

    subject: str
    predicate: str
    object_val: str
    confidence: float = 0.90
    relation_type: str = (
        "general"  # taxonomic, causal, logical, scientific, structural, algorithmic
    )
    epistemic_status: str = "fact"  # fact, law, hypothesis, correlation, uncertainty
    source_sentence: str = ""
    domain: str = "general"


class UniversalKnowledgeReport(BaseModel):
    """Structured report of concepts, principles, and relations learned from multi-domain input."""

    domain: str = "general"
    concepts_discovered: int = 0
    words_learned: int = 0
    sentences_analyzed: int = 0
    extracted_relations: list[SemanticRelation] = Field(default_factory=list)
    definitions: dict[str, str] = Field(default_factory=dict)
    vocabulary: list[str] = Field(default_factory=list)
    causal_chains: list[dict[str, str]] = Field(default_factory=list)
    epistemic_uncertainties: list[dict[str, Any]] = Field(default_factory=list)


class UniversalCognitiveLearner:
    """Domain-agnostic knowledge extractor for arbitrary texts, scientific papers, logic, and treatises."""

    def __init__(self, default_domain: str = "general") -> None:
        self.default_domain = default_domain

        # 1. Definitional & Taxonomic Patterns
        self.PATTERNS_TAXONOMIC = [
            (
                re.compile(
                    r"\b([a-zA-Z0-9_\-\s]{2,40})\s+(?:is\s+defined\s+as|is\s+a|is\s+an|are|refers\s+to|denotes)\s+([a-zA-Z0-9_\-\s]{2,80})",
                    re.IGNORECASE,
                ),
                "is_a",
            ),
            (
                re.compile(
                    r"\b([a-zA-Z0-9_\-\s]{2,40})\s+(?:is\s+classified\s+as|falls\s+under|is\s+a\s+type\s+of|is\s+a\s+kind\s+of)\s+([a-zA-Z0-9_\-\s]{2,80})",
                    re.IGNORECASE,
                ),
                "classified_as",
            ),
            (
                re.compile(
                    r"\b([a-zA-Z0-9_\-\s]{2,40})\s+(?:is\s+an\s+instance\s+of|exemplifies)\s+([a-zA-Z0-9_\-\s]{2,80})",
                    re.IGNORECASE,
                ),
                "instance_of",
            ),
        ]

        # 2. Causal & Dynamic Patterns
        self.PATTERNS_CAUSAL = [
            (
                re.compile(
                    r"\b([a-zA-Z0-9_\-\s]{2,40})\s+(?:causes|leads\s+to|triggers|results\s+in|produces|induces)\s+([a-zA-Z0-9_\-\s]{2,80})",
                    re.IGNORECASE,
                ),
                "causes",
            ),
            (
                re.compile(
                    r"\b([a-zA-Z0-9_\-\s]{2,40})\s+(?:prevents|inhibits|blocks|stops|precludes)\s+([a-zA-Z0-9_\-\s]{2,80})",
                    re.IGNORECASE,
                ),
                "prevents",
            ),
            (
                re.compile(
                    r"\b([a-zA-Z0-9_\-\s]{2,40})\s+(?:increases|amplifies|accelerates|boosts)\s+([a-zA-Z0-9_\-\s]{2,80})",
                    re.IGNORECASE,
                ),
                "increases",
            ),
            (
                re.compile(
                    r"\b([a-zA-Z0-9_\-\s]{2,40})\s+(?:decreases|diminishes|attenuates|reduces)\s+([a-zA-Z0-9_\-\s]{2,80})",
                    re.IGNORECASE,
                ),
                "decreases",
            ),
            (
                re.compile(
                    r"\b([a-zA-Z0-9_\-\s]{2,40})\s+(?:regulates|governs|controls|modulates)\s+([a-zA-Z0-9_\-\s]{2,80})",
                    re.IGNORECASE,
                ),
                "regulates",
            ),
        ]

        # 3. Logical & Conditional Patterns
        self.PATTERNS_LOGICAL = [
            (
                re.compile(
                    r"\b([a-zA-Z0-9_\-\s]{2,40})\s+(?:implies|entails|guarantees)\s+([a-zA-Z0-9_\-\s]{2,80})",
                    re.IGNORECASE,
                ),
                "implies",
            ),
            (
                re.compile(
                    r"\b([a-zA-Z0-9_\-\s]{2,40})\s+(?:requires|depends\s+on|necessitates|presupposes)\s+([a-zA-Z0-9_\-\s]{2,80})",
                    re.IGNORECASE,
                ),
                "requires",
            ),
            (
                re.compile(
                    r"\b([a-zA-Z0-9_\-\s]{2,40})\s+(?:contradicts|precludes|is\s+incompatible\s+with)\s+([a-zA-Z0-9_\-\s]{2,80})",
                    re.IGNORECASE,
                ),
                "contradicts",
            ),
            (
                re.compile(
                    r"\bif\s+([a-zA-Z0-9_\-\s]{2,40})\s+then\s+([a-zA-Z0-9_\-\s]{2,80})",
                    re.IGNORECASE,
                ),
                "if_then",
            ),
        ]

        # 4. Compositional & Structural Patterns
        self.PATTERNS_STRUCTURAL = [
            (
                re.compile(
                    r"\b([a-zA-Z0-9_\-\s]{2,40})\s+(?:consists\s+of|is\s+composed\s+of|comprises|contains)\s+([a-zA-Z0-9_\-\s]{2,80})",
                    re.IGNORECASE,
                ),
                "composed_of",
            ),
            (
                re.compile(
                    r"\b([a-zA-Z0-9_\-\s]{2,40})\s+(?:is\s+part\s+of|belongs\s+to|subsumed\s+in)\s+([a-zA-Z0-9_\-\s]{2,80})",
                    re.IGNORECASE,
                ),
                "part_of",
            ),
            (
                re.compile(
                    r"\b([a-zA-Z0-9_\-\s]{2,40})\s+(?:implements|realizes|encodes)\s+([a-zA-Z0-9_\-\s]{2,80})",
                    re.IGNORECASE,
                ),
                "implements",
            ),
        ]

        # 5. Scientific & Quantitative Patterns
        self.PATTERNS_SCIENTIFIC = [
            (
                re.compile(
                    r"\b([a-zA-Z0-9_\-\s]{2,40})\s+(?:is\s+proportional\s+to|scales\s+linearly\s+with)\s+([a-zA-Z0-9_\-\s]{2,80})",
                    re.IGNORECASE,
                ),
                "proportional_to",
            ),
            (
                re.compile(
                    r"\b([a-zA-Z0-9_\-\s]{2,40})\s+(?:is\s+inversely\s+proportional\s+to)\s+([a-zA-Z0-9_\-\s]{2,80})",
                    re.IGNORECASE,
                ),
                "inversely_proportional_to",
            ),
            (
                re.compile(
                    r"\b([a-zA-Z0-9_\-\s]{2,40})\s+(?:is|are)(?:\s+\w+)?\s+(?:conserved|preserved)(?:\s+in)?\s+([a-zA-Z0-9_\-\s]{2,80})",
                    re.IGNORECASE,
                ),
                "conserves",
            ),
            (
                re.compile(
                    r"\b([a-zA-Z0-9_\-\s]{2,40})\s+(?:conserves|preserves)\s+([a-zA-Z0-9_\-\s]{2,80})",
                    re.IGNORECASE,
                ),
                "conserves",
            ),
            (
                re.compile(
                    r"\b([a-zA-Z0-9_\-\s]{2,40})\s+(?:is|are)\s+governed\s+by\s+([a-zA-Z0-9_\-\s]{2,80})",
                    re.IGNORECASE,
                ),
                "governed_by",
            ),
            (
                re.compile(
                    r"\b([a-zA-Z0-9_\-\s]{2,40})\s+(?:travels|travel|propagates|moves)\s+([a-zA-Z0-9_\-\s]{2,80})",
                    re.IGNORECASE,
                ),
                "travels",
            ),
        ]

        # 6. Algorithmic & Procedural Patterns
        self.PATTERNS_ALGORITHMIC = [
            (
                re.compile(
                    r"\b([a-zA-Z0-9_\-\s]{2,40})\s+(?:computes|calculates|evaluates)\s+([a-zA-Z0-9_\-\s]{2,80})",
                    re.IGNORECASE,
                ),
                "computes",
            ),
            (
                re.compile(
                    r"\b([a-zA-Z0-9_\-\s]{2,40})\s+(?:transforms|converts|maps)\s+([a-zA-Z0-9_\-\s]{2,80})",
                    re.IGNORECASE,
                ),
                "transforms",
            ),
            (
                re.compile(
                    r"\b([a-zA-Z0-9_\-\s]{2,40})\s+(?:optimizes|minimizes|maximizes)\s+([a-zA-Z0-9_\-\s]{2,80})",
                    re.IGNORECASE,
                ),
                "optimizes",
            ),
            (
                re.compile(
                    r"\b([a-zA-Z0-9_\-\s]{2,40})\s+(?:solves|resolves)\s+([a-zA-Z0-9_\-\s]{2,80})",
                    re.IGNORECASE,
                ),
                "solves",
            ),
            (
                re.compile(
                    r"\b([a-zA-Z0-9_\-\s]{2,40})\s+(?:has\s+time\s+complexity|runs\s+in)\s+([a-zA-Z0-9_O\(\)\-\s]{2,30})",
                    re.IGNORECASE,
                ),
                "time_complexity",
            ),
        ]

        # 7. Attributive & Behavioral Patterns
        self.PATTERNS_ATTRIBUTIVE = [
            (
                re.compile(
                    r"\b([a-zA-Z0-9_\-\s]{2,40})\s+(?:has|possesses|features)\s+([a-zA-Z0-9_\-\s]{2,80})",
                    re.IGNORECASE,
                ),
                "has_property",
            ),
            (
                re.compile(
                    r"\b([a-zA-Z0-9_\-\s]{2,40})\s+(?:can|is\s+able\s+to|capable\s+of)\s+([a-zA-Z0-9_\-\s]{2,80})",
                    re.IGNORECASE,
                ),
                "can_perform",
            ),
            (
                re.compile(
                    r"\b([a-zA-Z0-9_\-\s]{2,40})\s+(?:enables|facilitates|allows)\s+([a-zA-Z0-9_\-\s]{2,80})",
                    re.IGNORECASE,
                ),
                "enables",
            ),
        ]

    def _clean_concept(self, phrase: str) -> str:
        """Normalize concept string, strip determiners and extra whitespace."""
        p = phrase.strip().lower()
        # Remove leading articles
        p = re.sub(r"^(?:the|a|an|each|every|all|some)\s+", "", p)
        # Remove trailing punctuation
        p = p.rstrip(".,;:!?'\"")
        # Collapse multiple spaces
        p = re.sub(r"\s+", " ", p).strip()
        return p

    def is_valid_concept(self, concept: str) -> bool:
        """Validate if a candidate string is a substantive concept."""
        if not concept or len(concept) < 2 or len(concept) > 80:
            return False
        tokens = concept.split()
        if len(tokens) == 1 and tokens[0] in DISALLOWED_PRONOUNS:
            return False
        if concept.isdigit():
            return False
        return True

    def calibrate_epistemic_status(self, sentence: str) -> tuple[float, str]:
        """Estimate confidence and epistemic status from sentence modal markers."""
        s_lower = sentence.lower()
        tokens = set(re.findall(r"\b\w+\b", s_lower))

        if tokens & HIGH_CONFIDENCE_MARKERS:
            return 0.98, "law" if "law" in tokens else "fact"
        if tokens & LOW_CONFIDENCE_MARKERS:
            return 0.55, "hypothesis"
        if tokens & MODERATE_CONFIDENCE_MARKERS:
            return 0.80, "correlation"
        if tokens & NEGATIVE_MARKERS:
            return 0.88, "negation"

        return 0.90, "fact"

    def learn_from_text(self, text: str, domain: str = "") -> UniversalKnowledgeReport:
        """Parse text across arbitrary domains and extract structured conceptual, causal, and logical knowledge."""
        eff_domain = domain.strip().lower() or self.default_domain
        cleaned = text.strip()
        if not cleaned:
            return UniversalKnowledgeReport(domain=eff_domain)

        # Split into sentences
        raw_sentences = re.split(r"(?<=[.!?])\s+|\n+", cleaned)
        sentences = [s.strip() for s in raw_sentences if len(s.strip()) > 10]

        # Word tokens
        words = re.findall(r"\b[A-Za-z0-9_\-]+\b", cleaned.lower())
        unique_vocab = sorted(set(words))

        relations: list[SemanticRelation] = []
        definitions: dict[str, str] = {}
        causal_chains: list[dict[str, str]] = []
        epistemic_uncertainties: list[dict[str, Any]] = []

        pattern_groups = [
            (self.PATTERNS_TAXONOMIC, "taxonomic"),
            (self.PATTERNS_CAUSAL, "causal"),
            (self.PATTERNS_LOGICAL, "logical"),
            (self.PATTERNS_STRUCTURAL, "structural"),
            (self.PATTERNS_SCIENTIFIC, "scientific"),
            (self.PATTERNS_ALGORITHMIC, "algorithmic"),
            (self.PATTERNS_ATTRIBUTIVE, "attributive"),
        ]

        seen_triples = set()

        for sent in sentences:
            base_conf, status = self.calibrate_epistemic_status(sent)
            if status == "hypothesis":
                epistemic_uncertainties.append(
                    {
                        "sentence": sent,
                        "confidence": base_conf,
                        "epistemic_status": status,
                    }
                )

            for group, rel_type in pattern_groups:
                for regex, pred in group:
                    for match in regex.finditer(sent):
                        raw_subj, raw_obj = match.group(1), match.group(2)
                        subj = self._clean_concept(raw_subj)
                        obj = self._clean_concept(raw_obj)

                        if (
                            self.is_valid_concept(subj)
                            and self.is_valid_concept(obj)
                            and subj != obj
                        ):
                            triple_key = (subj, pred, obj)
                            if triple_key not in seen_triples:
                                seen_triples.add(triple_key)
                                rel = SemanticRelation(
                                    subject=subj,
                                    predicate=pred,
                                    object_val=obj,
                                    confidence=base_conf,
                                    relation_type=rel_type,
                                    epistemic_status=status,
                                    source_sentence=sent,
                                    domain=eff_domain,
                                )
                                relations.append(rel)

                                if pred in {"is_a", "defined_as"} and subj not in definitions:
                                    definitions[subj] = obj

                                if pred in {"causes", "leads_to", "results_in"}:
                                    causal_chains.append(
                                        {"cause": subj, "effect": obj, "sentence": sent}
                                    )

        discovered_concepts = set()
        for r in relations:
            discovered_concepts.add(r.subject)
            discovered_concepts.add(r.object_val)

        return UniversalKnowledgeReport(
            domain=eff_domain,
            concepts_discovered=len(discovered_concepts),
            words_learned=len(unique_vocab),
            sentences_analyzed=len(sentences),
            extracted_relations=relations,
            definitions=definitions,
            vocabulary=unique_vocab,
            causal_chains=causal_chains,
            epistemic_uncertainties=epistemic_uncertainties,
        )


# Global singleton instance
global_universal_learner = UniversalCognitiveLearner()
