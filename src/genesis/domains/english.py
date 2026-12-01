"""English Language and Knowledge Domain Adapter.

Extracts concepts, semantic relations (is_a, has_property, can_do), vocabulary patterns,
and grammatical structures from natural language English text without requiring an external LLM.
"""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field

from genesis.learning.universal_learner import (
    global_universal_learner,
)

# Pronouns and non-concept subjects to strictly reject
DISALLOWED_SUBJECTS = {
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

# Stop tokens and adverbs to reject as standalone relational objects
DISALLOWED_OBJECTS = {
    "still",
    "not",
    "also",
    "very",
    "too",
    "just",
    "now",
    "then",
    "here",
    "there",
    "below",
    "above",
    "more",
    "less",
    "well",
    "first",
    "again",
    "already",
    "almost",
    "always",
    "never",
    "only",
}


class VocabularyEntry(BaseModel):
    """Detailed lexicographical representation of an English vocabulary word with multi-sense support."""

    word: str
    lemma: str = ""
    part_of_speech: str = "noun"
    phonetic: str = ""
    definition: str = ""
    senses: list[dict[str, Any]] = Field(default_factory=list)
    example_sentences: list[str] = Field(default_factory=list)
    collocations: list[str] = Field(default_factory=list)
    synonyms: list[str] = Field(default_factory=list)
    antonyms: list[str] = Field(default_factory=list)
    register_formality: str = "neutral"
    grammatical_behavior: dict[str, Any] = Field(default_factory=dict)
    source: str = ""
    confidence: float = 0.95


class SemanticRelation(BaseModel):
    """An extracted subject-predicate-object knowledge triple."""

    subject: str
    predicate: str
    object_val: str
    confidence: float = 0.9
    source_sentence: str


class EnglishKnowledgeReport(BaseModel):
    """Structured report of concepts and facts learned from English text."""

    words_learned: int
    sentences_analyzed: int
    extracted_relations: list[SemanticRelation]
    vocabulary: list[str] = Field(default_factory=list)
    definitions: dict[str, str] = Field(default_factory=dict)
    lexicon: dict[str, VocabularyEntry] = Field(default_factory=dict)


class EnglishLanguageLearner:
    """Extracts grammar, definitions, and relational concepts from English text."""

    # Rule patterns for relation and definition induction
    IS_A_PATTERN = re.compile(
        r"\b(?:the\s+|a\s+|an\s+)?([a-z0-9_\-]+)\s+(?:is\s+a|is\s+an|is|are|are\s+a)\s+(?:the\s+|a\s+|an\s+)?([a-z0-9_\-]+)",
        re.IGNORECASE,
    )
    HAS_PATTERN = re.compile(
        r"\b(?:the\s+|a\s+|an\s+)?([a-z0-9_\-]+)\s+(?:has|have|possesses|contains)\s+(?:the\s+|a\s+|an\s+)?([a-z0-9_\-]+)",
        re.IGNORECASE,
    )
    CAN_PATTERN = re.compile(
        r"\b(?:the\s+|a\s+|an\s+)?([a-z0-9_\-]+)\s+(?:can|is\s+able\s+to)\s+([a-z0-9_\-]+)",
        re.IGNORECASE,
    )

    def is_valid_triple(self, subj: str, obj: str) -> bool:
        """Check if subject and object are valid substantive concepts."""
        if subj in DISALLOWED_SUBJECTS or obj in DISALLOWED_OBJECTS:
            return False
        if subj == obj or len(subj) < 2 or len(obj) < 2:
            return False
        if subj.isdigit() or obj.isdigit():
            return False
        return True

    def learn_from_text(self, text: str) -> EnglishKnowledgeReport:
        """Parse natural language English text and extract knowledge structures."""
        cleaned = text.strip()
        if not cleaned:
            return EnglishKnowledgeReport(
                words_learned=0, sentences_analyzed=0, extracted_relations=[]
            )

        # Split into sentences
        raw_sentences = re.split(r"[.!?\n]+", cleaned)
        sentences = [s.strip() for s in raw_sentences if s.strip()]

        # Extract vocabulary (tokens without punctuation)
        words = re.findall(r"\b[A-Za-z0-9_\-]+\b", cleaned.lower())
        unique_vocab = sorted(set(words))

        relations: list[SemanticRelation] = []
        definitions: dict[str, str] = {}

        for sent in sentences:
            # 1. Match IS-A patterns (Definitions & Classifications)
            for match in self.IS_A_PATTERN.finditer(sent):
                subj, obj = match.group(1).lower(), match.group(2).lower()
                if self.is_valid_triple(subj, obj):
                    relations.append(
                        SemanticRelation(
                            subject=subj,
                            predicate="is_a",
                            object_val=obj,
                            source_sentence=sent,
                        )
                    )
                    definitions[subj] = obj

            # 2. Match HAS patterns (Properties & Parts)
            for match in self.HAS_PATTERN.finditer(sent):
                subj, obj = match.group(1).lower(), match.group(2).lower()
                if self.is_valid_triple(subj, obj):
                    relations.append(
                        SemanticRelation(
                            subject=subj,
                            predicate="has_property",
                            object_val=obj,
                            source_sentence=sent,
                        )
                    )

            # 3. Match CAN patterns (Capabilities & Actions)
            for match in self.CAN_PATTERN.finditer(sent):
                subj, obj = match.group(1).lower(), match.group(2).lower()
                if self.is_valid_triple(subj, obj):
                    relations.append(
                        SemanticRelation(
                            subject=subj,
                            predicate="can_perform",
                            object_val=obj,
                            source_sentence=sent,
                        )
                    )

        # 4. Integrate Universal Multi-Domain Cognitive Learner (Causal, Scientific, Logical)
        u_report = global_universal_learner.learn_from_text(cleaned, domain="universal")
        seen_triples = {(r.subject, r.predicate, r.object_val) for r in relations}
        for u_rel in u_report.extracted_relations:
            key = (u_rel.subject, u_rel.predicate, u_rel.object_val)
            if key not in seen_triples and self.is_valid_triple(u_rel.subject, u_rel.object_val):
                seen_triples.add(key)
                relations.append(
                    SemanticRelation(
                        subject=u_rel.subject,
                        predicate=u_rel.predicate,
                        object_val=u_rel.object_val,
                        confidence=u_rel.confidence,
                        source_sentence=u_rel.source_sentence,
                    )
                )
                if u_rel.subject not in definitions and u_rel.predicate in {"is_a", "defined_as"}:
                    definitions[u_rel.subject] = u_rel.object_val

        return EnglishKnowledgeReport(
            words_learned=len(unique_vocab),
            sentences_analyzed=len(sentences),
            extracted_relations=relations,
            vocabulary=unique_vocab,
            definitions=definitions,
        )
