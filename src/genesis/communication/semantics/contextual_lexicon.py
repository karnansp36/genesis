"""Contextual Lexicon and Word Sense Representation for Genesis/AURA.

Provides deep, multi-sense lexical representation distinguishing:
- Canonical word and lemma
- Part of speech
- Multiple contextual senses
- Context-specific examples
- Grammatical behavior (transitivity, countability, complementation)
- Collocations
- Synonyms and antonyms
- Register and formality
- Pronunciation / IPA
- Source provenance and confidence
"""

from __future__ import annotations

import re
import time
from typing import Any

from pydantic import BaseModel, Field


class WordSense(BaseModel):
    """An individual semantic sense of a word in a specific context."""

    sense_id: str
    word: str
    part_of_speech: str = "noun"
    definition: str
    context_domain: str = "general"  # e.g., "linguistics", "finance", "sports", "general"
    register_formality: str = "neutral"  # "formal", "informal", "technical", "colloquial", "neutral"
    examples: list[str] = Field(default_factory=list)
    collocations: list[str] = Field(default_factory=list)
    synonyms: list[str] = Field(default_factory=list)
    antonyms: list[str] = Field(default_factory=list)
    grammatical_behavior: dict[str, Any] = Field(default_factory=dict)
    source_provenance: str = "Dictionary API"
    confidence: float = 0.95


class ContextualLexiconEntry(BaseModel):
    """Complete multi-sense representation of a vocabulary concept."""

    canonical_word: str
    lemma: str
    phonetic_ipa: str = ""
    senses: list[WordSense] = Field(default_factory=list)
    inflections: dict[str, str] = Field(default_factory=dict)
    primary_sense_id: str = ""
    created_at: float = Field(default_factory=time.time)
    updated_at: float = Field(default_factory=time.time)

    def add_sense(self, sense: WordSense) -> None:
        """Add a new sense or update existing matching sense."""
        for i, existing in enumerate(self.senses):
            # If same POS and high definition overlap, update rather than duplicate
            if existing.part_of_speech == sense.part_of_speech and (
                existing.context_domain == sense.context_domain
                or existing.definition.lower()[:30] == sense.definition.lower()[:30]
            ):
                self.senses[i] = sense
                self.updated_at = time.time()
                return

        self.senses.append(sense)
        if not self.primary_sense_id:
            self.primary_sense_id = sense.sense_id
        self.updated_at = time.time()

    def select_best_sense(self, context_text: str) -> WordSense:
        """Select the most contextually relevant word sense using lexical overlap and domain matching."""
        if not self.senses:
            # Fallback placeholder sense
            return WordSense(
                sense_id=f"{self.canonical_word}_default",
                word=self.canonical_word,
                definition=f"The concept of {self.canonical_word}.",
            )

        if len(self.senses) == 1:
            return self.senses[0]

        ctx_lower = context_text.lower()
        ctx_tokens = set(re.findall(r"\b[a-z]{3,}\b", ctx_lower))

        best_score = -1.0
        best_sense = self.senses[0]

        for s in self.senses:
            score = 0.0

            # 1. Domain match in context
            if s.context_domain != "general" and s.context_domain in ctx_lower:
                score += 3.0

            # 2. Collocation match
            for colloc in s.collocations:
                if colloc.lower() in ctx_lower:
                    score += 4.0

            # 3. Example sentence vocabulary overlap
            for ex in s.examples:
                ex_tokens = set(re.findall(r"\b[a-z]{3,}\b", ex.lower()))
                overlap = len(ctx_tokens.intersection(ex_tokens))
                score += overlap * 1.5

            # 4. Synonym overlap
            for syn in s.synonyms:
                if syn.lower() in ctx_tokens:
                    score += 2.0

            # 5. Definition keywords overlap
            def_tokens = set(re.findall(r"\b[a-z]{3,}\b", s.definition.lower()))
            def_overlap = len(ctx_tokens.intersection(def_tokens))
            score += def_overlap * 1.0

            # Primary sense bonus
            if s.sense_id == self.primary_sense_id:
                score += 0.5

            if score > best_score:
                best_score = score
                best_sense = s

        return best_sense
