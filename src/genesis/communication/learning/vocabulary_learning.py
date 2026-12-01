"""Vocabulary Learning Subsystem for Genesis.

Discovers words, recurring units, distributional contexts, morphological variations,
and grammatical role hypotheses from language observations without pretrained embeddings.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from genesis.communication.learning.experience_collector import LanguageExperienceRecord


@dataclass
class LexicalUnit:
    """A discovered lexical unit with distributional contexts and grammatical hypotheses."""

    surface: str
    frequency: int = 1
    left_contexts: Counter[str] = field(default_factory=Counter)
    right_contexts: Counter[str] = field(default_factory=Counter)
    co_occurrences: Counter[str] = field(default_factory=Counter)
    observed_forms: set[str] = field(default_factory=set)
    possible_roles: Counter[str] = field(default_factory=Counter)  # e.g. subject_pronoun, verb, noun
    morphological_variants: set[str] = field(default_factory=set)
    substitutable_with: dict[str, float] = field(default_factory=dict)  # other units with high context overlap
    meanings: list[dict[str, Any]] = field(default_factory=list)
    confidence: float = 0.5


class VocabularyLearner:
    """Learns vocabulary, distribution patterns, and morphological relations from language observations."""

    def __init__(self) -> None:
        self.vocabulary: dict[str, LexicalUnit] = {}
        self.total_tokens: int = 0
        self.sentence_count: int = 0
        # Common irregular morphological pairs for ground-truth connection
        self.known_morphology_pairs: dict[str, str] = {
            "eat": "ate", "ate": "eat",
            "go": "went", "went": "go",
            "read": "read",
            "is": "was", "was": "is",
            "are": "were", "were": "are",
            "see": "saw", "saw": "see",
        }

    def learn(self, word: str, context: str = "") -> None:
        """Single-word learning method for backward compatibility with initial stub."""
        w_lower = word.lower().strip()
        if not w_lower:
            return
        if w_lower not in self.vocabulary:
            self.vocabulary[w_lower] = LexicalUnit(surface=w_lower)
        else:
            self.vocabulary[w_lower].frequency += 1
        if context:
            self.vocabulary[w_lower].right_contexts[context.lower().strip()] += 1

    def learn_from_record(self, record: LanguageExperienceRecord) -> None:
        """Process an experience record to extract words and contextual distributions."""
        tokens = [t.strip().rstrip(".,!?") for t in record.tokens if t.strip().isalnum()]
        if not tokens:
            return

        self.sentence_count += 1
        n = len(tokens)

        for i, word in enumerate(tokens):
            w_lower = word.lower()
            self.total_tokens += 1

            if w_lower not in self.vocabulary:
                unit = LexicalUnit(surface=w_lower)
                self.vocabulary[w_lower] = unit
            else:
                unit = self.vocabulary[w_lower]
                unit.frequency += 1

            unit.observed_forms.add(word)

            # Left context
            if i > 0:
                prev_word = tokens[i - 1].lower()
                unit.left_contexts[prev_word] += 1
                unit.co_occurrences[prev_word] += 1
            else:
                unit.left_contexts["<BOS>"] += 1

            # Right context
            if i < n - 1:
                next_word = tokens[i + 1].lower()
                unit.right_contexts[next_word] += 1
                unit.co_occurrences[next_word] += 1
            else:
                unit.right_contexts["<EOS>"] += 1

            # Induce possible roles based on position and known patterns
            if i == 0 and w_lower in {"i", "you", "we", "they", "he", "she", "it"}:
                unit.possible_roles["subject_pronoun"] += 1
            elif i == 1 and (i < n - 1 or n == 2):
                unit.possible_roles["action_predicate"] += 1
            elif i >= 2:
                unit.possible_roles["object_argument"] += 1

            # Morphological relationship detection
            if w_lower in self.known_morphology_pairs:
                partner = self.known_morphology_pairs[w_lower]
                unit.morphological_variants.add(partner)

        # Update substitution similarity across vocabulary
        self._compute_substitutability()

    def learn_from_text(self, text: str) -> None:
        """Convenience method to learn directly from a sentence."""
        from genesis.communication.learning.experience_collector import ExperienceCollector
        collector = ExperienceCollector()
        records = collector.collect(text)
        for r in records:
            self.learn_from_record(r)

    def _compute_substitutability(self) -> None:
        """Compute context overlap (cosine-like similarity of left/right contexts) between words."""
        words = list(self.vocabulary.keys())
        for i, w1 in enumerate(words):
            u1 = self.vocabulary[w1]
            for w2 in words[i + 1:]:
                u2 = self.vocabulary[w2]

                # Check shared right contexts (e.g. "I eat rice" vs "You eat rice" -> right context "eat" matches)
                shared_right = set(u1.right_contexts.keys()) & set(u2.right_contexts.keys())
                shared_left = set(u1.left_contexts.keys()) & set(u2.left_contexts.keys())

                score = 0.0
                if shared_right or shared_left:
                    # Dot product over context distributions
                    dot_right = sum(u1.right_contexts[c] * u2.right_contexts[c] for c in shared_right)
                    dot_left = sum(u1.left_contexts[c] * u2.left_contexts[c] for c in shared_left)

                    norm1 = math.sqrt(sum(v**2 for v in u1.right_contexts.values()) + sum(v**2 for v in u1.left_contexts.values()) + 1e-6)
                    norm2 = math.sqrt(sum(v**2 for v in u2.right_contexts.values()) + sum(v**2 for v in u2.left_contexts.values()) + 1e-6)

                    score = (dot_right + dot_left) / (norm1 * norm2)

                if score > 0.3:
                    u1.substitutable_with[w2] = round(score, 3)
                    u2.substitutable_with[w1] = round(score, 3)

    def get_unit(self, word: str) -> LexicalUnit | None:
        return self.vocabulary.get(word.lower())

    def get_vocabulary_summary(self) -> dict[str, Any]:
        """Summary of learned vocabulary, roles, and substitutions."""
        return {
            "total_words": len(self.vocabulary),
            "total_tokens_observed": self.total_tokens,
            "words": {
                w: {
                    "frequency": u.frequency,
                    "primary_role": u.possible_roles.most_common(1)[0][0] if u.possible_roles else "unknown",
                    "substitutable": u.substitutable_with,
                    "morphological_variants": list(u.morphological_variants),
                }
                for w, u in self.vocabulary.items()
            },
        }
