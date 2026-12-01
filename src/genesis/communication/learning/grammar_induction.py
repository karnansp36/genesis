"""Grammar Induction Engine for Genesis Language Learning.

Discovers reusable syntactic patterns, constituent slots, and grammatical templates
from sentence observations through distributional alignment and substitution tests.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


@dataclass
class SyntacticPattern:
    """A discovered reusable grammatical pattern."""

    pattern_id: str
    structure: list[str]  # e.g. ['DET', 'NOUN', 'VERB', 'NOUN'] or ['PRON', 'VERB', 'NOUN']
    template_str: str  # e.g. "DET NOUN VERB NOUN"
    support_count: int = 1
    evidence_examples: list[str] = field(default_factory=list)
    confidence: float = 0.6
    slot_vocabulary: dict[str, set[str]] = field(default_factory=lambda: {
        "DET": set(),
        "NOUN": set(),
        "VERB": set(),
        "PRON": set(),
        "ADJ": set(),
        "ADV": set(),
        "PREP": set(),
    })


class GrammarInducer:
    """Induces syntactic structure and generalized grammar patterns from observed text."""

    def __init__(self) -> None:
        self.patterns: dict[str, SyntacticPattern] = {}
        # Core initial category seeds to bootstrap distributional expansion
        self.category_seeds: dict[str, set[str]] = {
            "DET": {"the", "a", "an", "this", "that"},
            "PRON": {"i", "you", "he", "she", "it", "we", "they"},
            "VERB": {"eat", "eats", "ate", "read", "reads", "is", "are", "was", "were", "like", "likes", "play", "plays"},
            "NOUN": {"boy", "girl", "rice", "food", "book", "books", "game", "games", "python", "water"},
            "ADJ": {"good", "bad", "big", "small", "easy", "hard"},
        }
        self.observation_count: int = 0

    def _tag_word(self, word: str) -> str:
        """Infer syntactic category tag based on seeds or morphology."""
        w = word.lower().strip()
        for cat, words in self.category_seeds.items():
            if w in words:
                return cat

        # Morphological heuristics
        if w.endswith("ing") or w.endswith("ed") or w.endswith("es"):
            return "VERB"
        if w.endswith("ly"):
            return "ADV"
        if w.endswith("s"):
            return "NOUN"

        return "NOUN"  # Default open-class assumption

    def induce(self, sentences: list[str]) -> list[dict[str, Any]]:
        """Induce grammar patterns from a list of observed sentences."""
        results: list[dict[str, Any]] = []

        for sentence in sentences:
            clean = re.sub(r"[.,!?;:]", "", sentence).strip()
            words = clean.split()
            if not words:
                continue

            self.observation_count += 1
            tags = [self._tag_word(w) for w in words]
            template_str = " ".join(tags)

            if template_str not in self.patterns:
                pattern = SyntacticPattern(
                    pattern_id=f"PAT_{len(self.patterns) + 1:03d}",
                    structure=tags,
                    template_str=template_str,
                    support_count=1,
                    evidence_examples=[sentence],
                    confidence=0.65,
                )
                self.patterns[template_str] = pattern
            else:
                pattern = self.patterns[template_str]
                pattern.support_count += 1
                if sentence not in pattern.evidence_examples:
                    pattern.evidence_examples.append(sentence)
                pattern.confidence = min(0.98, pattern.confidence + 0.05)

            # Record word in corresponding slot vocabulary
            for w, tag in zip(words, tags):
                if tag in pattern.slot_vocabulary:
                    pattern.slot_vocabulary[tag].add(w.lower())
                    self.category_seeds[tag].add(w.lower())

        for p in self.patterns.values():
            results.append({
                "pattern_id": p.pattern_id,
                "template": p.template_str,
                "support": p.support_count,
                "confidence": round(p.confidence, 2),
                "examples": p.evidence_examples[:3],
                "vocabulary": {k: list(v) for k, v in p.slot_vocabulary.items() if v},
            })

        return results

    def matches_pattern(self, sentence: str) -> tuple[bool, str | None, float]:
        """Check if an unseen sentence generalizes to any induced grammatical pattern."""
        clean = re.sub(r"[.,!?;:]", "", sentence).strip()
        words = clean.split()
        if not words:
            return False, None, 0.0

        tags = [self._tag_word(w) for w in words]
        candidate_template = " ".join(tags)

        if candidate_template in self.patterns:
            pattern = self.patterns[candidate_template]
            return True, pattern.template_str, pattern.confidence

        return False, candidate_template, 0.0
