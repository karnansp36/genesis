"""CCS Word Sense Disambiguator.

Disambiguates polysemous words dynamically based on contextual cues, collocations,
and domain signals.
"""

from __future__ import annotations

import re

from .contextual_lexicon import ContextualLexiconEntry, WordSense


class WordSenseDisambiguator:
    """Disambiguate polysemous words using context matching."""

    def __init__(self, lexicon_entries: dict[str, ContextualLexiconEntry] | None = None) -> None:
        self.lexicon = lexicon_entries or {}

    def register_entry(self, entry: ContextualLexiconEntry) -> None:
        """Register or update a multi-sense lexicon entry."""
        self.lexicon[entry.canonical_word.lower()] = entry

    def disambiguate(self, word: str, context: str | list[str]) -> WordSense | None:
        """Return the most likely sense of a word given context."""
        w_lower = word.lower().strip()
        entry = self.lexicon.get(w_lower)
        if not entry:
            return None

        ctx_str = " ".join(context) if isinstance(context, list) else str(context)
        return entry.select_best_sense(ctx_str)

    def extract_salient_cues(self, text: str) -> list[str]:
        """Extract domain and topical cues from context text."""
        return [w.lower() for w in re.findall(r"\b[a-zA-Z]{3,}\b", text)]
