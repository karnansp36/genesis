"""CCS Lexical Knowledge Engine — word-level semantic knowledge."""

from __future__ import annotations

from typing import Any

from .contextual_lexicon import ContextualLexiconEntry, WordSense


class LexicalKnowledgeEngine:
    """Word-level semantic knowledge base storing multi-sense concepts."""

    def __init__(self) -> None:
        self._entries: dict[str, ContextualLexiconEntry] = {}
        self._lemma_index: dict[str, str] = {}  # inflected_form -> canonical_lemma
        self._seed_essential_senses()

    def _seed_essential_senses(self) -> None:
        """Seed foundational polysemous words to ensure high baseline precision."""
        # English: Language vs Billiards Spin
        self.register_word(
            ContextualLexiconEntry(
                canonical_word="english",
                lemma="english",
                phonetic_ipa="/ˈɪŋɡlɪʃ/",
                senses=[
                    WordSense(
                        sense_id="english_language",
                        word="english",
                        part_of_speech="noun",
                        definition="A major West Germanic language originating in England, used for international communication, science, aviation, and global discourse.",
                        context_domain="linguistics",
                        register_formality="neutral",
                        examples=["I speak English fluently.", "English is spoken worldwide."],
                        collocations=["speak English", "learn English", "English language", "fluent English"],
                        synonyms=["English language"],
                        confidence=0.99,
                    ),
                    WordSense(
                        sense_id="english_spin",
                        word="english",
                        part_of_speech="noun",
                        definition="Spinning or rotary motion imparted to a ball around its vertical axis, especially in billiards, pool, or tennis.",
                        context_domain="sports",
                        register_formality="technical",
                        examples=["He put some English on the cue ball to make it curve."],
                        collocations=["put English on", "reverse English"],
                        synonyms=["side spin", "body english"],
                        confidence=0.95,
                    ),
                ],
                primary_sense_id="english_language",
            )
        )

        # Bank: Financial Institution vs River Edge
        self.register_word(
            ContextualLexiconEntry(
                canonical_word="bank",
                lemma="bank",
                phonetic_ipa="/bæŋk/",
                senses=[
                    WordSense(
                        sense_id="bank_financial",
                        word="bank",
                        part_of_speech="noun",
                        definition="A financial institution licensed to receive deposits and make loans.",
                        context_domain="finance",
                        register_formality="neutral",
                        examples=["She deposited her paycheck in the bank.", "The central bank lowered interest rates."],
                        collocations=["bank account", "central bank", "commercial bank", "investment bank"],
                        synonyms=["financial institution", "banking house"],
                        confidence=0.99,
                    ),
                    WordSense(
                        sense_id="bank_river",
                        word="bank",
                        part_of_speech="noun",
                        definition="The land alongside or sloping down to a river or lake.",
                        context_domain="geography",
                        register_formality="neutral",
                        examples=["We sat on the grassy bank of the river watching the water flow."],
                        collocations=["river bank", "steep bank", "grassy bank"],
                        synonyms=["riverbank", "shore", "embankment"],
                        confidence=0.98,
                    ),
                ],
                primary_sense_id="bank_financial",
            )
        )

        # Launch: Verb (start/propel) vs Noun (initiation/vessel)
        self.register_word(
            ContextualLexiconEntry(
                canonical_word="launch",
                lemma="launch",
                phonetic_ipa="/lɔːntʃ/",
                senses=[
                    WordSense(
                        sense_id="launch_start",
                        word="launch",
                        part_of_speech="verb",
                        definition="To set in motion, initiate, or introduce a project, product, campaign, or initiative.",
                        context_domain="general",
                        register_formality="neutral",
                        examples=["The company will launch a new product next month.", "They launched a nationwide investigation."],
                        collocations=["launch a campaign", "launch a product", "launch an initiative", "launch a rocket"],
                        synonyms=["initiate", "inaugurate", "start", "introduce"],
                        confidence=0.99,
                    ),
                    WordSense(
                        sense_id="launch_propel",
                        word="launch",
                        part_of_speech="verb",
                        definition="To propel or send forth into the air or water with force.",
                        context_domain="physics",
                        register_formality="neutral",
                        examples=["NASA launched the satellite into orbit yesterday."],
                        collocations=["launch into orbit", "launch a missile", "launch a spacecraft"],
                        synonyms=["propel", "fire", "hurl", "send forth"],
                        confidence=0.98,
                    ),
                ],
                primary_sense_id="launch_start",
            )
        )

    def register_word(self, entry: ContextualLexiconEntry) -> None:
        """Register a word and index its inflected forms."""
        w_low = entry.canonical_word.lower()
        self._entries[w_low] = entry
        self._lemma_index[w_low] = w_low

        # Index inflections
        for form in entry.inflections.values():
            self._lemma_index[form.lower()] = w_low

    def get_canonical_lemma(self, word: str) -> str:
        """Resolve inflected word to its canonical base lemma."""
        w_low = word.lower().strip()
        if w_low in self._lemma_index:
            return self._lemma_index[w_low]

        # Rule-based morphological reduction
        if w_low.endswith("ies") and len(w_low) > 4:
            cand = w_low[:-3] + "y"
            if cand in self._entries:
                return cand
        elif w_low.endswith("es") and len(w_low) > 3:
            cand = w_low[:-2]
            if cand in self._entries:
                return cand
        elif w_low.endswith("s") and len(w_low) > 3:
            cand = w_low[:-1]
            if cand in self._entries:
                return cand
        elif w_low.endswith("ing") and len(w_low) > 5:
            cand = w_low[:-3]
            if cand in self._entries:
                return cand
        elif w_low.endswith("ed") and len(w_low) > 4:
            cand = w_low[:-2]
            if cand in self._entries:
                return cand

        return w_low

    def lookup(self, word: str, context: str = "") -> dict[str, Any]:
        """Look up lexical information, selecting best sense if context is provided."""
        lemma = self.get_canonical_lemma(word)
        entry = self._entries.get(lemma)
        if not entry:
            return {}

        best_sense = entry.select_best_sense(context) if context else (entry.senses[0] if entry.senses else None)
        return {
            "canonical_word": entry.canonical_word,
            "lemma": entry.lemma,
            "phonetic": entry.phonetic_ipa,
            "selected_sense": best_sense.model_dump() if best_sense else None,
            "all_senses_count": len(entry.senses),
            "all_senses": [s.model_dump() for s in entry.senses],
        }
