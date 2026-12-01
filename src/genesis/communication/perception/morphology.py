"""CCS Morphological Analyzer — lemmatizes words and provides stemming."""
from __future__ import annotations

IRREGULAR_VERBS: dict[str, str] = {
    "is": "be", "are": "be", "was": "be", "were": "be",
    "been": "be", "being": "be", "am": "be",
    "has": "have", "had": "have", "having": "have",
    "does": "do", "did": "do", "done": "do", "doing": "do",
    "went": "go", "gone": "go", "going": "go",
    "said": "say", "says": "say", "saying": "say",
    "got": "get", "gotten": "get", "getting": "get", "gets": "get",
    "made": "make", "makes": "make", "making": "make",
    "knew": "know", "known": "know", "knows": "know", "knowing": "know",
    "thought": "think", "thinks": "think", "thinking": "think",
    "saw": "see", "seen": "see", "sees": "see", "seeing": "see",
    "came": "come", "comes": "come", "coming": "come",
    "took": "take", "taken": "take", "takes": "take", "taking": "take",
    "ran": "run", "runs": "run", "running": "run",
    "wrote": "write", "written": "write", "writes": "write", "writing": "write",
    "sat": "sit", "sits": "sit", "sitting": "sit",
    "stood": "stand", "stands": "stand", "standing": "stand",
    "held": "hold", "holds": "hold", "holding": "hold",
    "brought": "bring", "brings": "bring", "bringing": "bring",
    "began": "begin", "begun": "begin", "begins": "begin", "beginning": "begin",
    "showed": "show", "shown": "show", "shows": "show", "showing": "show",
    "heard": "hear", "hears": "hear", "hearing": "hear",
    "fell": "fall", "fallen": "fall", "falls": "fall", "falling": "fall",
    "built": "build", "builds": "build", "building": "build",
    "sent": "send", "sends": "send", "sending": "send",
    "broke": "break", "broken": "break", "breaks": "break", "breaking": "break",
    "drove": "drive", "driven": "drive", "drives": "drive", "driving": "drive",
    "bought": "buy", "buys": "buy", "buying": "buy",
    "chose": "choose", "chosen": "choose", "chooses": "choose", "choosing": "choose",
    "felt": "feel", "feels": "feel", "feeling": "feel",
    "left": "leave", "leaves": "leave", "leaving": "leave",
    "meant": "mean", "means": "mean", "meaning": "mean",
    "kept": "keep", "keeps": "keep", "keeping": "keep",
    "read": "read", "reads": "read", "reading": "read",
    "led": "lead", "leads": "lead", "leading": "lead",
    "ate": "eat", "eaten": "eat", "eats": "eat", "eating": "eat",
    "drew": "draw", "drawn": "draw", "draws": "draw", "drawing": "draw",
    "tried": "try", "tries": "try", "trying": "try",
    "asked": "ask", "asks": "ask", "asking": "ask",
    "told": "tell", "tells": "tell", "telling": "tell",
    "found": "find", "finds": "find", "finding": "find",
    "gave": "give", "given": "give", "gives": "give", "giving": "give",
    "spoken": "speak", "spoke": "speak", "speaks": "speak", "speaking": "speak",
}

IRREGULAR_PLURALS: dict[str, str] = {
    "children": "child", "people": "person", "men": "man", "women": "woman",
    "feet": "foot", "teeth": "tooth", "geese": "goose", "mice": "mouse",
    "oxen": "ox", "leaves": "leaf", "knives": "knife", "lives": "life",
    "wolves": "wolf", "halves": "half", "selves": "self", "elves": "elf",
    "loaves": "loaf", "scarves": "scarf", "shelves": "shelf", "thieves": "thief",
}


class MorphologicalAnalyzer:
    """Rule-based morphological analyzer for English.

    Provides lemmatization and stemming using suffix rules and
    irregular form dictionaries.
    """

    def lemmatize(self, word: str, pos: str) -> str:
        """Return the base (lemma) form of a word given its POS tag.

        Args:
            word: The surface form to lemmatize.
            pos: Part-of-speech tag (VERB, NOUN, ADJ, etc.)

        Returns:
            Lemma string.
        """
        w = word.lower().strip()
        if not w:
            return w

        # Check irregular verbs first
        if pos in ("VERB", "AUX") and w in IRREGULAR_VERBS:
            return IRREGULAR_VERBS[w]

        # Check irregular plurals
        if pos == "NOUN" and w in IRREGULAR_PLURALS:
            return IRREGULAR_PLURALS[w]

        if pos == "VERB":
            return self._lemmatize_verb(w)
        elif pos == "NOUN":
            return self._lemmatize_noun(w)
        elif pos == "ADJ":
            return self._lemmatize_adj(w)

        return w

    def _lemmatize_verb(self, word: str) -> str:
        """Lemmatize a verb form."""
        # -ing forms
        if word.endswith("ing") and len(word) > 5:
            # running -> run (double consonant)
            if len(word) > 6 and word[-4] == word[-5]:
                return word[:-4]
            # making -> make (restore silent e)
            stem = word[:-3]
            if len(stem) > 2:
                # Check if stem + e makes a known pattern
                # For now just return the stem
                return stem
        # -ed forms
        if word.endswith("ed") and len(word) > 4:
            # walked -> walk
            if len(word) > 5 and word[-3] == word[-4]:
                return word[:-3]
            return word[:-2]
        # -ies -> y (tries -> try)
        if word.endswith("ies") and len(word) > 4:
            return word[:-3] + "y"
        # -s (3rd person singular: runs -> run)
        if word.endswith("es") and len(word) > 4:
            return word[:-2]
        if word.endswith("s") and len(word) > 3 and not word.endswith("ss"):
            return word[:-1]
        return word

    def _lemmatize_noun(self, word: str) -> str:
        """Lemmatize a noun (handle plural forms)."""
        # -ies -> y (studies -> study)
        if word.endswith("ies") and len(word) > 4:
            return word[:-3] + "y"
        # -ves -> f (leaves -> leaf)
        if word.endswith("ves") and len(word) > 4:
            return word[:-3] + "f"
        # -es (boxes -> box, churches -> church)
        if word.endswith("ses") or word.endswith("zes") or word.endswith("xes") or word.endswith("ches") or word.endswith("shes"):
            return word[:-2]
        # -s (books -> book)
        if word.endswith("s") and len(word) > 3 and not word.endswith("ss"):
            return word[:-1]
        return word

    def _lemmatize_adj(self, word: str) -> str:
        """Lemmatize an adjective (comparative/superlative)."""
        if word.endswith("est") and len(word) > 5:
            return word[:-3]
        if word.endswith("er") and len(word) > 4:
            return word[:-2]
        return word

    def get_stem(self, word: str) -> str:
        """Return a simplified stem using Porter-like rules.

        Args:
            word: Input word.

        Returns:
            Stemmed string.
        """
        w = word.lower()
        # Step 1: Remove common suffixes
        for suffix in [
            "ational", "tional", "enci", "anci", "izer", "iser",
            "ation", "ness", "ment", "ible", "able", "ance", "ence",
            "ism", "ist", "ity", "ive", "ful", "less", "ing", "ly",
            "ed", "al", "er", "or",
        ]:
            if w.endswith(suffix) and len(w) > len(suffix) + 2:
                return w[: -len(suffix)]
        return w
