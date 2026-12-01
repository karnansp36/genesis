"""CCS Tokenizer — converts normalized text into annotated Token objects.

Full rule-based implementation using suffix patterns and function word lists.
No external NLP library dependencies.
"""
from __future__ import annotations
import re
from ..models import Token
from genesis.communication.generation.grammar import IRREGULAR_VERBS

# Core irregular and known base verbs for accurate POS tagging and lemmatization
CORE_REGULAR_VERBS = frozenset({
    "like", "love", "hate", "play", "walk", "talk", "learn", "study",
    "help", "work", "call", "look", "live", "start", "stop", "open",
    "close", "listen", "watch", "cook", "sleep", "visit", "move",
    "ask", "need", "use", "try", "wait", "hope", "wish", "seem",
    "appear", "clean", "pass", "fail", "test", "check", "fix", "save",
})

# Exceptions to suffix rules: words ending in 'ent' that are nouns, not adjectives
NOUN_EXCEPTIONS_FOR_ENT = frozenset({
    "student", "president", "parent", "client", "agent", "content",
    "accident", "talent", "intent", "patent", "present", "document",
    "moment", "element", "component", "statement", "experiment", "event",
})


def _build_verb_map() -> dict[str, str]:
    verb_map: dict[str, str] = {}
    for base, forms in IRREGULAR_VERBS.items():
        verb_map[base] = base
        if "past" in forms:
            verb_map[forms["past"]] = base
        if "past_participle" in forms:
            verb_map[forms["past_participle"]] = base
        if "third_person" in forms:
            verb_map[forms["third_person"]] = base
    for base in CORE_REGULAR_VERBS:
        verb_map[base] = base
        verb_map[base + "s"] = base
        if base.endswith("e"):
            verb_map[base + "d"] = base
            verb_map[base[:-1] + "ing"] = base
        else:
            verb_map[base + "ed"] = base
            verb_map[base + "ing"] = base
    return verb_map


KNOWN_VERB_MAP: dict[str, str] = _build_verb_map()

# --- POS Tag Sets ---
AUX_WORDS = frozenset({
    "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did",
    "will", "would", "could", "should", "may", "might",
    "shall", "must", "can",
})

DET_WORDS = frozenset({
    "the", "a", "an", "this", "that", "these", "those",
})

PRON_WORDS = frozenset({
    "i", "you", "he", "she", "it", "we", "they",
    "me", "him", "her", "us", "them",
    "my", "your", "his", "its", "our", "their",
})

PREP_WORDS = frozenset({
    "in", "on", "at", "by", "for", "with", "to", "of", "from",
    "into", "onto", "upon", "through", "over", "under",
    "before", "after", "between", "among", "about",
    "around", "without", "within", "during", "against",
})

CONJ_WORDS = frozenset({
    "and", "or", "but", "so", "yet", "nor",
    "although", "because", "since", "while", "if",
    "when", "unless", "until",
})

OTHER_FUNCTION_WORDS = frozenset({
    "not", "no", "as", "just", "also", "even",
    "than", "then", "both", "either", "neither",
})

QUESTION_WORDS = frozenset({"what", "who", "where", "when", "why", "how", "which", "whom"})

ALL_FUNCTION_WORDS = AUX_WORDS | DET_WORDS | PRON_WORDS | PREP_WORDS | CONJ_WORDS | OTHER_FUNCTION_WORDS | QUESTION_WORDS

# --- Suffix Rules (highest priority suffix matched wins) ---
VERB_SUFFIXES = ("ing", "ed", "ize", "ise", "ify", "ate")
ADJ_SUFFIXES = ("ous", "ful", "less", "ive", "al", "ic", "ible", "able", "ary", "ory", "ent", "ant")
ADV_SUFFIXES = ("ly",)
NOUN_SUFFIXES = ("tion", "sion", "ment", "ness", "ity", "ism", "ist", "er", "or", "ance", "ence", "ure")

NUM_PATTERN = re.compile(r"^\d+([.,]\d+)?$")
PUNCT_PATTERN = re.compile(r"^[^\w\s]+$")


class Tokenizer:
    """Rule-based tokenizer producing linguistically annotated Token objects.

    Uses suffix pattern matching and closed-class word lists to assign POS tags.
    """

    def tokenize(self, text: str) -> list[Token]:
        """Tokenize text into annotated Token objects.

        Args:
            text: Normalized input text.

        Returns:
            List of Token objects with POS annotations.
        """
        # Split on whitespace, handling punctuation attached to words
        raw_tokens = self._split_tokens(text)
        tokens: list[Token] = []
        for i, surface in enumerate(raw_tokens):
            if not surface:
                continue
            pos = self._assign_pos(surface)
            lemma = surface.lower().rstrip("?!.,;:")
            if pos == "VERB" and lemma in KNOWN_VERB_MAP:
                lemma = KNOWN_VERB_MAP[lemma]
            elif pos == "VERB" and lemma.endswith("ed") and len(lemma) > 4:
                lemma = lemma[:-2]
            elif pos == "VERB" and lemma.endswith("ing") and len(lemma) > 5:
                lemma = lemma[:-3]
            is_content = pos in {"NOUN", "VERB", "ADJ", "ADV"} and lemma not in ALL_FUNCTION_WORDS
            tok = Token(
                surface=surface,
                lemma=lemma,
                pos=pos,
                position=i,
                is_content_word=is_content,
            )
            tokens.append(tok)
        return tokens

    def _split_tokens(self, text: str) -> list[str]:
        """Split text into raw surface-form tokens."""
        # Separate punctuation from words while preserving them as tokens
        result = []
        for word in text.split():
            # Strip trailing punctuation that isn't part of the word
            # Handle "word?" -> ["word", "?"]
            stripped = word.rstrip("?!.,;:")
            punct = word[len(stripped):]
            if stripped:
                result.append(stripped)
            if punct:
                result.append(punct)
        return result

    def _assign_pos(self, surface: str) -> str:
        """Assign POS tag to a surface form."""
        word = surface.lower().rstrip("?!.,;:")

        # Punctuation
        if PUNCT_PATTERN.match(surface):
            return "PUNCT"

        # Number
        if NUM_PATTERN.match(word):
            return "NUM"

        # Closed-class function words (check exact match first)
        if word in AUX_WORDS:
            return "AUX"
        if word in DET_WORDS:
            return "DET"
        if word in PRON_WORDS:
            return "PRON"
        if word in PREP_WORDS:
            return "PREP"
        if word in CONJ_WORDS:
            return "CONJ"
        if word in QUESTION_WORDS:
            return "WH"
        if word in OTHER_FUNCTION_WORDS:
            return "FUNC"

        # Known verb lexicon check
        if word in KNOWN_VERB_MAP:
            return "VERB"

        # Noun exceptions overriding adjective suffix checks (e.g. student, president)
        if word in NOUN_EXCEPTIONS_FOR_ENT:
            return "NOUN"

        # Suffix-based rules (open-class words)
        # ADV first (most specific suffix -ly)
        for suffix in ADV_SUFFIXES:
            if word.endswith(suffix) and len(word) > len(suffix) + 1:
                return "ADV"

        # ADJ
        for suffix in ADJ_SUFFIXES:
            if word.endswith(suffix) and len(word) > len(suffix) + 1:
                return "ADJ"

        # NOUN (before VERB because -ment/-ness etc. are noun-like)
        for suffix in NOUN_SUFFIXES:
            if word.endswith(suffix) and len(word) > len(suffix) + 1:
                return "NOUN"

        # VERB
        for suffix in VERB_SUFFIXES:
            if word.endswith(suffix) and len(word) > len(suffix) + 1:
                return "VERB"

        # Default to NOUN for unknown open-class words
        return "NOUN"
