"""Project Genesis // Cognitive AI
Module 1: Input Intelligence

Responsibility:
Ingests raw UserMessage, performs typo normalization, slang/contraction resolution,
tokenization, and punctuation extraction while strictly preserving raw_text.
"""

import re
from typing import Dict, List, Optional, Set
from ..contracts.models import NormalizedInput, UserMessage

CONTRACTIONS = {
    "don't": "do not",
    "doesn't": "does not",
    "didn't": "did not",
    "can't": "cannot",
    "couldn't": "could not",
    "won't": "will not",
    "wouldn't": "would not",
    "shouldn't": "should not",
    "i'm": "i am",
    "you're": "you are",
    "he's": "he is",
    "she's": "she is",
    "it's": "it is",
    "that's": "that is",
    "what's": "what is",
    "there's": "there is",
    "we're": "we are",
    "they're": "they are",
    "i've": "i have",
    "you've": "you have",
    "we've": "we have",
    "they've": "they have",
    "i'll": "i will",
    "you'll": "you will",
    "he'll": "he will",
    "she'll": "she will",
    "we'll": "we will",
    "they'll": "they will",
    "u": "you",
    "r": "are",
    "ur": "your",
    "pls": "please",
    "plz": "please",
    "thx": "thanks",
    "wanna": "want to",
    "gonna": "going to",
    "gotta": "got to",
    "idk": "i do not know",
    "imo": "in my opinion",
    "imho": "in my humble opinion",
    "btw": "by the way",
    "fyi": "for your information",
}

COMMON_TYPOS = {
    "teh": "the",
    "recieve": "receive",
    "seperate": "separate",
    "untill": "until",
    "definately": "definitely",
    "occured": "occurred",
    "exampel": "example",
    "realy": "really",
    "halp": "help",
    "hepl": "help",
    "probelm": "problem",
    "whast": "what",
    "waht": "what",
    "wht": "what",
    "hy": "hi",
    "hw": "how",
    "aer": "are",
    "yu": "you",
    "knwo": "know",
    "thnaks": "thanks",
    "thnk": "think",
    "djagno": "django",
    "framwork": "framework",
    "framewrok": "framework",
    "qns": "questions",
    "whatt": "what",
    "yoyu": "you",
}


class InputIntelligence:
    def __init__(self, custom_vocabulary: Optional[List[str]] = None) -> None:
        self.custom_vocabulary: Set[str] = set(custom_vocabulary or [])

    def process(self, user_message: UserMessage) -> NormalizedInput:
        if not user_message or not isinstance(user_message.raw_text, str):
            raise ValueError("InputIntelligence requires a valid UserMessage with raw_text.")

        raw = user_message.raw_text
        corrections: Dict[str, str] = {}

        # Extract punctuation
        punct_matches = re.findall(r"[.,!?;:]+", raw)
        preserved_punctuation = " ".join(punct_matches)

        # Tokenize preserving words and punctuation
        raw_tokens = re.findall(r"[\w']+|[.,!?;:]", raw)
        processed_tokens: List[str] = []

        for token in raw_tokens:
            lower = token.lower()

            if lower in CONTRACTIONS:
                replacement = CONTRACTIONS[lower]
                corrections[token] = replacement
                processed_tokens.extend(replacement.split())
                continue

            if lower in COMMON_TYPOS:
                replacement = COMMON_TYPOS[lower]
                corrections[token] = replacement
                processed_tokens.append(replacement)
                continue

            fuzzy = self._check_fuzzy_typo(lower)
            if fuzzy:
                corrections[token] = fuzzy
                processed_tokens.append(fuzzy)
                continue

            processed_tokens.append(token)

        normalized = " ".join(processed_tokens)
        normalized = re.sub(r"\s+([.,!?;:])", r"\1", normalized).strip()

        final_tokens = [
            t.lower() for t in processed_tokens if re.match(r"^[\w']+$", t)
        ]

        return NormalizedInput(
            message_id=user_message.message_id,
            raw_text=raw,
            normalized_text=normalized,
            tokens=final_tokens,
            corrections=corrections,
            preserved_punctuation=preserved_punctuation,
        )

    def _check_fuzzy_typo(self, word: str) -> Optional[str]:
        if len(word) < 5:
            return None
        targets = [
            "system", "status", "database", "problem", "explain",
            "message", "understand", "memory", "reasoning", "definitely",
        ]
        for target in targets:
            if abs(len(target) - len(word)) <= 1 and self._levenshtein(word, target) == 1:
                return target
        return None

    @staticmethod
    def _levenshtein(a: str, b: str) -> int:
        dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
        for i in range(len(a) + 1):
            dp[i][0] = i
        for j in range(len(b) + 1):
            dp[0][j] = j
        for i in range(1, len(a) + 1):
            for j in range(1, len(b) + 1):
                if a[i - 1] == b[j - 1]:
                    dp[i][j] = dp[i - 1][j - 1]
                else:
                    dp[i][j] = 1 + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])
        return dp[len(a)][len(b)]
