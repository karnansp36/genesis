"""CCS Input Normalizer — cleans and standardizes raw text input."""
from __future__ import annotations
import re
import unicodedata


CONTRACTIONS: dict[str, str] = {
    "don't": "do not",
    "dont": "do not",
    "can't": "cannot",
    "cant": "cannot",
    "won't": "will not",
    "wont": "will not",
    "i'm": "i am",
    "im": "i am",
    "it's": "it is",
    "its a": "it is a",
    "i've": "i have",
    "i'd": "i would",
    "i'll": "i will",
    "you're": "you are",
    "you've": "you have",
    "you'll": "you will",
    "you'd": "you would",
    "he's": "he is",
    "she's": "she is",
    "we're": "we are",
    "we've": "we have",
    "we'll": "we will",
    "they're": "they are",
    "they've": "they have",
    "they'll": "they will",
    "that's": "that is",
    "thats": "that is",
    "there's": "there is",
    "theres": "there is",
    "isn't": "is not",
    "isnt": "is not",
    "aren't": "are not",
    "arent": "are not",
    "wasn't": "was not",
    "wasnt": "was not",
    "weren't": "were not",
    "werent": "were not",
    "haven't": "have not",
    "havent": "have not",
    "hasn't": "has not",
    "hasnt": "has not",
    "hadn't": "had not",
    "hadnt": "had not",
    "wouldn't": "would not",
    "wouldnt": "would not",
    "shouldn't": "should not",
    "shouldnt": "should not",
    "couldn't": "could not",
    "couldnt": "could not",
    "didn't": "did not",
    "didnt": "did not",
    "doesn't": "does not",
    "doesnt": "does not",
    "what's": "what is",
    "whats": "what is",
    "how's": "how is",
    "hows": "how is",
    "who's": "who is",
    "whos": "who is",
    "where's": "where is",
    "wheres": "where is",
    "let's": "let us",
    "lets": "let us",
}


class InputNormalizer:
    """Normalize raw text input for downstream linguistic processing.

    Handles: lowercasing, Unicode normalization, whitespace cleanup,
    contraction expansion.
    """

    def normalize(self, text: str) -> str:
        """Normalize text: lowercase, Unicode fix, whitespace, expand contractions.

        Args:
            text: Raw input string.

        Returns:
            Normalized string ready for tokenization.
        """
        # Unicode normalization
        text = unicodedata.normalize("NFC", text)
        # Lowercase
        text = text.lower()
        # Expand contractions
        text = self.expand_contractions(text)
        # Collapse multiple whitespace into single space
        text = re.sub(r"\s+", " ", text)
        # Strip leading/trailing whitespace
        text = text.strip()
        return text

    def expand_contractions(self, text: str) -> str:
        """Expand contractions like don't → do not.

        Args:
            text: Text (should already be lowercased).

        Returns:
            Text with contractions expanded.
        """
        # Sort by length descending to match longest first
        for contraction, expansion in sorted(CONTRACTIONS.items(), key=lambda x: -len(x[0])):
            # Use word boundaries to avoid partial matches
            pattern = r"\b" + re.escape(contraction) + r"\b"
            text = re.sub(pattern, expansion, text, flags=re.IGNORECASE)
        return text
