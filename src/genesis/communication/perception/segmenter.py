"""CCS Sentence Segmenter — splits text into individual sentences."""
from __future__ import annotations
import re

# Common abbreviations that should NOT trigger sentence splits
ABBREVIATIONS = frozenset([
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "vs",
    "etc", "eg", "ie", "al", "et", "ph", "st", "ave",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug",
    "sep", "oct", "nov", "dec",
])


class SentenceSegmenter:
    """Split a text passage into individual sentences.

    Handles abbreviations like Mr., Dr., etc. to avoid false splits.
    """

    def segment(self, text: str) -> list[str]:
        """Segment text into a list of sentences.

        Args:
            text: Input text, possibly multi-sentence.

        Returns:
            List of sentence strings.
        """
        if not text.strip():
            return []

        # Protect abbreviations with a placeholder
        protected = text
        for abbr in ABBREVIATIONS:
            # Match "Mr." or "Dr." etc. (case-insensitive)
            pattern = r"\b(" + abbr + r")\."
            protected = re.sub(pattern, r"\1<DOT>", protected, flags=re.IGNORECASE)

        # Split on sentence-ending punctuation
        parts = re.split(r"(?<=[.!?])\s+", protected)

        # Restore protected dots and clean up
        sentences = []
        for part in parts:
            part = part.replace("<DOT>", ".").strip()
            if part:
                sentences.append(part)

        return sentences if sentences else [text.strip()]
