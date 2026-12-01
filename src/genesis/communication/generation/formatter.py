"""CCS Output Formatter and Surface Grammar Refinement.

Cleans grammatical fragments, selects phonetic articles ('a' vs 'an'),
and formats responses according to conversational registers.
"""

from __future__ import annotations

import re


def choose_article(word: str) -> str:
    """Return 'an' or 'a' according to standard English phonetic rules."""
    w = word.strip().lower()
    if not w:
        return "a"
    if w.startswith(("a", "e", "i", "o", "u")) and not w.startswith(("uni", "use", "one", "eu")):
        return "an"
    return "a"


def clean_grammatical_fragment(fragment: str) -> str:
    """Clean robotic template artifacts like 'it is a essential' or 'can perform be'."""
    text = fragment.strip()
    # Fix 'a essential' -> 'an essential'
    text = re.sub(r"\ba ([aeiou][a-z]+)\b", r"an \1", text, flags=re.IGNORECASE)
    # Remove degenerate fragments
    text = re.sub(r"\bcan perform (be|is|are|have|has)\b", r"serves to \1", text, flags=re.IGNORECASE)
    text = re.sub(r"\bis a essential\b", "is an essential component", text, flags=re.IGNORECASE)
    text = re.sub(r"\bis an essential\b", "is an essential component", text, flags=re.IGNORECASE)
    return text


class OutputFormatter:
    """Formats final output for presentation to the user."""

    def format(self, text: str, style: str = "conversational") -> str:
        """Format and polish text for output."""
        cleaned = clean_grammatical_fragment(text)
        return cleaned.strip()


global_output_formatter = OutputFormatter()
