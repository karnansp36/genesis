"""Web noise cleaner and text quality filter for semantic ingestion."""

from __future__ import annotations

import re

# Web boilerplate and UI fragments to strictly eliminate
BOILERPLATE_PATTERNS = [
    re.compile(
        r"\b(log\s+in|sign\s+in|sign\s+up|subscribe|cookie|cookies|privacy\s+policy|terms\s+of\s+service)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(click\s+here|read\s+more|share\s+this|comments?|turn\s+on\s+notifications?|advertisement)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(all\s+rights\s+reserved|copyright\s+\d{4}|follow\s+us|newsletter)\b", re.IGNORECASE
    ),
    re.compile(
        r"\b(delete|browse|download\s+app|menu|search\s+with\s+bing|google\s+play)\b", re.IGNORECASE
    ),
]

# Patterns where "you" is used as UI instruction rather than factual knowledge
SECOND_PERSON_NOISE = re.compile(
    r"\b(you\s+(can|could|should|must|will|may|might)\s+(still\s+)?"
    r"(click|login|log|sign|visit|download|see|find|use|check|browse|post|search|view|comment))\b",
    re.IGNORECASE,
)


def is_clean_informative_sentence(sentence: str, subject_keywords: list[str] | None = None) -> bool:
    """Check if a sentence contains clean factual knowledge rather than web UI boilerplate."""
    s = sentence.strip()

    # Length filters: ignore tiny fragments or giant run-ons
    if len(s) < 15 or len(s) > 400:
        return False

    # Check for boilerplate web text
    for pattern in BOILERPLATE_PATTERNS:
        if pattern.search(s):
            return False

    # Check for site instructions ("you can log in below", "you can search with...")
    if SECOND_PERSON_NOISE.search(s):
        return False

    # Must contain at least a few words
    words = s.split()
    if len(words) < 4:
        return False

    # If subject keywords provided, sentence must be relevant to the subject
    if subject_keywords:
        s_lower = s.lower()
        if not any(k.lower() in s_lower for k in subject_keywords):
            return False

    return True


def filter_clean_sentences(text: str, subject_keywords: list[str] | None = None) -> list[str]:
    """Split text into sentences and filter out web noise and boilerplate."""
    raw_sentences = re.split(r"(?<=[.!?])\s+", text)
    clean: list[str] = []
    for s in raw_sentences:
        clean_s = s.strip()
        if is_clean_informative_sentence(clean_s, subject_keywords):
            clean.append(clean_s)
    return clean
