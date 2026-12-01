"""CCS Paragraph Builder & Coherence Realizer (Subsystem 11: NLG).

Assembles planned sentence structures into cohesive, flowing paragraphs with proper
grammatical cohesion, capitalization, and discourse markers.
"""

from __future__ import annotations

import re

from .sentence_planner import SentencePlan


class ParagraphBuilder:
    """Assembles planned sentences into polished, coherent natural language discourse."""

    def __init__(self) -> None:
        pass

    def build_from_plans(self, plans: list[SentencePlan]) -> str:
        """Realize sentence plans into a coherent paragraph."""
        sentences: list[str] = []

        for p in plans:
            raw = p.core_assertion.strip()
            # Ensure proper capitalization of assertion
            if raw and raw[0].islower():
                raw = raw[0].upper() + raw[1:]

            if p.discourse_marker:
                marker = p.discourse_marker.strip()
                if marker.endswith(","):
                    # e.g. "Furthermore, machine learning enables..."
                    if raw and raw[0].isupper() and not raw.startswith(("I ", "Genesis", "AURA")):
                        raw = raw[0].lower() + raw[1:]
                    sent = f"{marker} {raw}"
                else:
                    # e.g. "Think of it like learning to ride a bike"
                    if raw and raw[0].isupper() and not raw.startswith(("I ", "Genesis")):
                        raw = raw[0].lower() + raw[1:]
                    sent = f"{marker} {raw}"
            else:
                sent = raw

            # Ensure terminal punctuation
            if not re.search(r"[.!?]$", sent):
                sent += "."

            sentences.append(sent)

        return " ".join(sentences)

    def build(self, sentences: list[str]) -> str:
        """Join a list of sentence strings with clean spacing and terminal punctuation."""
        clean_sents = []
        for s in sentences:
            clean = s.strip()
            if not clean:
                continue
            if clean[0].islower():
                clean = clean[0].upper() + clean[1:]
            if not re.search(r"[.!?]$", clean):
                clean += "."
            clean_sents.append(clean)
        return " ".join(clean_sents)


global_paragraph_builder = ParagraphBuilder()
