"""CCS Entity & Semantic Role Recognizer (Subsystem 2: Semantic Interpretation).

Identifies named entities, concepts, technical domains, and semantic argument roles
(Agent, Predicate, Patient, Topic, Modifier) without pretrained black-box models.
"""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field


class EntityMention(BaseModel):
    """Structured representation of a recognized entity or concept mention."""

    surface: str
    canonical: str
    category: str  # concept, technology, person, organization, domain, metric, action
    role: str = "topic"  # agent, predicate, patient, topic, instrument, modifier
    start_char: int = 0
    end_char: int = 0
    confidence: float = 0.85
    metadata: dict[str, Any] = Field(default_factory=dict)


class EntityRecognizer:
    """Extracts entities, concepts, and semantic roles using syntactic patterns and lexicons."""

    # Curated structural categories for scientific, technical, and conversational domains
    TECH_INDICATORS = {
        "python", "rust", "c++", "javascript", "linux", "git", "docker", "kubernetes",
        "sql", "sqlite", "postgres", "fastapi", "uvicorn", "ddgs", "duckduckgo",
        "pytorch", "tensorflow", "transformer", "neural", "automaton", "compiler",
    }

    DOMAIN_INDICATORS = {
        "machine learning", "artificial intelligence", "autonomous agents", "distributed systems",
        "quantum computing", "robotics", "mathematics", "computer science", "biology",
        "physics", "linguistics", "epistemology", "economics", "communication",
        "symbolic reasoning", "natural language processing", "information theory",
    }

    ROLE_PREPOSITIONS = {
        "to": "recipient",
        "for": "beneficiary",
        "with": "instrument",
        "in": "domain",
        "on": "topic",
        "about": "topic",
        "by": "agent",
        "from": "source",
    }

    def __init__(self) -> None:
        pass

    def recognize(self, text_or_tokens: str | list[Any]) -> list[EntityMention]:
        """Extract entities and semantic concepts from text or token stream."""
        if isinstance(text_or_tokens, list):
            # If list of Token objects or strings
            text = " ".join(t.surface if hasattr(t, "surface") else str(t) for t in text_or_tokens)
        else:
            text = str(text_or_tokens)

        text_clean = text.strip()
        text_lower = text_clean.lower()
        mentions: list[EntityMention] = []
        seen_spans: set[tuple[int, int]] = set()

        # 1. Multi-word technical and scientific domains
        for domain in self.DOMAIN_INDICATORS:
            start = 0
            while True:
                idx = text_lower.find(domain, start)
                if idx == -1:
                    break
                end = idx + len(domain)
                # Word boundary check
                left_bound = (idx == 0 or not text_lower[idx - 1].isalnum())
                right_bound = (end == len(text_lower) or not text_lower[end].isalnum())
                if left_bound and right_bound and (idx, end) not in seen_spans:
                    seen_spans.add((idx, end))
                    mentions.append(
                        EntityMention(
                            surface=text_clean[idx:end],
                            canonical=domain,
                            category="domain",
                            role="topic",
                            start_char=idx,
                            end_char=end,
                            confidence=0.95,
                        )
                    )
                start = idx + 1

        # 2. Single-word technical systems and tools
        tokens = re.finditer(r"\b[A-Za-z0-9_\-\.]+\b", text_clean)
        for m in tokens:
            word = m.group(0)
            w_low = word.lower()
            span = (m.start(), m.end())

            # Skip if already captured in a multi-word domain
            if any(s[0] <= span[0] and span[1] <= s[1] for s in seen_spans):
                continue

            if w_low in self.TECH_INDICATORS:
                seen_spans.add(span)
                mentions.append(
                    EntityMention(
                        surface=word,
                        canonical=w_low,
                        category="technology",
                        role="topic",
                        start_char=span[0],
                        end_char=span[1],
                        confidence=0.92,
                    )
                )

        # 3. Capitalized Proper Names / System Names (e.g. Genesis, AURA, Turing, DuckDuckGo)
        proper_names = re.finditer(r"\b[A-Z][a-zA-Z0-9_\-]+\b", text_clean)
        for m in proper_names:
            word = m.group(0)
            w_low = word.lower()
            span = (m.start(), m.end())

            if any(s[0] <= span[0] and span[1] <= s[1] for s in seen_spans):
                continue
            if span[0] == 0 and w_low in {"what", "who", "why", "how", "when", "where", "can", "could", "is", "are", "do", "does", "hello", "hey", "hi", "explain"}:
                continue  # Skip sentence-initial function words

            category = "system" if w_low in {"genesis", "aura"} else "proper_name"
            seen_spans.add(span)
            mentions.append(
                EntityMention(
                    surface=word,
                    canonical=w_low,
                    category=category,
                    role="agent" if category == "system" else "topic",
                    start_char=span[0],
                    end_char=span[1],
                    confidence=0.88,
                )
            )

        # 4. Syntactic noun phrases via complement regex
        np_matches = re.finditer(
            r"\b(?:about|for|of|on|in|with|learning|studying|researching|developing)\s+([a-z0-9_\-\s]{3,35})\b",
            text_lower,
        )
        for m in np_matches:
            phrase = m.group(1).strip()
            # Clean trailing punctuation and articles
            phrase = re.sub(r"^(?:a|an|the|some|my|your|our)\s+", "", phrase).strip()
            if len(phrase.split()) <= 4 and phrase not in {"that", "it", "this", "something", "anything"}:
                start_c = text_lower.find(phrase, m.start())
                end_c = start_c + len(phrase) if start_c != -1 else m.end()
                span = (start_c, end_c)
                if not any(s[0] <= span[0] and span[1] <= s[1] for s in seen_spans):
                    seen_spans.add(span)
                    mentions.append(
                        EntityMention(
                            surface=text_clean[start_c:end_c] if start_c != -1 else phrase,
                            canonical=phrase,
                            category="concept",
                            role="topic",
                            start_char=start_c if start_c != -1 else m.start(),
                            end_char=end_c,
                            confidence=0.80,
                        )
                    )

        # Sort mentions by start character
        mentions.sort(key=lambda x: x.start_char)
        return mentions


global_entity_recognizer = EntityRecognizer()
