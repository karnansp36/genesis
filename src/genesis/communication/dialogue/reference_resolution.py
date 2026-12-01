"""Syntactic & Anaphoric Reference Resolution Engine for Genesis.

Resolves personal and demonstrative pronouns ('it', 'that', 'this', 'they', 'them')
to their correct antecedent entities by inspecting conversational history and syntactic heads.
"""

from __future__ import annotations

import re
from typing import Any

REFERENCE_PRONOUNS = frozenset({"it", "that", "this", "they", "them", "its", "their", "he", "she", "these", "those"})
STOP_WORDS = frozenset({
    "what", "is", "are", "do", "does", "the", "a", "an", "tell", "me",
    "about", "explain", "how", "why", "when", "where", "who", "can", "you",
    "i", "my", "your", "its", "their", "and", "or", "but", "so", "for",
    "play", "playing", "know", "knows", "love", "like", "makes", "make",
    "take", "takes", "think", "around", "minute", "second", "busy", "free",
    "item", "things", "thing", "good", "great", "well", "ever",
})


class ResolvedReference(str):
    """Resolved query string with metadata attributes for backward compatibility."""

    resolved_query: str
    is_resolved: bool
    antecedent: str | None

    def __new__(
        cls,
        resolved_query: str,
        is_resolved: bool = False,
        antecedent: str | None = None,
    ) -> ResolvedReference:
        obj = str.__new__(cls, resolved_query)
        obj.resolved_query = resolved_query
        obj.is_resolved = is_resolved
        obj.antecedent = antecedent
        return obj


class ReferenceResolver:
    """Resolves anaphoric pronouns to salient conversational antecedents."""

    def __init__(self) -> None:
        self._salient_entities: list[str] = []

    def resolve(
        self,
        query: str,
        turn_history: list[tuple[str, str]] | None = None,
        active_topic: str | None = None,
        state: Any = None,
    ) -> ResolvedReference:
        """Resolve pronouns in query using conversation history, topic stack, or dialogue state."""
        q_lower = query.lower()
        tokens = re.findall(r"\b[a-z']+\b", q_lower)

        # Extract context from state object if provided
        if state is not None:
            if not active_topic:
                active_topic = getattr(state, "current_topic", None)
                if not active_topic and getattr(state, "topic_stack", None):
                    active_topic = state.topic_stack[-1]
            if turn_history is None and getattr(state, "turn_history", None):
                turn_history = [
                    (getattr(t, "user_utterance", ""), getattr(t, "genesis_response", ""))
                    for t in state.turn_history
                ]

        # Quick check: does the query contain reference pronouns?
        if not any(t in REFERENCE_PRONOUNS for t in tokens):
            return ResolvedReference(query, is_resolved=False, antecedent=None)

        antecedent = None

        # 1. Check last entity from recent turn history
        if turn_history:
            antecedent = self._find_last_entity(turn_history)

        # 2. Fall back to active topic
        if not antecedent and active_topic:
            antecedent = active_topic

        if not antecedent:
            return ResolvedReference(query, is_resolved=False, antecedent=None)

        # Replace standalone pronouns with antecedent
        resolved = query
        for pron in ["it", "that", "this"]:
            pattern = rf"\b{pron}\b"
            if re.search(pattern, resolved, flags=re.IGNORECASE):
                resolved = re.sub(pattern, antecedent, resolved, count=1, flags=re.IGNORECASE)
                return ResolvedReference(resolved, is_resolved=True, antecedent=antecedent)

        return ResolvedReference(resolved, is_resolved=False, antecedent=antecedent)

    def _find_last_entity(self, turn_history: list[tuple[str, str]]) -> str | None:
        """Extract candidate antecedent entity from the most recent turns."""
        for user_msg, sys_reply in reversed(turn_history):
            extracted = self._extract_noun_phrases(user_msg)
            if extracted:
                return extracted[-1]
            extracted_sys = self._extract_noun_phrases(sys_reply)
            if extracted_sys:
                return extracted_sys[0]
        return None

    def _extract_noun_phrases(self, text: str) -> list[str]:
        """Simple rule-based heuristic extraction of candidate entities."""
        clean = text.lower()
        patterns = [
            r"(?:what is|what are|explain|about|define|understand|studying|learning)\s+([a-zA-Z0-9_\s]{3,25})",
            r"(?:called|named)\s+([a-zA-Z0-9_\s]{3,25})",
        ]
        for pat in patterns:
            match = re.search(pat, clean)
            if match:
                candidate = match.group(1).strip("?.!,")
                words = [w for w in candidate.split() if w not in STOP_WORDS]
                if words:
                    return [" ".join(words)]

        words = re.findall(r"\b[a-z]{3,}\b", clean)
        substantive = [w for w in words if w not in STOP_WORDS and len(w) > 3]
        return substantive


# Global singleton reference resolver
global_reference_resolver = ReferenceResolver()
