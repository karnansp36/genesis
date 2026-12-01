"""Semantic & Hierarchical Discourse Topic Tracker for Genesis.

Tracks topic hierarchy, detects topic shifts, and maintains the discourse stack.
"""

from __future__ import annotations

import re

STOP_WORDS = frozenset({
    "what", "is", "are", "do", "does", "the", "a", "an", "tell", "me",
    "about", "explain", "how", "why", "when", "where", "who", "can", "you",
    "i", "my", "your", "its", "their", "this", "that", "these", "those",
    "and", "or", "but", "not", "for", "with", "to", "of", "in", "on", "at",
    "by", "from", "as", "into", "like", "through", "after", "over", "between",
    "out", "against", "during", "without", "before", "under", "around", "among",
    "just", "also", "would", "could", "should", "will", "shall", "might",
})


class TopicTracker:
    """Discourse topic tracking with shift detection and hierarchical stack."""

    def __init__(self, max_topics: int = 8) -> None:
        self._topic_stack: list[str] = []
        self._max_topics = max_topics
        self._topic_history: list[tuple[str, int]] = []  # (topic, turn)
        self._current_turn: int = 0

    def update(self, query: str, detected_entities: list[str] | None = None) -> str | None:
        """Update topic stack based on query content and extracted entities."""
        self._current_turn += 1
        clean = query.lower()
        new_primary: str | None = None

        # Priority 1: Extracted entities
        if detected_entities:
            filtered_entities = [e.lower().strip() for e in detected_entities if e.lower().strip() not in STOP_WORDS]
            if filtered_entities:
                new_primary = filtered_entities[0]

        # Priority 2: Key content words
        if not new_primary:
            words = re.findall(r"\b[a-z]{3,}\b", clean)
            content_words = [w for w in words if w not in STOP_WORDS]
            if content_words:
                new_primary = content_words[0]

        if new_primary:
            if not self._topic_stack or self._topic_stack[-1] != new_primary:
                self._topic_stack.append(new_primary)
                if len(self._topic_stack) > self._max_topics:
                    self._topic_stack.pop(0)
                self._topic_history.append((new_primary, self._current_turn))
            return new_primary

        return self.get_primary_topic()

    def get_current_topics(self) -> list[str]:
        """Return the current topic stack."""
        return list(self._topic_stack)

    def get_primary_topic(self) -> str | None:
        """Return the most recent primary topic."""
        return self._topic_stack[-1] if self._topic_stack else None

    def pop_topic(self) -> str | None:
        """Pop the current topic when closed or completed, returning to prior topic."""
        if self._topic_stack:
            return self._topic_stack.pop()
        return None

    def reset(self) -> None:
        """Clear topic stack."""
        self._topic_stack.clear()
        self._topic_history.clear()
        self._current_turn = 0


# Global singleton topic tracker
global_topic_tracker = TopicTracker()
