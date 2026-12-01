"""Context-Aware Dialogue State for Natural Human Conversation in Genesis.

Maintains structured, multi-turn conversational context, user profile facts,
active entities, open conversational goals, and topic transitions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any

from .intent_parser import CommunicativeIntent


@dataclass
class DialogueTurn:
    """A single turn exchange in conversational memory."""

    turn_id: int
    user_utterance: str
    genesis_response: str
    intent: CommunicativeIntent
    topic: str
    entities: list[str]
    timestamp: float = field(default_factory=time.time)


@dataclass
class DialogueState:
    """Complete, persistent conversation state for an ongoing interaction."""

    session_id: str = "default"
    turn_count: int = 0
    current_topic: str = ""
    topic_stack: list[str] = field(default_factory=list)
    user_profile: dict[str, Any] = field(default_factory=dict)
    entity_registry: dict[str, dict[str, Any]] = field(default_factory=dict)
    turn_history: list[DialogueTurn] = field(default_factory=list)
    last_intent: CommunicativeIntent | None = None
    last_target: str = ""
    last_genesis_offer: str = ""
    unresolved_questions: list[str] = field(default_factory=list)
    mode: str = "CONVERSATIONAL"  # CONVERSATIONAL vs LEARNING

    def add_turn(
        self,
        user_text: str,
        genesis_reply: str,
        intent: CommunicativeIntent,
        topic: str,
        entities: list[str],
    ) -> None:
        """Record completed turn into memory."""
        self.turn_count += 1
        turn = DialogueTurn(
            turn_id=self.turn_count,
            user_utterance=user_text,
            genesis_response=genesis_reply,
            intent=intent,
            topic=topic,
            entities=entities,
        )
        self.turn_history.append(turn)
        if len(self.turn_history) > 50:
            self.turn_history = self.turn_history[-50:]

        self.last_intent = intent
        self.last_target = entities[0] if entities else topic
        if topic and (not self.topic_stack or self.topic_stack[-1] != topic):
            self.topic_stack.append(topic)
            if len(self.topic_stack) > 10:
                self.topic_stack = self.topic_stack[-10:]
        self.current_topic = topic

    def update_user_fact(self, key: str, value: Any) -> None:
        """Store persistent user attributes established in dialogue."""
        self.user_profile[key] = value

    def get_recent_history(self, limit: int = 6) -> list[DialogueTurn]:
        """Return the most recent dialogue turns for conversational context."""
        return self.turn_history[-limit:]
