"""Context-Aware Dialogue Manager for Genesis Natural Human Communication.

Tracks multi-turn dialogue state, resolves anaphoric references, identifies
topic continuity vs topic transitions, and maintains human common ground.
"""

from __future__ import annotations

import re

from .intent_parser import CommunicativeIntent, IntentParser, UtteranceAnalysis, global_intent_parser
from .reference_resolution import global_reference_resolver
from .state import DialogueState


class DialogueManager:
    """Manages dialogue state, discourse context, and communicative turn transitions."""

    def __init__(self, parser: IntentParser | None = None) -> None:
        self.parser = parser or global_intent_parser
        self.state = DialogueState()

    def process_turn(
        self, user_utterance: str, history: list[dict[str, str]] | None = None
    ) -> UtteranceAnalysis:
        """Parse incoming message with full discourse context and state tracking."""
        raw_text = user_utterance.strip()
        text_lower = raw_text.lower()
        clean = re.sub(r"[^\w\s]", "", text_lower).strip()

        # Synchronize from external chat history if internal turns are empty
        if not self.state.turn_history and history:
            for item in history:
                role = item.get("role", "")
                content = item.get("content", "")
                if role == "user" and content:
                    self.state.topic_stack.append(content[:25])

        active_topic = self.state.current_topic or (self.state.topic_stack[-1] if self.state.topic_stack else None)
        last_intent = self.state.last_intent

        # Resolve anaphoric references using discourse state
        res = global_reference_resolver.resolve(raw_text, state=self.state)
        text_for_parsing = res.resolved_query if res.is_resolved else raw_text

        # Parse communicative intent
        analysis = self.parser.parse(
            text_for_parsing,
            context_topic=active_topic,
            last_intent=last_intent,
        )

        if res.antecedent and res.antecedent not in analysis.target_entities:
            analysis.target_entities.insert(0, res.antecedent)

        # Resolve anaphoric references (e.g. "it", "that", "this")
        resolved_entities = self._resolve_entities(analysis, raw_text)
        analysis.target_entities = resolved_entities

        # Extract and update user profile facts
        self._extract_user_facts(analysis, clean)

        # Update topic tracking
        current_topic = self._determine_topic(analysis, active_topic)
        if current_topic:
            self.state.current_topic = current_topic
            if not self.state.topic_stack or self.state.topic_stack[-1] != current_topic:
                self.state.topic_stack.append(current_topic)

        return analysis

    def record_turn(
        self, user_text: str, reply: str, analysis: UtteranceAnalysis
    ) -> None:
        """Commit turn results into dialogue memory."""
        self.state.add_turn(
            user_text=user_text,
            genesis_reply=reply,
            intent=analysis.primary_intent,
            topic=self.state.current_topic,
            entities=analysis.target_entities,
        )

    def _resolve_entities(self, analysis: UtteranceAnalysis, raw_text: str) -> list[str]:
        """Resolve pronouns ('it', 'that') using active topic stack or entities."""
        entities = list(analysis.target_entities)
        lower = raw_text.lower()
        pronouns = {"it", "that", "this", "they", "them"}
        words = lower.split()

        # If user refers to a pronoun without specific noun, anchor to active topic
        if any(p in words for p in pronouns) or not entities:
            if self.state.current_topic and self.state.current_topic not in entities:
                entities.append(self.state.current_topic)
            elif self.state.topic_stack:
                for top in reversed(self.state.topic_stack):
                    if top not in entities:
                        entities.append(top)
                        break

        # Register entities
        for ent in entities:
            ent_clean = ent.lower().strip()
            if ent_clean:
                self.state.entity_registry.setdefault(ent_clean, {"first_seen_turn": self.state.turn_count + 1})

        return entities

    def _extract_user_facts(self, analysis: UtteranceAnalysis, clean: str) -> None:
        """Extract explicit user attributes and interests from discourse."""
        # 1. Learning activities: "I am learning Python" -> studying: Python
        if "learning" in clean or "studying" in clean:
            match = re.search(r"(?:learning|studying)\s+([a-zA-Z0-9_\+#]+)", clean)
            if match:
                self.state.update_user_fact("studying_subject", match.group(1).title())

        # 2. Experience level: "I am a beginner", "I started recently"
        if any(w in clean for w in ["beginner", "novice", "newbie", "just started", "started recently"]):
            self.state.update_user_fact("experience_level", "beginner")

        # 3. Specific struggle / focus: "Understanding loops", "Struggling with recursion"
        if analysis.primary_intent == CommunicativeIntent.USER_STRUGGLE_STATEMENT:
            struggle = analysis.target_entities[0] if analysis.target_entities else clean
            self.state.update_user_fact("current_challenge", struggle)

        # 4. Likes / Preferences: "I love coffee", "My favorite is pour over"
        if "love" in clean or "favorite" in clean or "prefer" in clean or "enjoy" in clean:
            for item in ["coffee", "tea", "espresso", "python", "rust", "math", "chess", "gaming", "music"]:
                if item in clean:
                    self.state.update_user_fact(f"likes_{item}", True)

    def _determine_topic(self, analysis: UtteranceAnalysis, active_topic: str | None) -> str:
        """Identify topic evolution across turns."""
        if analysis.target_entities:
            return analysis.target_entities[0]
        if analysis.primary_intent in [CommunicativeIntent.SOCIAL_GREETING, CommunicativeIntent.SOCIAL_CHECKIN]:
            return active_topic or "general_chat"
        return active_topic or "general_chat"

    def reset(self) -> None:
        """Reset conversation state for new dialogue session."""
        self.state = DialogueState()


# Global singleton dialogue manager
global_dialogue_manager = DialogueManager()
