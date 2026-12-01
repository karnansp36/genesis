"""Project Genesis // Cognitive AI
Module 5: Conversation State Manager

Responsibility:
Maintains dialogue turns, discourse focus stack, conversational context,
active topic, and topic shift detection. Produces CognitiveState contract.
"""

from typing import List, Optional
from ..contracts.models import CognitiveState, IntentHypothesis


class ConversationStateManager:
    def __init__(self, session_id: str = "default-session") -> None:
        self.session_id = session_id
        self.turn_index = 0
        self.active_topic = "general"
        self.active_concept = "system_overview"
        self.discourse_stack: List[str] = []
        self.unconfirmed_hypotheses: List[IntentHypothesis] = []

    def get_state(self) -> CognitiveState:
        return CognitiveState(
            session_id=self.session_id,
            turn_index=self.turn_index,
            active_topic=self.active_topic,
            active_concept=self.active_concept,
            discourse_stack=list(self.discourse_stack),
            unconfirmed_hypotheses=list(self.unconfirmed_hypotheses),
        )

    def advance_turn(
        self,
        new_topic: Optional[str] = None,
        new_concept: Optional[str] = None,
        discourse_entities: Optional[List[str]] = None,
        unconfirmed_hypotheses: Optional[List[IntentHypothesis]] = None,
    ) -> CognitiveState:
        self.turn_index += 1

        if new_topic and new_topic != self.active_topic:
            if self.active_topic != "general" and self.active_topic not in self.discourse_stack:
                self.discourse_stack.append(self.active_topic)
            self.active_topic = new_topic

        if new_concept:
            self.active_concept = new_concept

        if discourse_entities:
            for entity in discourse_entities:
                if entity not in self.discourse_stack:
                    self.discourse_stack.append(entity)
            if len(self.discourse_stack) > 10:
                self.discourse_stack = self.discourse_stack[-10:]

        if unconfirmed_hypotheses is not None:
            self.unconfirmed_hypotheses = unconfirmed_hypotheses

        return self.get_state()

    def reset(self) -> None:
        self.turn_index = 0
        self.active_topic = "general"
        self.active_concept = "system_overview"
        self.discourse_stack = []
        self.unconfirmed_hypotheses = []
