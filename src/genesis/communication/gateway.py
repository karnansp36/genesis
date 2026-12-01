"""AURA CCS Main Communication Gateway.

Unified entry point for open-ended, neuro-symbolic conversational intelligence.
Implements the full 7-stage cognitive communication pipeline:
Perception ➔ Semantics ➔ Pragmatics & Affect ➔ Dialogue & Grounding ➔ Reasoning & Planning ➔ Surface NLG ➔ Self-Evaluation.
"""

from __future__ import annotations

import time
from typing import Any

from genesis.communication.perception.normalizer import InputNormalizer
from genesis.communication.perception.tokenizer import Tokenizer
from genesis.communication.perception.morphology import MorphologicalAnalyzer
from genesis.communication.perception.syntax import SyntaxAnalyzer
from genesis.communication.semantics.lexical import LexicalKnowledgeEngine
from genesis.communication.dialogue.manager import DialogueManager, global_dialogue_manager
from genesis.communication.dialogue.affect import global_affect_engine
from genesis.communication.dialogue.pragmatics import global_pragmatics_engine
from genesis.communication.dialogue.grounding import global_common_ground
from genesis.communication.dialogue.reference_resolution import ReferenceResolver
from genesis.communication.dialogue.topic_tracking import TopicTracker
from genesis.communication.response.planner import ResponsePlanner, global_response_planner
from genesis.communication.evaluation.conversational_evaluator import (
    ConversationalResponseEvaluator,
    global_conversational_evaluator,
)
from genesis.communication.generation.formatter import clean_grammatical_fragment


class CommunicationGateway:
    """Main conversational gateway providing grounded, empathetic, open-ended human dialogue."""

    def __init__(
        self,
        memory_system: Any = None,
        dialogue_manager: DialogueManager | None = None,
        response_planner: ResponsePlanner | None = None,
        evaluator: ConversationalResponseEvaluator | None = None,
    ) -> None:
        """Initialize the CommunicationGateway with all cognitive subsystems."""
        self._memory_system = memory_system
        self.normalizer = InputNormalizer()
        self.tokenizer = Tokenizer()
        self.morph = MorphologicalAnalyzer()
        self.syntax = SyntaxAnalyzer()
        self.lexicon = LexicalKnowledgeEngine()

        self.dialogue_manager = dialogue_manager or global_dialogue_manager
        self.affect_engine = global_affect_engine
        self.pragmatics_engine = global_pragmatics_engine
        self.common_ground = global_common_ground
        self.ref_resolver = ReferenceResolver()
        self.topic_tracker = TopicTracker()

        self.response_planner = response_planner or global_response_planner
        self.evaluator = evaluator or global_conversational_evaluator

        self._pipeline_trace: dict[str, Any] = {}

    def process(
        self,
        text: str,
        session_id: str = "default",
        kb: dict[str, Any] | None = None,
        current_goal: str = "General Knowledge",
    ) -> str:
        """Execute full 7-stage conversational intelligence pipeline.

        Args:
            text: Raw input text from user.
            session_id: Session identifier for conversational tracking.
            kb: Optional knowledge base dictionary for grounded factual queries.
            current_goal: Active cognitive or curriculum goal.

        Returns:
            Grounded, natural conversational response string.
        """
        start_time = time.time()
        raw_text = text.strip()
        if not raw_text:
            return "I'm right here whenever you'd like to talk or explore an idea!"

        # ---------------------------------------------------------------------
        # 1. PERCEPTION: Normalization, Tokenization, Morphology, Syntax
        # ---------------------------------------------------------------------
        normalized_text = self.normalizer.normalize(raw_text)
        tokens = self.tokenizer.tokenize(raw_text)
        lemmas = [self.morph.lemmatize(t.surface, t.pos) for t in tokens]

        # ---------------------------------------------------------------------
        # 2. PRAGMATICS & AFFECTIVE APPRAISAL
        # ---------------------------------------------------------------------
        affect = self.affect_engine.analyze(raw_text)
        active_topic = self.dialogue_manager.state.current_topic or None
        pragmatics = self.pragmatics_engine.interpret(raw_text, context_topic=active_topic)

        # ---------------------------------------------------------------------
        # 3. DIALOGUE STATE & REFERENCE RESOLUTION
        # ---------------------------------------------------------------------
        # Process communicative turn through Dialogue Manager (which resolves anaphora internally)
        analysis = self.dialogue_manager.process_turn(raw_text)
        resolved_query = analysis.clean_text

        # Update topic tracker
        updated_topic = self.topic_tracker.update(resolved_query, analysis.target_entities)
        if updated_topic:
            self.dialogue_manager.state.current_topic = updated_topic

        # Update common ground
        if analysis.target_entities:
            for ent in analysis.target_entities:
                self.common_ground.register_proposition(
                    subject=ent,
                    predicate="discussed_in",
                    object_val=self.dialogue_manager.state.current_topic or "conversation",
                    introduced_by="user",
                    turn_num=self.dialogue_manager.state.turn_count + 1,
                    evidence=raw_text,
                )

        # ---------------------------------------------------------------------
        # 4. RESPONSE PLANNING & REASONING
        # ---------------------------------------------------------------------
        planned_reply = self.response_planner.plan_response(
            analysis=analysis,
            state=self.dialogue_manager.state,
            kb=kb,
            current_goal=current_goal,
        )

        # ---------------------------------------------------------------------
        # 5. SURFACE REALIZATION & GRAMMATICAL REFINEMENT
        # ---------------------------------------------------------------------
        realized_reply = clean_grammatical_fragment(planned_reply)

        # ---------------------------------------------------------------------
        # 6. EVALUATION & COMMITMENT
        # ---------------------------------------------------------------------
        eval_result = self.evaluator.evaluate_response(
            user_utterance=raw_text,
            genesis_response=realized_reply,
            analysis=analysis,
        )

        # Record turn in dialogue memory
        self.dialogue_manager.record_turn(
            user_text=raw_text,
            reply=realized_reply,
            analysis=analysis,
        )

        # Record in episodic memory system if connected
        if self._memory_system and hasattr(self._memory_system, "record_experience"):
            try:
                from genesis.memory.events import EventType
                self._memory_system.record_experience(
                    EventType.OBSERVATION,
                    {
                        "type": "conversational_turn",
                        "user_utterance": raw_text,
                        "genesis_response": realized_reply,
                        "intent": analysis.primary_intent.value if hasattr(analysis.primary_intent, "value") else str(analysis.primary_intent),
                        "emotion": affect.primary_emotion.value,
                        "overall_quality": eval_result.overall_quality_score,
                    },
                    actor="communication_gateway",
                )
            except Exception:
                pass

        elapsed_ms = (time.time() - start_time) * 1000.0
        self._pipeline_trace = {
            "input": raw_text,
            "session_id": session_id,
            "normalized": normalized_text,
            "tokens_count": len(tokens),
            "lemmas": lemmas,
            "affect": {
                "emotion": affect.primary_emotion.value,
                "valence": affect.valence,
                "strategy": affect.recommended_strategy.value,
            },
            "pragmatics": {
                "speech_act": pragmatics.speech_act.value,
                "force": pragmatics.illocutionary_force.value,
                "is_indirect": pragmatics.is_indirect,
            },
            "active_topic": self.dialogue_manager.state.current_topic,
            "evaluation": {
                "quality_score": eval_result.overall_quality_score,
                "naturalness": eval_result.naturalness_score,
                "dict_leak": eval_result.dictionary_leak_detected,
            },
            "latency_ms": round(elapsed_ms, 2),
        }

        return realized_reply

    def get_pipeline_trace(self) -> dict[str, Any]:
        """Return debug info about the last pipeline execution."""
        return self._pipeline_trace

    def reset_session(self) -> None:
        """Reset all dialogue, common ground, and topic state."""
        self.dialogue_manager.reset()
        self.common_ground.reset()
        self.topic_tracker.reset()
        self._pipeline_trace = {}


# Global singleton communication gateway
global_communication_gateway = CommunicationGateway()
