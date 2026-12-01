"""Project Genesis // Cognitive AI
Phase 3: Cognitive Pipeline Orchestrator

Pipeline Sequence:
User Input
-> Input Understanding (InputIntelligence)
-> Semantic Interpretation (SemanticUnderstanding)
-> Intent Hypotheses (IntentInference)
-> Context & Reference Resolution (ReferenceResolver & MemoryEngine)
-> Goal Resolution (GoalManager & UserWorldModel)
-> Bounded Reasoning (ReasoningEngine, N <= 5, timeout < 1500ms)
-> Response Planning (ResponsePlanner, Ziya persona)
-> Quality & Safety Validation (QualitySafetyGate)
-> User Response
-> Learning & Evaluation (LearningEvaluationEngine)
"""

import asyncio
import hashlib
import time
import uuid
from typing import Any, Awaitable, Callable, Dict, List, Optional, Union

from ..contracts.models import UserMessage
from ..modules import (
    ConversationStateManager,
    GoalManager,
    InputIntelligence,
    IntentInference,
    LearningEvaluationEngine,
    MemoryEngine,
    PragmaticReasoning,
    QualitySafetyGate,
    ReasoningEngine,
    ReferenceResolver,
    SemanticUnderstanding,
    UserWorldModel,
    ResponsePlanner,
)


class CognitiveOrchestrator:
    def __init__(self, session_id: Optional[str] = None, user_id: str = "default-user") -> None:
        self.session_id = session_id or f"sess_{int(time.time() * 1000)}"
        self.user_id = user_id

        self.input_intelligence = InputIntelligence()
        self.semantic_understanding = SemanticUnderstanding()
        self.intent_inference = IntentInference()
        self.pragmatic_reasoning = PragmaticReasoning()
        self.conversation_state = ConversationStateManager(self.session_id)
        self.reference_resolver = ReferenceResolver()
        self.memory_engine = MemoryEngine()
        self.user_world_model = UserWorldModel(self.user_id)
        self.goal_manager = GoalManager()
        self.reasoning_engine = ReasoningEngine()
        self.response_planner = ResponsePlanner()
        self.quality_safety_gate = QualitySafetyGate()
        self.learning_engine = LearningEvaluationEngine()
        self.pending_permission: Optional[Dict[str, Any]] = None

    async def process_turn(
        self,
        input_data: Union[str, UserMessage],
        turn_metadata: Optional[Dict[str, Any]] = None,
        on_event: Optional[Callable[[Dict[str, Any]], Awaitable[None]]] = None,
    ) -> Dict[str, Any]:
        start_time = time.time()
        meta = turn_metadata or {}

        async def _emit(event: Dict[str, Any]) -> None:
            if on_event is not None:
                try:
                    await on_event(event)
                except Exception:
                    pass

        await _emit({"type": "status", "stage": "thinking", "session_id": self.session_id})

        # 1. UserMessage contract ingestion (Rule 11: preserve raw_text)
        if isinstance(input_data, str):
            user_message = UserMessage(
                message_id=f"msg_{int(time.time() * 1000)}_{hashlib.md5(input_data.encode()).hexdigest()[:4]}",
                session_id=self.session_id,
                raw_text=input_data,
                timestamp=time.time(),
                channel=meta.get("channel", "web"),
                metadata=meta,
            )
        else:
            user_message = input_data

        # 1b. Resolve pending explicit job permission if awaiting user decision
        if self.pending_permission is not None:
            decision = str(meta.get("permission_decision", "")).strip().lower()
            raw_lower = user_message.raw_text.strip().lower()
            is_approve = decision == "approve" or raw_lower in {
                "yes", "yep", "yeah", "approve", "approved", "proceed", "confirm", "do it", "ok", "okay", "go ahead"
            }
            is_deny = decision == "deny" or raw_lower in {
                "no", "nope", "deny", "denied", "cancel", "stop", "abort", "don't", "dont"
            }
            if is_approve or is_deny:
                pending = self.pending_permission
                self.pending_permission = None
                if is_approve:
                    reply_text = (
                        f"Permission granted. Proceeding with: {pending['job_description']}."
                    )
                    perm_status = "approved"
                else:
                    reply_text = (
                        f"Understood — I cancelled the job ({pending['job_description']}) and made no changes."
                    )
                    perm_status = "denied"

                elapsed_ms = int((time.time() - start_time) * 1000)
                await asyncio.to_thread(
                    self.memory_engine.store,
                    record_type="episodic_block",
                    payload={
                        "user_raw": user_message.raw_text,
                        "user_normalized": user_message.raw_text,
                        "agent_response": reply_text,
                        "intent_id": "permission_decision",
                        "action_type": f"permission_{perm_status}",
                        "latency_ms": elapsed_ms,
                    },
                )
                return {
                    "user_response": reply_text,
                    "plan": None,
                    "validation": None,
                    "evidence": None,
                    "top_intent": "permission_decision",
                    "turn_count": self.conversation_state.turn_index,
                    "latency_ms": elapsed_ms,
                    "needs_clarification": False,
                    "clarification_options": [],
                    "requires_permission": False,
                    "permission_request": None,
                    "permission_status": perm_status,
                }

        # 2. Input Understanding & Normalization
        normalized_input = self.input_intelligence.process(user_message)

        # 3. Semantic Interpretation
        semantic_rep = self.semantic_understanding.process(normalized_input)

        # 4. Conversation State
        current_state = self.conversation_state.get_state()

        # 5. Reference & Anaphora Resolution
        ref_resolution = self.reference_resolver.resolve(
            normalized_input, semantic_rep, current_state
        )

        # 6. Intent Inference (calibrated via self-learning engine)
        raw_hypotheses = self.intent_inference.process(
            normalized_input, semantic_rep, current_state
        )
        hypotheses = [
            hyp.model_copy(
                update={
                    "confidence": self.learning_engine.calibrate_confidence(
                        hyp.intent_id, hyp.confidence
                    )
                }
            )
            for hyp in raw_hypotheses
        ]
        top_hypothesis = hypotheses[0]

        # 7. Pragmatic Reasoning
        pragmatics = self.pragmatic_reasoning.process(
            normalized_input, semantic_rep, hypotheses, current_state
        )

        # 8. Memory Retrieval (non-blocking)
        recalled = await asyncio.to_thread(
            self.memory_engine.recall, normalized_input.normalized_text, 3
        )

        # 9. Goal Resolution (Rule 10: Inferred intents produce HYPOTHESIZED goals only)
        if top_hypothesis.intent_id == "execute_command":
            self.goal_manager.propose_goal(
                description=f"Execute {ref_resolution.get('resolved_text')}",
                confidence=top_hypothesis.confidence,
            )

        await _emit({"type": "status", "stage": "reasoning", "session_id": self.session_id})

        # 10. Bounded Reasoning (N <= 5, < 1500ms, non-blocking async)
        reasoning_outcome = await self.reasoning_engine.reason_async(
            normalized_input=normalized_input,
            semantic_rep=semantic_rep,
            hypotheses=hypotheses,
            pragmatics=pragmatics,
            cognitive_state=current_state,
            memories=recalled,
        )

        await _emit({"type": "status", "stage": "polishing", "session_id": self.session_id})

        async def _on_token(delta: str) -> None:
            await _emit({"type": "token", "delta": delta, "session_id": self.session_id})

        # 11. Response Planning (Ziya persona, non-blocking async)
        response_plan = await self.response_planner.plan_async(
            action_type=reasoning_outcome["recommended_action"],
            normalized_input=normalized_input,
            top_hypothesis=top_hypothesis,
            reasoning_evidence=reasoning_outcome["evidence"],
            pragmatics=pragmatics,
            cognitive_state=current_state,
            reference_resolution=ref_resolution,
            conversation_history=meta.get("history"),
            on_token=_on_token if on_event is not None else None,
            is_master_admin=bool(meta.get("is_master_admin", False)),
        )

        # 12. Quality & Safety Gate (Rule 9 audit)
        validation_result = self.quality_safety_gate.validate(response_plan)
        final_user_response = validation_result.sanitized_output

        # 13. State & Memory Updates
        salient_entities = [e.name for e in semantic_rep.entities]
        new_topic = (
            salient_entities[0]
            if salient_entities
            else (top_hypothesis.domain if top_hypothesis.domain != "general" else current_state.active_topic)
        )

        self.conversation_state.advance_turn(
            new_topic=new_topic,
            new_concept=salient_entities[0] if salient_entities else current_state.active_concept,
            discourse_entities=salient_entities,
            unconfirmed_hypotheses=hypotheses[:3],
        )

        # Commit turn to SHA-256 hash-chained ledger (non-blocking)
        elapsed_ms = int((time.time() - start_time) * 1000)
        await asyncio.to_thread(
            self.memory_engine.store,
            record_type="episodic_block",
            payload={
                "user_raw": user_message.raw_text,
                "user_normalized": normalized_input.normalized_text,
                "agent_response": final_user_response,
                "intent_id": top_hypothesis.intent_id,
                "action_type": response_plan.action_type,
                "latency_ms": elapsed_ms,
            },
        )

        # 14. Learning & Evaluation Recording (non-blocking)
        await asyncio.to_thread(
            self.learning_engine.record_evaluation,
            turn_id=f"turn_{self.conversation_state.turn_index}",
            predicted_intent=top_hypothesis.intent_id,
            confidence=top_hypothesis.confidence,
            is_correct=top_hypothesis.confidence >= 0.70,
            clarification_needed=reasoning_outcome["needs_clarification"],
            clarification_triggered=response_plan.action_type == "clarify_ambiguity",
        )

        requires_permission = response_plan.action_type == "task_execution"
        permission_request: Optional[Dict[str, Any]] = None
        if requires_permission:
            action_id = f"perm_{uuid.uuid4().hex[:8]}"
            permission_request = {
                "action_id": action_id,
                "job_description": user_message.raw_text.strip(),
                "target": response_plan.target_concept or "system",
                "risk_level": "medium",
                "options": ["Approve & Proceed", "Deny / Cancel"],
            }
            self.pending_permission = permission_request

        needs_clarification = response_plan.action_type == "clarify_ambiguity"
        clarification_options: List[str] = []
        if needs_clarification:
            clarification_options = [
                "Explain what you mean in more detail",
                "Check system status",
                "Show recent context",
            ]

        return {
            "user_response": final_user_response,
            "plan": response_plan,
            "validation": validation_result,
            "evidence": reasoning_outcome["evidence"],
            "top_intent": top_hypothesis.intent_id,
            "turn_count": self.conversation_state.turn_index,
            "latency_ms": elapsed_ms,
            "needs_clarification": needs_clarification,
            "clarification_options": clarification_options,
            "requires_permission": requires_permission,
            "permission_request": permission_request,
            "permission_status": None,
        }
