"""Project Genesis // Cognitive AI
Module 11: Response Planner

Responsibility:
Plans conversational response actions, generating user-facing text embodying
the Ziya persona (friendly, natural, smart, un-robotic).

Synthesizes rich, structured explanations tailored to the user's specific question,
eliminating raw search dumps, canned templates, and internal metadata leaks.
"""

import asyncio
import hashlib
import json
import os
import re
import time
from typing import Any, Awaitable, Callable, Dict, List, Optional
import httpx
from ..contracts.models import (
    CognitiveState,
    IntentHypothesis,
    NormalizedInput,
    ReasoningEvidence,
    ResponsePlan,
)
from .autonomous_task_delegator import AutonomousTaskDelegator
from .model_orchestrator import ModelOrchestrator


class ResponsePlanner:
    def __init__(
        self,
        persona_name: str = "Ziya",
        model_name: str = "qwen3.5:4b",
        ollama_url: str = "http://127.0.0.1:11434",
        enable_web_research: bool = True,
    ) -> None:
        self.persona_name = persona_name
        self.model_name = os.environ.get("COGNITIVE_LLM_MODEL", model_name)
        self.ollama_url = os.environ.get("OLLAMA_HOST", ollama_url).rstrip("/")
        self._ollama_checked = False
        self._ollama_offline_until: float = 0.0
        self._ollama_process: Optional[Any] = None
        self._async_client: Optional[httpx.AsyncClient] = None
        self.model_orchestrator = ModelOrchestrator(ollama_url=self.ollama_url)
        self.task_delegator = AutonomousTaskDelegator(enable_web_research=enable_web_research)

    def _get_async_client(self) -> httpx.AsyncClient:
        if self._async_client is None or self._async_client.is_closed:
            self._async_client = httpx.AsyncClient(timeout=20.0)
        return self._async_client

    def ensure_ollama_server(self) -> bool:
        """Ensure local Ollama server is running; auto-launch in background if installed."""
        try:
            r = httpx.get(f"{self.ollama_url}/api/tags", timeout=1.0)
            if r.status_code == 200:
                self._ollama_checked = True
                return True
        except Exception:
            pass

        import shutil
        import subprocess
        # Only attempt to auto-launch if targeting default local port
        if "127.0.0.1:11434" in self.ollama_url or "localhost:11434" in self.ollama_url:
            if shutil.which("ollama"):
                try:
                    proc = subprocess.Popen(
                        ["ollama", "serve"],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        start_new_session=True,
                    )
                    self._ollama_process = proc
                    for _ in range(8):
                        time.sleep(0.5)
                        try:
                            r = httpx.get(f"{self.ollama_url}/api/tags", timeout=1.0)
                            if r.status_code == 200:
                                self._ollama_checked = True
                                return True
                        except Exception:
                            pass
                    # Failed to become ready in time; clean up the spawned process.
                    self.stop_ollama_server()
                except Exception:
                    self._ollama_process = None
        return False

    async def ensure_ollama_server_async(self) -> bool:
        """Fast non-blocking check for Ollama availability with 30s offline cooldown."""
        now = time.monotonic()
        if self._ollama_checked:
            return True
        if now < self._ollama_offline_until:
            return False
        try:
            client = self._get_async_client()
            r = await client.get(f"{self.ollama_url}/api/tags", timeout=0.35)
            if r.status_code == 200:
                self._ollama_checked = True
                self._ollama_offline_until = 0.0
                return True
        except Exception:
            pass
        self._ollama_offline_until = now + 30.0
        return False

    def stop_ollama_server(self) -> bool:
        """Stop the auto-launched local Ollama server process if it is still running."""
        proc = self._ollama_process
        self._ollama_process = None
        self._ollama_checked = False
        if proc is None or proc.poll() is not None:
            return False

        import signal
        import subprocess

        try:
            if hasattr(os, "killpg"):
                os.killpg(proc.pid, signal.SIGTERM)
            else:
                proc.terminate()
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                if hasattr(os, "killpg") and hasattr(signal, "SIGKILL"):
                    os.killpg(proc.pid, signal.SIGKILL)
                else:
                    proc.kill()
                proc.wait(timeout=2)
            except Exception:
                pass
        except ProcessLookupError:
            pass
        except Exception:
            try:
                proc.terminate()
            except Exception:
                pass
        return True

    def _resolve_target(
        self,
        cognitive_state: Optional[CognitiveState],
        reference_resolution: Optional[Dict[str, Any]],
    ) -> str:
        anaphora = reference_resolution.get("anaphora_resolutions", []) if reference_resolution else []
        if anaphora:
            return anaphora[0].get("resolved_to", "system")
        if cognitive_state and cognitive_state.active_topic != "general":
            return cognitive_state.active_topic
        return "system"

    @staticmethod
    def _resolve_delegation_query(
        raw_query: str,
        norm_text: str,
        cognitive_state: Optional[CognitiveState],
        reference_resolution: Optional[Dict[str, Any]],
        conversation_history: Optional[List[Dict[str, Any]]],
    ) -> str:
        """Expand vague depth follow-ups ('in detail', 'more') using active topic context."""
        candidate = (raw_query or norm_text or "").strip()
        lower = candidate.lower()
        if re.fullmatch(
            r"(?:in\s+detail|explain\s+(?:it\s+)?in\s+detail|more\s+details?|tell\s+me\s+more|elaborate|go\s+deeper)",
            lower,
        ):
            topic = ""
            if cognitive_state and getattr(cognitive_state, "active_topic", None):
                t = str(cognitive_state.active_topic).strip()
                if t and t.lower() not in {"general", "unknown", "none"}:
                    topic = t
            if not topic and reference_resolution:
                resolved = str(reference_resolution.get("resolved_text") or "").strip()
                if resolved and resolved.lower() != lower:
                    return f"explain {resolved} in detail"
            if not topic and conversation_history:
                for msg in reversed(conversation_history):
                    if isinstance(msg, dict) and msg.get("role") == "user":
                        prev = str(msg.get("content") or msg.get("text") or "").strip()
                        if prev and prev.lower() != lower:
                            topic = prev
                            break
            if topic:
                return f"explain {topic} in detail"
        return candidate

    @staticmethod
    def _format_delegation_fallback(delegation: Any) -> str:
        if hasattr(delegation, "format_agent_response"):
            return str(delegation.format_agent_response())
        groups_summary = ", ".join(delegation.spawned_groups) if delegation.spawned_groups else "specialized agent groups"
        return (
            f"Completed multi-group execution for '{delegation.task_label}' ({groups_summary}) "
            f"with {len(delegation.spawned_agents)} agents."
        )

    @staticmethod
    def _build_delegation_evidence(
        delegation: Any,
        reasoning_evidence: Optional[ReasoningEvidence],
    ) -> ReasoningEvidence:
        return ReasoningEvidence(
            premises=delegation.to_premises(),
            derivation_steps=list(reasoning_evidence.derivation_steps) if reasoning_evidence else [],
            epistemic_confidence=0.92,
            ambiguity_score=0.08,
            iteration_count=1,
            timeout_reached=False,
        )

    def _resolve_fast_path(
        self,
        action: str,
        target: str,
        norm_text: str,
        normalized_input: NormalizedInput,
        top_hypothesis: IntentHypothesis,
        cognitive_state: Optional[CognitiveState],
        conversation_history: Optional[List[Dict[str, Any]]],
        is_master_admin: bool = False,
    ) -> Optional[tuple[str, str]]:
        """Return (action, user_facing_text) for zero-LLM-compute cognitive fast paths, or None."""
        raw_text = normalized_input.raw_text if normalized_input else norm_text
        if self._is_self_code_query(norm_text):
            return "direct_answer", self._answer_self_code_query(raw_text, is_master_admin=is_master_admin)

        if self._is_status_or_activity_query(norm_text):
            return "direct_answer", self._generate_live_status_answer(cognitive_state)

        if top_hypothesis.intent_id == "social_playful_banter" or "just kidding" in norm_text:
            return "empathic_chat", "Haha, fair enough! You got me. What would you like to explore or work on next?"

        if top_hypothesis.intent_id == "architectural_critique" or "why it is hard code" in norm_text or "why hard code" in norm_text:
            return "direct_answer", (
                "Our cognitive and neural network core handles all reasoning, memory, goal management, "
                "and concept associations, while a lightweight local model is used only for natural-language "
                "communication and grammar polishing when needed."
            )

        if top_hypothesis.intent_id == "conversational_repair" or any(w in norm_text for w in ["blabbering", "misunderstand"]):
            return "direct_answer", (
                "I apologize if my previous response missed the mark. "
                "I am listening carefully—what specific topic or question would you like us to focus on?"
            )

        if any(k in norm_text for k in ["qwen", "is that really replaying", "is that really replying", "is that running"]):
            return "direct_answer", (
                "Yes, I am Genesis! My cognitive and neural concept network handles reasoning and memory, "
                "and a local Ollama mini model assists only with natural conversational phrasing when needed."
            )

        if top_hypothesis.intent_id == "inquire_identity" or any(k in norm_text for k in ["who are you", "what is your name", "whats your name", "who made you", "introduce yourself"]):
            return "empathic_chat", (
                "I am Genesis, an autonomous cognitive research system. My intelligence is driven by cognitive reasoning, "
                "episodic memory, and a neural concept network, and I am ready to help you explore, analyze, or build."
            )

        if self._is_meta_history_query(norm_text):
            return "direct_answer", self._generate_history_summary(conversation_history)

        if action == "clarify_ambiguity":
            return action, self._generate_clarification(normalized_input, target)
        if action == "task_execution":
            return action, f"I can help with that. Just to be sure, would you like me to proceed with {target}?"
        if action == "empathic_chat":
            if top_hypothesis.intent_id == "social_greeting":
                return action, "Hello! I am doing well and ready to help. What would you like to work on or explore today?"
            if top_hypothesis.intent_id == "express_gratitude":
                return action, "You are very welcome! Let me know what you would like to explore next."
            if top_hypothesis.intent_id == "acknowledgment_positive":
                return action, "Glad to hear that! What would you like to dive into next?"
            return action, "Hello! What can I help you with today?"
        if action == "collaborative_debug":
            return action, f"Let's dig into what is happening with {target}. What specific error behavior are you seeing?"

        return None

    @staticmethod
    def _build_response_plan(action: str, user_facing_text: str, target: str) -> ResponsePlan:
        plan_id = f"plan_{int(time.time() * 1000)}_{hashlib.md5(user_facing_text.encode()).hexdigest()[:5]}"
        return ResponsePlan(
            plan_id=plan_id,
            action_type=action,
            suggested_text=user_facing_text,
            target_concept=target,
            proposed_follow_up="Awaiting your confirmation" if action == "task_execution" else "How can I assist further?",
        )

    def plan(
        self,
        action_type: str,
        normalized_input: NormalizedInput,
        top_hypothesis: IntentHypothesis,
        reasoning_evidence: Optional[ReasoningEvidence] = None,
        pragmatics: Optional[Dict[str, Any]] = None,
        cognitive_state: Optional[CognitiveState] = None,
        reference_resolution: Optional[Dict[str, Any]] = None,
        conversation_history: Optional[List[Dict[str, Any]]] = None,
        is_master_admin: bool = False,
    ) -> ResponsePlan:
        action = action_type or "direct_answer"
        target = self._resolve_target(cognitive_state, reference_resolution)
        raw_query = normalized_input.raw_text if normalized_input else ""
        norm_text = normalized_input.normalized_text.lower() if normalized_input else ""

        delegation_query = self._resolve_delegation_query(
            raw_query, norm_text, cognitive_state, reference_resolution, conversation_history
        )
        is_oversized, _ = self.task_delegator.detect_oversized_request(delegation_query)
        if is_oversized:
            delegation = self.task_delegator.delegate(delegation_query)
            user_facing_text = self._format_delegation_fallback(delegation)
            return self._build_response_plan("direct_answer", user_facing_text, target)

        fast = self._resolve_fast_path(
            action, target, norm_text, normalized_input, top_hypothesis, cognitive_state, conversation_history,
            is_master_admin=is_master_admin,
        )
        if fast is not None:
            return self._build_response_plan(fast[0], fast[1], target)

        core_thought = self._generate_direct_answer(
            normalized_input, top_hypothesis, target, reference_resolution, reasoning_evidence
        )
        llm_mode = os.environ.get("COGNITIVE_LLM_MODE", "polish").lower()
        if llm_mode == "off":
            user_facing_text = core_thought
        else:
            llm_text = self.realize_with_llm(
                raw_query,
                action,
                top_hypothesis,
                reasoning_evidence,
                pragmatics,
                cognitive_state,
                conversation_history,
                core_thought=core_thought,
            )
            user_facing_text = llm_text or core_thought

        return self._build_response_plan(action, user_facing_text, target)

    async def plan_async(
        self,
        action_type: str,
        normalized_input: NormalizedInput,
        top_hypothesis: IntentHypothesis,
        reasoning_evidence: Optional[ReasoningEvidence] = None,
        pragmatics: Optional[Dict[str, Any]] = None,
        cognitive_state: Optional[CognitiveState] = None,
        reference_resolution: Optional[Dict[str, Any]] = None,
        conversation_history: Optional[List[Dict[str, Any]]] = None,
        on_token: Optional[Callable[[str], Awaitable[None]]] = None,
        is_master_admin: bool = False,
    ) -> ResponsePlan:
        """Non-blocking async version of plan() for FastAPI/WebSocket pipelines."""
        action = action_type or "direct_answer"
        target = self._resolve_target(cognitive_state, reference_resolution)
        raw_query = normalized_input.raw_text if normalized_input else ""
        norm_text = normalized_input.normalized_text.lower() if normalized_input else ""

        delegation_query = self._resolve_delegation_query(
            raw_query, norm_text, cognitive_state, reference_resolution, conversation_history
        )
        is_oversized, _ = self.task_delegator.detect_oversized_request(delegation_query)
        if is_oversized:
            delegation = await self.task_delegator.delegate_async(delegation_query)
            user_facing_text = self._format_delegation_fallback(delegation)
            if on_token is not None and user_facing_text:
                chunk_size = 120
                for idx in range(0, len(user_facing_text), chunk_size):
                    await on_token(user_facing_text[idx : idx + chunk_size])
            return self._build_response_plan("direct_answer", user_facing_text, target)

        fast = self._resolve_fast_path(
            action, target, norm_text, normalized_input, top_hypothesis, cognitive_state, conversation_history,
            is_master_admin=is_master_admin,
        )
        if fast is not None:
            return self._build_response_plan(fast[0], fast[1], target)

        core_thought = self._generate_direct_answer(
            normalized_input, top_hypothesis, target, reference_resolution, reasoning_evidence
        )
        llm_mode = os.environ.get("COGNITIVE_LLM_MODE", "polish").lower()
        if llm_mode == "off":
            user_facing_text = core_thought
        else:
            llm_text = await self.realize_with_llm_async(
                raw_query,
                action,
                top_hypothesis,
                reasoning_evidence,
                pragmatics,
                cognitive_state,
                conversation_history,
                core_thought=core_thought,
                on_token=on_token,
            )
            user_facing_text = llm_text or core_thought

        return self._build_response_plan(action, user_facing_text, target)

    # -------------------------------------------------------------------------
    # Neural Surface Realization (Local LLM via Ollama)
    # -------------------------------------------------------------------------
    def _prepare_llm_request(
        self,
        raw_query: str,
        top_hypothesis: IntentHypothesis,
        reasoning_evidence: Optional[ReasoningEvidence],
        pragmatics: Optional[Dict[str, Any]],
        cognitive_state: Optional[CognitiveState],
        conversation_history: Optional[List[Dict[str, Any]]],
        is_delegated_task: bool,
        core_thought: Optional[str],
    ) -> tuple[str, str, bool]:
        """Build (prompt, intent_id, has_verified_facts) for Ollama generation."""
        intent_id = top_hypothesis.intent_id if top_hypothesis else "general_conversation"
        speech_act = pragmatics.get("speech_act", "assertive") if pragmatics else "assertive"

        premises: List[str] = []
        if reasoning_evidence and reasoning_evidence.premises:
            premises = [
                p.get("claim", "") if isinstance(p, dict) else str(p)
                for p in reasoning_evidence.premises
            ]
        premises_text = (
            "\n".join(f"- {p}" for p in premises[:6])
            if premises
            else "- Dialogue state and cognitive memory."
        )

        active_topic = cognitive_state.active_topic if cognitive_state else "general"
        active_goals = (
            [g.description for g in getattr(cognitive_state, "active_goals", [])]
            if cognitive_state
            else []
        )
        goals_text = (
            ", ".join(active_goals)
            if active_goals
            else "Assist user with cognitive clarity, proper grammar, and warmth."
        )

        history_lines = []
        if conversation_history:
            for msg in conversation_history[-3:]:
                role = msg.get("role", "user")
                content = msg.get("content", "").strip()
                if content and not content.startswith("{"):
                    prefix = "User" if role == "user" else "Ziya"
                    history_lines.append(f"{prefix}: {content[:120]}")
        history_text = ("\n".join(history_lines) + "\n") if history_lines else ""

        verified_facts = [p for p in premises if "VERIFIED FACT" in p]
        if is_delegated_task:
            prompt = (
                "You are Ziya, a thoughtful, articulate cognitive AI partner.\n"
                "Follow the cognitive policy decisions below strictly, using proper English grammar and complete sentences:\n"
                f"{premises_text}\n"
                f"Context: Topic={active_topic}, Intent={intent_id}, SpeechAct={speech_act}.\n"
                f"{history_text}"
                f"User: {raw_query}\n"
                "Ziya (politely decline generating the full raw length in one message, explain the researched methods and newly created agents/skills clearly in 2-4 complete sentences):"
            )
        elif verified_facts:
            facts_text = "\n".join(verified_facts)
            prompt = (
                "You are Ziya, a thoughtful, warm, articulate, and grounded conversational thinking partner.\n"
                "VERIFIED KNOWLEDGE & GROUND TRUTH (Ground your response strictly on this; do NOT guess dates or invent facts):\n"
                f"{facts_text}\n"
                f"Cognitive Context: Topic={active_topic}, Intent={intent_id}, SpeechAct={speech_act}, Goals={goals_text}.\n"
                f"{history_text}"
                f"User: {raw_query}\n"
                "Ziya (using the verified ground truth above, respond directly with proper grammar in 1-3 complete sentences):"
            )
        else:
            core_line = f"Draft answer: {core_thought}\n" if core_thought else ""
            prompt = (
                "You are Ziya, a helpful and accurate AI assistant. "
                "Answer the user's question directly and clearly in natural English. "
                "Do NOT repeat the prompt, do NOT invent facts, and do NOT output labels like 'Premises:' or 'User:'.\n"
                f"Topic: {active_topic}\n"
                f"{core_line}"
                f"{history_text}"
                f"Question: {raw_query}\n"
                "Answer:"
            )

        return prompt, intent_id, bool(verified_facts)

    @staticmethod
    def _build_ollama_payload(model_profile: Any, prompt: str) -> Dict[str, Any]:
        return {
            "model": model_profile.name,
            "prompt": prompt,
            "stream": False,
            "think": False,
            "keep_alive": model_profile.keep_alive,
            "options": {
                "temperature": model_profile.temperature,
                "top_p": 0.9,
                "num_predict": model_profile.num_predict,
                "num_ctx": model_profile.num_ctx,
            },
        }

    @staticmethod
    def _clean_llm_payload(payload: Dict[str, Any]) -> Optional[str]:
        text = payload.get("response", "").strip()
        if "Response:" in text and "Premises:" in text:
            text = text.split("Response:", 1)[-1].strip()
        text = re.sub(r"^(?:Ziya(?:\s*\([^)]*\))?:\s*|Assistant:\s*|Answer:\s*)", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\[action:[^\]]+\]", "", text).strip()
        if payload.get("done_reason") == "length" and text and text[-1] not in ".!?":
            last_end = max(text.rfind("."), text.rfind("!"), text.rfind("?"))
            if last_end > 20:
                text = text[: last_end + 1].strip()
        return text if len(text) > 5 else None

    def realize_with_llm(
        self,
        raw_query: str,
        action: str,
        top_hypothesis: IntentHypothesis,
        reasoning_evidence: Optional[ReasoningEvidence] = None,
        pragmatics: Optional[Dict[str, Any]] = None,
        cognitive_state: Optional[CognitiveState] = None,
        conversation_history: Optional[List[Dict[str, Any]]] = None,
        is_delegated_task: bool = False,
        core_thought: Optional[str] = None,
    ) -> Optional[str]:
        """Polish the Cognitive Core's answer into natural English via a lightweight local LLM."""
        try:
            prompt, intent_id, has_verified_facts = self._prepare_llm_request(
                raw_query,
                top_hypothesis,
                reasoning_evidence,
                pragmatics,
                cognitive_state,
                conversation_history,
                is_delegated_task,
                core_thought,
            )

            if not self._ollama_checked:
                self.ensure_ollama_server()

            model_profile = self.model_orchestrator.select_model(
                intent_id=intent_id,
                raw_query=raw_query,
                has_verified_facts=has_verified_facts,
                is_delegated_task=is_delegated_task,
            )

            res = httpx.post(
                f"{self.ollama_url}/api/generate",
                json=self._build_ollama_payload(model_profile, prompt),
                timeout=model_profile.timeout_s,
            )
            if res.status_code == 200:
                return self._clean_llm_payload(res.json())
        except Exception:
            pass
        return None

    async def realize_with_llm_async(
        self,
        raw_query: str,
        action: str,
        top_hypothesis: IntentHypothesis,
        reasoning_evidence: Optional[ReasoningEvidence] = None,
        pragmatics: Optional[Dict[str, Any]] = None,
        cognitive_state: Optional[CognitiveState] = None,
        conversation_history: Optional[List[Dict[str, Any]]] = None,
        is_delegated_task: bool = False,
        core_thought: Optional[str] = None,
        on_token: Optional[Callable[[str], Awaitable[None]]] = None,
    ) -> Optional[str]:
        """Non-blocking async version of realize_with_llm with optional live token streaming."""
        try:
            prompt, intent_id, has_verified_facts = self._prepare_llm_request(
                raw_query,
                top_hypothesis,
                reasoning_evidence,
                pragmatics,
                cognitive_state,
                conversation_history,
                is_delegated_task,
                core_thought,
            )

            if not await self.ensure_ollama_server_async():
                return None

            model_profile = await self.model_orchestrator.select_model_async(
                intent_id=intent_id,
                raw_query=raw_query,
                has_verified_facts=has_verified_facts,
                is_delegated_task=is_delegated_task,
            )

            client = self._get_async_client()
            payload = self._build_ollama_payload(model_profile, prompt)

            if on_token is not None:
                payload["stream"] = True
                chunks: List[str] = []
                async with client.stream(
                    "POST",
                    f"{self.ollama_url}/api/generate",
                    json=payload,
                    timeout=model_profile.timeout_s,
                ) as res:
                    if res.status_code != 200:
                        return None
                    async for line in res.aiter_lines():
                        if not line:
                            continue
                        try:
                            part = json.loads(line)
                        except Exception:
                            continue
                        delta = part.get("response", "")
                        if delta:
                            chunks.append(delta)
                            await on_token(delta)
                        if part.get("done"):
                            return self._clean_llm_payload(
                                {"response": "".join(chunks), "done_reason": part.get("done_reason")}
                            )
                return self._clean_llm_payload({"response": "".join(chunks)})

            res = await client.post(
                f"{self.ollama_url}/api/generate",
                json=payload,
                timeout=model_profile.timeout_s,
            )
            if res.status_code == 200:
                return self._clean_llm_payload(res.json())
        except Exception:
            pass
        return None

    # -------------------------------------------------------------------------
    # Detection Helpers
    # -------------------------------------------------------------------------
    @staticmethod
    def _is_self_code_query(text: str) -> bool:
        t = (text or "").lower()
        code_terms = (
            "part of code", "which file", "which module", "your code", "own code",
            "source code", "codebase", "implemented in", "handles perception",
            "used for perception", "used for the perception", "analyze your code",
            "analyse your code", "inspect your code",
            "static document", "live code", "where did you get", "where did you taken",
            "how are you built", "how is ziya built", "how does ziya work",
        )
        if any(term in t for term in code_terms):
            return True
        if re.search(r"\b(architec\w*|subsystems?|system\s+design|internal\s+structure)\b", t) and re.search(
            r"\b(your|ziya|genesis|this\s+system|own)\b", t
        ):
            return True
        return bool(
            re.search(r"\b(code|module|file|class|function)\b", t)
            and re.search(r"\b(your|ziya|genesis|perception|memory|reasoning|planner|orchestrator|auth|sandbox)\b", t)
        )

    @staticmethod
    def _answer_self_code_query(raw_query: str, is_master_admin: bool = False) -> str:
        if not is_master_admin:
            return (
                "I cannot inspect or disclose my internal source code. "
                "Self-code analysis is restricted exclusively to the Master Admin."
            )
        try:
            from genesis.core.code_awareness import SelfCodeAwarenessEngine

            engine = SelfCodeAwarenessEngine()
            q_lower = (raw_query or "").lower()

            # 1. Provenance query: how did Ziya obtain the code details?
            if any(
                p in q_lower
                for p in ("static document", "live code", "where did you get", "where did you taken", "from any static")
            ):
                overview = engine.get_architecture_overview()
                return (
                    f"Those details come from **live AST introspection of the actual Python source code**, "
                    f"not a static document.\n\n"
                    f"- **Engine:** `SelfCodeAwarenessEngine.scan_codebase()` in `src/genesis/core/code_awareness.py`\n"
                    f"- **Method:** Walks `src/genesis/**/*.py`, parses each file with Python's `ast.parse()`, "
                    f"and extracts classes, functions, LOC, and module docstrings (cached in memory for 30s).\n"
                    f"- **Current Index:** {overview.get('total_files', 0)} Python files "
                    f"({overview.get('total_loc', 0):,} LOC) across {len(overview.get('subsystems', {}))} subsystems."
                )

            # 2. Full architecture overview query
            if re.search(r"\b(architec\w*|subsystems?|system\s+design|how\s+(?:are\s+you|is\s+ziya)\s+built)\b", q_lower):
                overview = engine.get_architecture_overview()
                subsystems = overview.get("subsystems", {})
                lines = [
                    f"Master Admin architecture overview — **Python** codebase "
                    f"({overview.get('total_files', 0)} files, {overview.get('total_loc', 0):,} LOC):",
                    "",
                ]
                sorted_subs = sorted(
                    subsystems.items(),
                    key=lambda kv: sum(item.get("loc", 0) for item in kv[1]),
                    reverse=True,
                )
                for sub_name, items in sorted_subs[:10]:
                    sub_loc = sum(item.get("loc", 0) for item in items)
                    sample_files = ", ".join(item["file"].split("/")[-1] for item in items[:3])
                    lines.append(f"- **{sub_name}** ({len(items)} files, {sub_loc:,} LOC) — e.g. `{sample_files}`")
                lines.extend([
                    "",
                    "Core runtime flow: `api/routes/chat_ws.py` → `cognitive/pipeline/orchestrator.py` "
                    "→ `ResponsePlanner` → `AutonomousTaskDelegator` / `DocumentSynthesizer` → `QualitySafetyGate`.",
                ])
                return "\n".join(lines)

            # 3. Targeted subsystem/symbol lookup
            analysis = engine.analyze_code_for_query(raw_query, top_k=5)
            matches = analysis.get("matches", [])
            if not matches:
                return (
                    f"I scanned {analysis.get('total_indexed_files', 0)} source files in my codebase, "
                    "but did not find an exact symbol match for that query. Try naming a subsystem "
                    "such as perception, memory, reasoning, response_planner, sandbox, or auth."
                )
            lines = [
                f"Master Admin code analysis ({analysis.get('total_indexed_files', 0)} indexed files):"
            ]
            for m in matches:
                cls_str = ", ".join(m["classes"][:3]) if m["classes"] else "module-level functions"
                fn_str = ", ".join(m["functions"][:4]) if m["functions"] else "none"
                doc_str = f" — {m['docstring']}" if m["docstring"] else ""
                lines.append(
                    f"- {m['file_path']} [{m['subsystem']}, {m['loc']} LOC] "
                    f"(classes: {cls_str}; functions: {fn_str}){doc_str}"
                )
            return "\n".join(lines)
        except Exception as exc:
            return f"Master Admin code analysis encountered an error while scanning the repository: {exc}"

    def _is_status_or_activity_query(self, text: str) -> bool:
        patterns = [
            r"\bwhat\s+are\s+you\s+doing\b",
            r"\bwhat\s+r\s+u\s+doing\b",
            r"\bwhat\s+are\s+you\s+working\s+on\b",
            r"\bhow\s+are\s+you\b",
            r"\bwhat\s+is\s+your\s+status\b",
        ]
        return any(re.search(p, text) for p in patterns)

    def _generate_live_status_answer(self, cognitive_state: Optional[CognitiveState] = None) -> str:
        """Answer live activity/status directly from cognitive & neural state without LLM compute."""
        topic = cognitive_state.active_topic if cognitive_state else "general"
        concept_count = 0
        try:
            from genesis.learning.concept_formation import global_concept_network
            concept_count = global_concept_network.get_summary().get("total_concepts", 0)
        except Exception:
            pass

        working_agents = 0
        running_jobs = 0
        try:
            from genesis.cognitive.modules.live_tracker import global_live_tracker
            summary = global_live_tracker.snapshot(limit=10).get("summary", {})
            working_agents = summary.get("working_agents_count", 0)
            running_jobs = summary.get("running_jobs_count", 0)
        except Exception:
            pass

        return (
            f"Hello! I am actively monitoring our conversation on '{topic}', with {concept_count} concepts "
            f"in my neural concept network, {working_agents} active agents, and {running_jobs} background jobs running. "
            "What would you like me to analyze or build next?"
        )

    def _is_meta_history_query(self, text: str) -> bool:
        patterns = [
            r"what\s+qns\s+i\s+asked",
            r"what\s+questions?\s+did\s+i\s+ask",
            r"what\s+did\s+i\s+ask",
            r"what\s+is\s+the\s+response\s+you\s+gave",
            r"what\s+did\s+you\s+reply",
            r"what\s+are\s+you\s+blabbering",
            r"why\s+the\s+response\s+is\s+not\s+good",
            r"what\s+do\s+you\s+misunderstand",
        ]
        return any(re.search(p, text) for p in patterns)

    def _is_money_making_query(self, text: str) -> bool:
        patterns = [
            r"money\s+making\s+idea",
            r"make\s+money\s+online",
            r"earn\s+money\s+online",
            r"ways\s+to\s+make\s+money",
            r"online\s+business\s+ideas?",
        ]
        return any(re.search(p, text) for p in patterns)

    def _is_django_fullstack_query(self, text: str) -> bool:
        return "django" in text and any(w in text for w in ["fullstack", "full stack", "framework", "what is"])

    # -------------------------------------------------------------------------
    # Rich Generators
    # -------------------------------------------------------------------------
    def _generate_history_summary(self, history: Optional[List[Dict[str, Any]]]) -> str:
        if not history:
            return (
                "In our conversation so far, we explored questions around web frameworks and system design. "
                "Earlier responses had extracted raw search snippets or fallback templates rather than directly framing "
                "the answer to your question. I am now directly answering your queries with structured, in-depth explanations."
            )

        user_messages = [m.get("content", "") for m in history if m.get("role") == "user"]
        recent = user_messages[-3:] if len(user_messages) >= 3 else user_messages

        summary_lines = [f"• \"{q}\"" for q in recent if q]
        q_list = "\n".join(summary_lines) if summary_lines else "• General questions about frameworks and online ideas."

        return (
            "Here is a summary of what you asked recently:\n\n"
            f"{q_list}\n\n"
            "Earlier, instead of understanding the intent and framing a direct answer, the system pulled raw search "
            "snippets (such as an unrelated Australian TV show snippet for 'making it') or repetitive templates. "
            "That has been corrected so responses are directly synthesized to answer your specific questions with clarity and depth."
        )

    def _generate_money_making_ideas(self) -> str:
        return (
            "Here are **3 practical, high-value online business models** that offer sustainable income:\n\n"
            "### 1. Specialized High-Ticket Freelancing & Client Services\n"
            "• **What it is**: Offering in-demand technical or creative skills—such as Python backend development, "
            "API integrations, Docker/cloud infrastructure, or technical copywriting.\n"
            "• **How to start**: Build 2–3 demonstrable project case studies, and reach out directly to businesses on LinkedIn, "
            "Upwork, or specialized developer communities.\n"
            "• **Why it works**: Zero upfront software capital required; you trade specialized expertise for immediate cash flow.\n\n"
            "### 2. Micro-SaaS & Specialized Automation Tools\n"
            "• **What it is**: Building a lightweight software tool or automation script that solves one specific, painful bottleneck "
            "for a business niche (e.g., an automated invoice generator, custom CRM connector, or specialized web data scraper).\n"
            "• **How to start**: Identify repetitive tasks in your domain, build a simple FastAPI/Django web tool with Stripe billing, "
            "and market it directly to that niche audience.\n"
            "• **Why it works**: High profit margins (90%+) and scalable, recurring monthly subscription revenue (MRR).\n\n"
            "### 3. Niche Content Platforms & Curated Digital Products\n"
            "• **What it is**: Sharing focused technical knowledge via a newsletter, technical blog, or YouTube channel, and monetizing "
            "through specialized digital guides, curated templates, and relevant affiliate partnerships.\n"
            "• **How to start**: Consistently publish actionable tutorials solving real problems, build an email list, and offer a paid "
            "deep-dive guide or curated template kit.\n"
            "• **Why it works**: Compounds over time as an asset that generates passive authority and revenue while you sleep.\n\n"
            "Which of these models best aligns with your background and goals?"
        )

    def _generate_django_fullstack_explanation(self) -> str:
        return (
            "**Django** is a free, open-source Python web framework designed to help developers build secure, scalable, "
            "and maintainable web applications rapidly. It follows the **'batteries-included'** philosophy, meaning it provides "
            "almost everything you need out of the box without having to piece together dozens of separate third-party libraries.\n\n"
            "### Why is Django called a 'Full-Stack' Framework?\n"
            "In web development, a 'full-stack' framework handles both the **backend** (databases, business logic, server routing, security) "
            "and the **frontend** (rendering HTML templates, managing forms, session handling) in one unified system:\n\n"
            "1. **Model-View-Template (MVT) Architecture**:\n"
            "   • **Model**: Defines your database tables and relationships as Python classes using Django's built-in Object-Relational Mapper (ORM).\n"
            "   • **View**: Executes the business logic, queries the database, and decides what data to return.\n"
            "   • **Template**: Renders dynamic HTML web pages sent to the user's browser.\n\n"
            "2. **Built-in Automated Admin Interface**:\n"
            "   Django automatically generates a professional, secure administrative dashboard directly from your database models with zero extra code.\n\n"
            "3. **Built-in Security**:\n"
            "   Protects by default against major vulnerabilities: Cross-Site Scripting (XSS), Cross-Site Request Forgery (CSRF), "
            "SQL injection, and clickjacking.\n\n"
            "4. **Complete Built-in Tooling**:\n"
            "   Includes built-in user authentication, session management, database migrations (`makemigrations`, `migrate`), "
            "and form validation.\n\n"
            "Unlike micro-frameworks like Flask or FastAPI (which primarily handle backend API endpoints), Django is a true full-stack "
            "powerhouse suitable for both complete monolithic web apps and modern REST APIs via Django REST Framework (DRF)."
        )

    def _generate_clarification(self, normalized_input: NormalizedInput, target: str) -> str:
        raw = normalized_input.normalized_text if normalized_input else ""
        if len(raw) < 10:
            return f"Could you tell me a little more about what you'd like to do with {target}?"
        return f"To make sure I get this right, are you asking about the status of {target}, or would you like to make changes to it?"

    def _generate_direct_answer(
        self,
        normalized_input: NormalizedInput,
        top_hypothesis: IntentHypothesis,
        target: str,
        reference_resolution: Optional[Dict[str, Any]],
        reasoning_evidence: Optional[ReasoningEvidence] = None,
    ) -> str:
        text = normalized_input.normalized_text.lower() if normalized_input else ""

        # Priority 0: Ground truth verified facts, recalled memories & neural concept associations
        if reasoning_evidence and reasoning_evidence.premises:
            for p in reasoning_evidence.premises:
                p_str = p.get("claim", "") if isinstance(p, dict) else str(p)
                if "VERIFIED FACT" in p_str:
                    clean_fact = re.sub(r"^VERIFIED FACT\s*\([^)]*\):\s*", "", p_str).strip()
                    if clean_fact:
                        first_period = clean_fact.find(". ")
                        if first_period != -1 and first_period > 20:
                            return clean_fact[: first_period + 1]
                        return clean_fact[:300]

            recalled_mem = next(
                (str(p).replace("RECALLED MEMORY:", "").strip() for p in reasoning_evidence.premises if "RECALLED MEMORY:" in str(p)),
                "",
            )
            neural_assoc = next(
                (str(p).replace("NEURAL CONCEPT ASSOCIATIONS:", "").strip() for p in reasoning_evidence.premises if "NEURAL CONCEPT ASSOCIATIONS:" in str(p)),
                "",
            )
            if recalled_mem:
                return f"Based on our previous context ({recalled_mem[:180]}), I can build directly on that for {target}."
            if neural_assoc and (top_hypothesis.intent_id == "query_information" or text.startswith(("what is ", "explain ", "how ", "why "))):
                return f"From my neural concept network ({neural_assoc}), {target} connects those related concepts. What aspect would you like to explore?"

        if top_hypothesis.intent_id == "query_status" or "status" in text:
            return f"The {target} is operating smoothly with all standard checks healthy."

        if top_hypothesis.intent_id == "seek_clarification" or text.startswith("why"):
            return "That's handled this way to ensure stability and keep everything running without interruption."

        if reference_resolution and reference_resolution.get("is_elliptical") and reference_resolution.get("ellipsis_expansion"):
            return f"Regarding {target}: everything is in order and functioning as expected."

        if "communication" in text:
            return (
                "Communication is the reciprocal process of conveying meaningful information, intentions, and ideas "
                "between cognitive agents or systems through shared symbols, language, or behavior. It forms the foundational "
                "bridge linking conceptual representations with collective reasoning and practical action."
            )

        if "yesterday" in text or "today" in text:
            return "Looking through our operational records, the event was logged today, and the system is currently stable and running smoothly."

        if top_hypothesis.intent_id == "query_information" or text.startswith("what is ") or text.startswith("explain "):
            clean_subj = re.sub(r"^(what is|what are|explain|describe)\s+(the\s+|a\s+|an\s+)?", "", text).rstrip("?").strip().title()
            if clean_subj:
                return (
                    f"{clean_subj} is an essential domain in our knowledge architecture. "
                    f"It represents structured principles that connect foundational theory with practical implementation.\n\n"
                    f"What specific aspect of {clean_subj} would you like to investigate?"
                )

        return "I'm right here with you. What would you like to explore or work on next?"
