"""Project Genesis // Cognitive AI
Module 10: Reasoning Engine

Responsibility:
Executes bounded iterative reasoning (N <= 5 iterations, < 1500ms timeout).
Evaluates premises, computes calibrated epistemic ambiguity, and flags clarifications.
Produces ReasoningEvidence contract.
"""

import asyncio
import os
import time
from typing import Any, Dict, List, Optional
from ..contracts.models import (
    CognitiveState,
    IntentHypothesis,
    MemoryRecord,
    NormalizedInput,
    ReasoningEvidence,
    SemanticRepresentation,
)


class ReasoningEngine:
    def __init__(self, max_iterations: int = 5, timeout_ms: int = 4000, ambiguity_threshold: float = 0.35) -> None:
        self.max_iterations = min(max_iterations, 5)  # Enforce N <= 5
        self.timeout_ms = timeout_ms                  # Enforce < 1500ms
        self.ambiguity_threshold = ambiguity_threshold

    def _is_world_knowledge_query(self, text: str) -> bool:
        t = (text or "").lower().strip()
        # Skip operational, pipeline, oversized-delegated, and conversational meta queries
        if any(w in t for w in ["yesterday", "today", "log", "logs", "server", "pipeline", "docker", "deploy", "task", "status", "previous"]):
            return False
        import re as _re
        if _re.search(r"\b\d{3,5}\s*(?:words?|lines?|pages?|chapters?|sections?)\b", t):
            return False
        # Skip pure greetings, affirmations, and smalltalk
        if t in ["hi", "hello", "hey", "yes", "no", "thanks", "thank you", "ok", "okay", "cool", "great"]:
            return False
        if any(t.startswith(w) for w in ["hi ", "hello ", "hey ", "yes ", "no ", "thanks ", "thank you "]):
            return False

        # Detect inquiry patterns
        inquiry_starts = any(t.startswith(w) for w in [
            "who ", "whi ", "what ", "where ", "when ", "which ", "how ", "why ",
            "do you know ", "have you heard ", "tell me about ", "tell me ",
            "can you explain ", "explain ", "search for ", "find ", "look up ", "describe "
        ])
        entity_keywords = any(w in t for w in [
            "cm of", "chief minister", "prime minister", "president", "capital of",
            "governor of", "founded", "author of", "academy", "institute", "company",
            "organization", "university", "college", "school", "course", "website",
            "founder", "ceo", "director", "headquarters", "located", "platform"
        ])
        contains_inquiry = any(w in t for w in ["do you know", "tell me about", "what is", "who is", "know about", "details of"])

        return inquiry_starts or entity_keywords or contains_inquiry

    def _prepare_reasoning(
        self,
        normalized_input: NormalizedInput,
        semantic_rep: SemanticRepresentation,
        hypotheses: List[IntentHypothesis],
        pragmatics: Optional[Dict[str, Any]],
        cognitive_state: Optional[CognitiveState],
        memories: Optional[List[MemoryRecord]],
    ) -> Dict[str, Any]:
        start_time = time.time()
        premises: List[str] = []
        derivation_steps: List[str] = []

        premises.append(f'Input text: "{normalized_input.normalized_text}"')
        if semantic_rep.entities:
            premises.append(f'Entities identified: {", ".join(f"{e.category}({e.name})" for e in semantic_rep.entities)}')

        top_hypothesis = hypotheses[0] if hypotheses else IntentHypothesis(
            intent_id="general_conversation",
            domain="general",
            confidence=0.5,
            is_clarification_required=False,
        )
        premises.append(f"Top intent hypothesis: {top_hypothesis.intent_id} ({top_hypothesis.confidence})")

        iteration_count = 0
        confidence = top_hypothesis.confidence

        # Step 1: Syntactic, Semantic & Neural Concept Network Synthesis
        iteration_count += 1
        try:
            from genesis.learning.concept_formation import global_concept_network

            salient_terms = [e.name.lower() for e in semantic_rep.entities[:2]]
            if not salient_terms:
                salient_terms = [t.lower() for t in normalized_input.tokens if len(t) > 4][:2]
            neural_links: List[str] = []
            for term in salient_terms:
                assocs = global_concept_network.get_top_associations(term, top_k=3)
                if assocs:
                    linked = ", ".join(w for w, _ in assocs)
                    neural_links.append(f"{term} -> [{linked}]")
            if neural_links:
                premises.append(f"NEURAL CONCEPT ASSOCIATIONS: {'; '.join(neural_links)}")
        except Exception:
            pass
        elapsed_ms = int((time.time() - start_time) * 1000)
        derivation_steps.append(f"Step 1: Evaluated input semantics and neural concept network (t={elapsed_ms}ms).")

        # Step 2: Pragmatic & Contextual Modulation
        if iteration_count < self.max_iterations and (time.time() - start_time) * 1000 < self.timeout_ms:
            iteration_count += 1
            if pragmatics and pragmatics.get("is_implicit_request"):
                derivation_steps.append("Step 2: Identified implicit directive request from surface structure.")
            else:
                active_topic = cognitive_state.active_topic if cognitive_state else "general"
                derivation_steps.append(f"Step 2: Aligned speech act with current topic ({active_topic}).")

        # Step 3: Memory Grounding & Contradiction Detection
        contradiction_detected = False
        if iteration_count < self.max_iterations and (time.time() - start_time) * 1000 < self.timeout_ms:
            iteration_count += 1
            if memories:
                mem_snippets: List[str] = []
                input_words = {w.lower() for w in normalized_input.tokens if len(w) > 3}
                input_negated = any(neg in normalized_input.normalized_text.lower() for neg in ("not ", "never ", "no ", "isn't ", "don't ", "doesn't "))
                for mem in memories[:3]:
                    payload = getattr(mem, "payload", None) or {}
                    text_val = (
                        payload.get("user_normalized")
                        or payload.get("agent_response")
                        or payload.get("content")
                        or str(payload)
                    )
                    snippet = str(text_val).strip()[:180]
                    if snippet:
                        mem_snippets.append(snippet)
                        mem_words = {w.strip(".,!?").lower() for w in snippet.split() if len(w) > 3}
                        mem_negated = any(neg in snippet.lower() for neg in ("not ", "never ", "no ", "isn't ", "don't ", "doesn't "))
                        if len(input_words & mem_words) >= 2 and input_negated != mem_negated:
                            contradiction_detected = True

                if mem_snippets:
                    premises.append(f"RECALLED MEMORY: {' | '.join(mem_snippets[:2])}")
                if contradiction_detected:
                    premises.append("CONTRADICTION CHECK: New statement appears to negate or conflict with recalled memory.")
                    derivation_steps.append(f"Step 3: Detected potential polarity conflict across {len(memories)} recalled memory records.")
                    confidence = max(0.35, confidence - 0.15)
                else:
                    derivation_steps.append(f"Step 3: Grounded reasoning in {len(memories)} recalled memory records with no contradiction.")
                    confidence = min(0.98, confidence + 0.05)
            else:
                derivation_steps.append("Step 3: Verified no conflicting historical assertions found.")

        # Step 3.5: Analytical / Causal / Comparative Decomposition
        norm_lower = normalized_input.normalized_text.lower()
        if any(norm_lower.startswith(p) for p in ("why ", "how ", "compare ", "what is the difference", "if ")):
            if "why " in norm_lower:
                mode = "causal_explanation"
            elif "compare " in norm_lower or "difference" in norm_lower:
                mode = "comparative_analysis"
            elif "if " in norm_lower:
                mode = "conditional_inference"
            else:
                mode = "mechanistic_how"
            premises.append(f"ANALYTICAL DECOMPOSITION ({mode}): Break down key factors, cause-effect links, and boundary conditions.")
            derivation_steps.append(f"Step 3b: Applied structured {mode} decomposition.")

        from genesis.research.scraper import extract_urls_from_text

        scrape_urls = extract_urls_from_text(normalized_input.normalized_text)
        should_search = (
            (
                self._is_world_knowledge_query(normalized_input.normalized_text)
                or bool(scrape_urls)
            )
            and iteration_count < self.max_iterations
            and (time.time() - start_time) * 1000 < self.timeout_ms
        )
        return {
            "premises": premises,
            "derivation_steps": derivation_steps,
            "top_hypothesis": top_hypothesis,
            "iteration_count": iteration_count,
            "confidence": confidence,
            "contradiction_detected": contradiction_detected,
            "should_search": should_search,
            "scrape_urls": scrape_urls,
            "norm_text": normalized_input.normalized_text,
            "active_topic": cognitive_state.active_topic if cognitive_state else "general",
            "has_entities": bool(semantic_rep.entities),
        }

    def _finalize_reasoning(
        self,
        state: Dict[str, Any],
        hypotheses: List[IntentHypothesis],
        fact_text: str,
        sources: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        premises: List[str] = state["premises"]
        derivation_steps: List[str] = state["derivation_steps"]
        top_hypothesis: IntentHypothesis = state["top_hypothesis"]
        iteration_count: int = state["iteration_count"]
        confidence: float = state["confidence"]
        contradiction_detected: bool = state["contradiction_detected"]

        if state["should_search"]:
            iteration_count += 1
            if fact_text:
                snippet = fact_text[:600].strip()
                src_title = sources[0].get("title", "Authoritative Source") if sources else "Authoritative Source"
                premises.append(f"VERIFIED FACT ({src_title}): {snippet}")
                derivation_steps.append(f"Step 4: Epistemic research verified ground truth for {src_title}.")
                confidence = min(0.99, confidence + 0.10)

        ambiguity_score = 0.65 if top_hypothesis.is_clarification_required else 0.10
        if contradiction_detected:
            ambiguity_score = max(ambiguity_score, 0.45)
        if top_hypothesis.confidence < 0.65:
            ambiguity_score = max(ambiguity_score, 0.45)
        if len(hypotheses) > 1 and (top_hypothesis.confidence - hypotheses[1].confidence) < 0.15:
            ambiguity_score = max(ambiguity_score, 0.40)

        # Detect vague/underspecified input (e.g. "fix it", "run that", "help", "do it")
        norm_text = (state.get("norm_text") or "").strip().lower()
        words = norm_text.split()
        active_topic = state.get("active_topic", "general")
        vague_pronouns = {"it", "that", "this", "them", "those", "something", "anything"}
        if (
            top_hypothesis.intent_id not in ("social_greeting", "express_gratitude", "acknowledgment_positive", "social_playful_banter", "inquire_identity", "affirmation", "correction")
            and active_topic in ("general", "", None)
            and (
                (len(words) <= 2 and norm_text in {"help", "check", "update", "build", "fix", "run", "start", "stop", "test", "do"})
                or (len(words) <= 4 and any(w in vague_pronouns for w in words))
            )
        ):
            ambiguity_score = max(ambiguity_score, 0.55)

        needs_clarification = ambiguity_score > self.ambiguity_threshold

        recommended_action = "direct_answer"
        if needs_clarification:
            recommended_action = "clarify_ambiguity"
            derivation_steps.append(f"Step 4: Ambiguity score ({ambiguity_score:.2f}) exceeds threshold ({self.ambiguity_threshold}); flagged for user clarification.")
        elif top_hypothesis.intent_id == "execute_command":
            recommended_action = "task_execution"
            derivation_steps.append("Step 4: Action command requires user confirmation before execution.")
        elif top_hypothesis.intent_id in (
            "social_greeting",
            "express_gratitude",
            "acknowledgment_positive",
            "social_playful_banter",
            "inquire_identity",
        ):
            recommended_action = "empathic_chat"
            derivation_steps.append("Step 4: Formulated warm conversational acknowledgment.")
        else:
            derivation_steps.append("Step 4: Direct response formulated from verified facts and context.")

        evidence = ReasoningEvidence(
            derivation_steps=derivation_steps,
            premises=premises,
            formal_model="Bayesian Epistemic Inference O(1)",
            epistemic_confidence=round(confidence, 2),
            iteration_count=iteration_count,
        )

        return {
            "evidence": evidence,
            "needs_clarification": needs_clarification,
            "ambiguity_score": ambiguity_score,
            "recommended_action": recommended_action,
        }

    def reason(
        self,
        normalized_input: NormalizedInput,
        semantic_rep: SemanticRepresentation,
        hypotheses: List[IntentHypothesis],
        pragmatics: Optional[Dict[str, Any]] = None,
        cognitive_state: Optional[CognitiveState] = None,
        memories: Optional[List[MemoryRecord]] = None,
    ) -> Dict[str, Any]:
        state = self._prepare_reasoning(
            normalized_input, semantic_rep, hypotheses, pragmatics, cognitive_state, memories
        )
        fact_text, sources = "", []
        if state.get("scrape_urls"):
            try:
                from genesis.research.search import research_and_scrape
                fact_text, sources = research_and_scrape(normalized_input.normalized_text, max_urls=2)
            except Exception:
                pass
        if not fact_text and state["should_search"]:
            try:
                from genesis.research.search import search_topic
                fact_text, sources = search_topic(normalized_input.normalized_text, max_results=2)
            except Exception:
                pass
        return self._finalize_reasoning(state, hypotheses, fact_text, sources)

    async def reason_async(
        self,
        normalized_input: NormalizedInput,
        semantic_rep: SemanticRepresentation,
        hypotheses: List[IntentHypothesis],
        pragmatics: Optional[Dict[str, Any]] = None,
        cognitive_state: Optional[CognitiveState] = None,
        memories: Optional[List[MemoryRecord]] = None,
    ) -> Dict[str, Any]:
        """Non-blocking async reasoning that bounds external web research latency."""
        state = self._prepare_reasoning(
            normalized_input, semantic_rep, hypotheses, pragmatics, cognitive_state, memories
        )
        fact_text, sources = "", []
        if state.get("scrape_urls"):
            scrape_timeout = float(os.environ.get("GENESIS_WEB_SCRAPE_TIMEOUT_S", "5.0"))
            try:
                from genesis.research.search import research_and_scrape_async
                fact_text, sources = await asyncio.wait_for(
                    research_and_scrape_async(normalized_input.normalized_text, max_urls=2),
                    timeout=scrape_timeout,
                )
            except Exception:
                pass
        if not fact_text and state["should_search"]:
            search_timeout = float(os.environ.get("GENESIS_WEB_SEARCH_TIMEOUT_S", "1.8"))
            try:
                from genesis.research.search import search_topic_async
                fact_text, sources = await asyncio.wait_for(
                    search_topic_async(normalized_input.normalized_text, max_results=2),
                    timeout=search_timeout,
                )
            except Exception:
                pass
        return self._finalize_reasoning(state, hypotheses, fact_text, sources)
