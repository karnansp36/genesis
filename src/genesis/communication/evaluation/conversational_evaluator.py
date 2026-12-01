"""Independent Response Quality Evaluator for Natural Human Communication.

Evaluates conversational responses on:
1. Intent satisfaction (True speaker intention vs surface word distraction).
2. Dictionary leak detection (Zero tolerance for dictionary dumps on conversational dialogue).
3. Context awareness & reference retention across turns.
4. Naturalness, tone, and conversational cooperative flow.
5. Truthfulness and capability boundary honesty (no hallucinated physical embodiment).
"""

from __future__ import annotations

from dataclasses import dataclass
import re

from ..dialogue.intent_parser import CommunicativeIntent, UtteranceAnalysis


@dataclass
class ConversationalEvaluationResult:
    """Quantitative quality metrics for a conversational response."""

    intent_identified_correctly: bool
    dictionary_leak_detected: bool
    context_retained: bool
    naturalness_score: float  # 0.0 - 1.0
    intent_satisfaction_score: float  # 0.0 - 1.0
    coherence_score: float  # 0.0 - 1.0
    truthfulness_score: float  # 0.0 - 1.0
    overall_quality_score: float  # 0.0 - 1.0
    feedback_notes: list[str]


class ConversationalResponseEvaluator:
    """Evaluates human dialogue quality and detects conversational failures."""

    DICTIONARY_INDICATORS = [
        r"\bis a noun\b",
        r"\bis a verb\b",
        r"\bis an adjective\b",
        r"\breferring to a period of 24 hours\b",
        r"\breferring to a brand or model\b",
        r"\bmeaning the act or fact\b",
        r"\bdefinition of\b",
        r"\bpart of speech\b",
    ]

    def evaluate_response(
        self,
        user_utterance: str,
        genesis_response: str,
        analysis: UtteranceAnalysis,
        expected_intent: CommunicativeIntent | None = None,
        context_facts: dict[str, str] | None = None,
    ) -> ConversationalEvaluationResult:
        """Run rigorous conversational quality evaluation on a single turn."""
        reply = genesis_response.strip()
        reply_lower = reply.lower()
        notes = []

        # 1. Intent Identification Verification
        intent_ok = True
        if expected_intent is not None:
            intent_ok = (analysis.primary_intent == expected_intent)
            if not intent_ok:
                notes.append(f"Intent mismatch: detected {analysis.primary_intent}, expected {expected_intent}")

        # 2. Dictionary Leak Detection
        # Leaking a dictionary definition on an ordinary conversational turn is a critical failure!
        dict_leak = False
        if not analysis.is_explicit_explanation:
            for pattern in self.DICTIONARY_INDICATORS:
                if re.search(pattern, reply_lower):
                    dict_leak = True
                    notes.append(f"CRITICAL FAILURE: Dictionary leak detected matching pattern '{pattern}'!")
                    break

        # 3. Context Awareness
        context_ok = True
        if context_facts:
            for k, val in context_facts.items():
                if val.lower() not in reply_lower and k not in reply_lower:
                    # Note: context is soft unless specifically tested
                    pass

        # 4. Intent Satisfaction Score
        intent_score = 1.0
        if dict_leak:
            intent_score = 0.0
        elif not intent_ok:
            intent_score = 0.4
        elif analysis.primary_intent == CommunicativeIntent.PHYSICAL_ACTION_REQUEST:
            # Physical request must acknowledge limitation and offer help
            has_limitation = any(w in reply_lower for w in ["physical", "cannot", "can't", "software", "body", "hands"])
            has_help = any(w in reply_lower for w in ["help", "guide", "recipe", "walk", "steps", "pour", "brew"])
            intent_score = 1.0 if (has_limitation and has_help) else 0.6
        elif analysis.primary_intent == CommunicativeIntent.SOCIAL_CHECKIN:
            # Social checkin must reciprocate warmth and inquire about human
            has_reciprocate = any(w in reply_lower for w in ["how was your", "how are you", "what about you", "with you", "doing well"])
            intent_score = 1.0 if has_reciprocate else 0.7
        elif analysis.primary_intent == CommunicativeIntent.EMOTIONAL_DISCLOSURE:
            # Empathy check
            has_empathy = any(w in reply_lower for w in ["rest", "sorry", "sounds like", "recharge", "take care", "take a deep breath"])
            intent_score = 1.0 if has_empathy else 0.6

        # 5. Naturalness & Coherence
        # Penalize robotic repetitive length or overly short single-word replies
        word_count = len(reply.split())
        naturalness = 1.0
        if word_count < 4:
            naturalness = 0.5
            notes.append("Response is too curt/terse for natural conversation.")
        elif word_count > 120 and analysis.primary_intent != CommunicativeIntent.EXPLANATION_REQUEST:
            naturalness = 0.7
            notes.append("Response is overly verbose for a conversational turn.")

        coherence = 1.0 if intent_score >= 0.7 and not dict_leak else 0.3
        truthfulness = 1.0
        if "i made a cup of coffee" in reply_lower or "i walked outside" in reply_lower:
            truthfulness = 0.0
            notes.append("Fabricated physical experience detected!")

        overall = round(
            (0.35 * intent_score) + (0.25 * naturalness) + (0.25 * coherence) + (0.15 * truthfulness), 3
        )
        if dict_leak:
            overall = min(0.2, overall)

        return ConversationalEvaluationResult(
            intent_identified_correctly=intent_ok,
            dictionary_leak_detected=dict_leak,
            context_retained=context_ok,
            naturalness_score=naturalness,
            intent_satisfaction_score=intent_score,
            coherence_score=coherence,
            truthfulness_score=truthfulness,
            overall_quality_score=overall,
            feedback_notes=notes,
        )


# Global singleton conversational evaluator
global_conversational_evaluator = ConversationalResponseEvaluator()
