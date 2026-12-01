"""Project Genesis // Cognitive AI
Module 3: Intent Inference

Responsibility:
Ingests SemanticRepresentation and CognitiveState, generating a multi-hypothesis
intent distribution with calibrated confidence scores [0.0 - 1.0] and ambiguity flags.

NON-NEGOTIABLE RULE 10:
Inferred intentions are hypotheses, NEVER confirmed user intentions.
"""

import re
from typing import List, Optional
from ..contracts.models import (
    CognitiveState,
    IntentHypothesis,
    NormalizedInput,
    SemanticRepresentation,
)

INTENT_DEFINITIONS = [
    {
        "intent_id": "social_greeting",
        "domain": "social",
        "patterns": [
            re.compile(r"\b(hi|hello|hey|good\s+(morning|afternoon|evening)|howdy)\b", re.IGNORECASE),
            re.compile(r"\bhow\s+are\s+you\b", re.IGNORECASE),
        ],
        "base_confidence": 0.95,
    },
    {
        "intent_id": "express_gratitude",
        "domain": "social",
        "patterns": [re.compile(r"\b(thanks|thank\s+you|thx|much\s+appreciated|awesome\s+thanks)\b", re.IGNORECASE)],
        "base_confidence": 0.95,
    },
    {
        "intent_id": "seek_clarification",
        "domain": "discourse",
        "patterns": [re.compile(r"^(why|how\s+come|what\s+do\s+you\s+mean|how\s+so|can\s+you\s+clarify|i\s+do\s+not\s+understand|confused)\b", re.IGNORECASE)],
        "base_confidence": 0.88,
    },
    {
        "intent_id": "execute_command",
        "domain": "operations",
        "patterns": [re.compile(r"\b(restart|start|stop|run|deploy|build|test|execute|rebuild|kill|reload|verify)\b", re.IGNORECASE)],
        "base_confidence": 0.90,
    },
    {
        "intent_id": "query_status",
        "domain": "observability",
        "patterns": [
            re.compile(r"\b(status|health|is\s+it\s+running|check\s+status|health\s*check|performing|performance|pending)\b", re.IGNORECASE),
            re.compile(r"\bhow\s+is\s+.*(performing|running|doing)\b", re.IGNORECASE),
            re.compile(r"\bwhat\s+is\s+pending\b", re.IGNORECASE),
        ],
        "base_confidence": 0.88,
    },
    {
        "intent_id": "query_information",
        "domain": "knowledge",
        "patterns": [
            re.compile(r"^(what|where|when|who|which|did|does|do|can|could|would)\b.*\?", re.IGNORECASE),
            re.compile(r"\b(explain|describe|tell\s+me\s+about|what\s+is|who\s+is|do\s+you\s+know|know\s+about|have\s+you\s+heard\s+of|search\s+for|look\s+up)\b", re.IGNORECASE),
            re.compile(r"^(what|where|when|who|which|how)\s+(is|are|was|were|did|does|do)\b", re.IGNORECASE),
        ],
        "base_confidence": 0.88,
    },
    {
        "intent_id": "report_issue",
        "domain": "diagnostics",
        "patterns": [re.compile(r"\b(error|failed|failing|bug|crash|broken|exception|traceback|cannot|not\s+working|problem|stopped)\b", re.IGNORECASE)],
        "base_confidence": 0.88,
    },
    {
        "intent_id": "correction",
        "domain": "dialogue_management",
        "patterns": [
            re.compile(r"^(no|nope|not\s+that|i\s+meant|wrong)\b", re.IGNORECASE),
            re.compile(r"\bactually,\s*not\b", re.IGNORECASE),
        ],
        "base_confidence": 0.90,
    },
    {
        "intent_id": "general_conversation",
        "domain": "general",
        "patterns": [re.compile(r"\b(switch\s+over|discuss|talk\s+about|let's\s+switch)\b", re.IGNORECASE)],
        "base_confidence": 0.80,
    },
    {
        "intent_id": "inquire_identity",
        "domain": "social",
        "patterns": [
            re.compile(r"\b(who\s+are\s+you|what\s+is\s+your\s+name|what\'?s\s+your\s+name|who\s+made\s+you|tell\s+me\s+about\s+yourself|introduce\s+yourself)\b", re.IGNORECASE),
        ],
        "base_confidence": 0.95,
    },
    {
        "intent_id": "affirmation",
        "domain": "dialogue_management",
        "patterns": [re.compile(r"^(yes|yep|yeah|sure|ok|okay|proceed|confirm|do\s+it|approved)\b", re.IGNORECASE)],
        "base_confidence": 0.92,
    },
    {
        "intent_id": "social_playful_banter",
        "domain": "social",
        "patterns": [
            re.compile(r"\b(i\s+just\s+kidding|just\s+kidding|just\s+joking|i\s+am\s+kidding|jk|just\s+messing\s+with\s+you|kidding)\b", re.IGNORECASE),
        ],
        "base_confidence": 0.96,
    },
    {
        "intent_id": "acknowledgment_positive",
        "domain": "social",
        "patterns": [
            re.compile(r"\b(wo+w|great\s+response|nice\s+one|awesome|that\s+is\s+good|that\'?s\s+good|wonderful|cool)\b", re.IGNORECASE),
        ],
        "base_confidence": 0.92,
    },
    {
        "intent_id": "conversational_repair",
        "domain": "dialogue_management",
        "patterns": [
            re.compile(r"\b(what\s+are\s+you\s+blabbering|what\s+do\s+you\s+misunderstand|what\s+are\s+you\s+talking\s+about|makes\s+no\s+sense|nonsense|confusing\s+reply)\b", re.IGNORECASE),
            re.compile(r"\b(are\s+you\s+aware\s+of\s+the\s+conversation|what\s+qns\s+i\s+asked|what\s+question\s+did\s+i\s+ask)\b", re.IGNORECASE),
        ],
        "base_confidence": 0.95,
    },
    {
        "intent_id": "architectural_critique",
        "domain": "meta_system",
        "patterns": [
            re.compile(r"\b(why\s+(is\s+it\s+|it\s+is\s+)?hard\s*cod(e|ed)|why\s+hardcode|what\s+if\s+am\s+asking\s+for\s+some\s+toher\s+qns)\b", re.IGNORECASE),
        ],
        "base_confidence": 0.95,
    },
]


class IntentInference:
    def process(
        self,
        normalized_input: NormalizedInput,
        semantic_rep: SemanticRepresentation,
        cognitive_state: Optional[CognitiveState] = None,
    ) -> List[IntentHypothesis]:
        if not normalized_input or not isinstance(normalized_input.normalized_text, str):
            raise ValueError("IntentInference requires a valid NormalizedInput.")

        text = normalized_input.normalized_text
        tokens = normalized_input.tokens
        hypotheses: List[IntentHypothesis] = []

        is_question_asking_about_issue = bool(re.search(r"^(did|was|when|where|how)\b.*\?", text, re.IGNORECASE))

        for defn in INTENT_DEFINITIONS:
            if defn["intent_id"] == "report_issue" and is_question_asking_about_issue:
                continue

            matched = False
            matched_tokens = []

            for pattern in defn["patterns"]:
                if pattern.search(text):
                    matched = True
                    matched_tokens.extend([t for t in tokens if pattern.search(t) or t in text.lower()])

            if matched:
                confidence = defn["base_confidence"]
                if semantic_rep and any(e.category == "system_component" for e in semantic_rep.entities):
                    if defn["intent_id"] in ("execute_command", "query_status"):
                        confidence = min(0.99, confidence + 0.05)

                hypotheses.append(IntentHypothesis(
                    intent_id=defn["intent_id"],
                    domain=defn["domain"],
                    confidence=round(confidence, 2),
                    evidence_tokens=list(dict.fromkeys(matched_tokens))[:5],
                    is_clarification_required=False,
                ))

        if not hypotheses:
            is_incomplete = text.endswith("...") or len(tokens) <= 1
            hypotheses.append(IntentHypothesis(
                intent_id="general_conversation",
                domain="general",
                confidence=0.65 if is_incomplete else 0.85,
                evidence_tokens=tokens[:3],
                is_clarification_required=is_incomplete,
            ))

        hypotheses.sort(key=lambda h: h.confidence, reverse=True)

        top = hypotheses[0]
        second = hypotheses[1] if len(hypotheses) > 1 else None
        is_ambiguous = (
            (second is not None and (top.confidence - second.confidence) < 0.15 and top.confidence < 0.70)
            or (len(tokens) <= 1 and top.intent_id == "general_conversation")
            or text.endswith("...")
            or bool(re.search(r"\b(fine\s+but\s+.*stopped)\b", text, re.IGNORECASE))
        )

        if is_ambiguous:
            hypotheses[0] = IntentHypothesis(
                intent_id=top.intent_id,
                domain=top.domain,
                confidence=top.confidence,
                evidence_tokens=top.evidence_tokens,
                is_clarification_required=True,
            )

        return hypotheses
