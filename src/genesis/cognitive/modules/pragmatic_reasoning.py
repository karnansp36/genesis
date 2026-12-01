"""Project Genesis // Cognitive AI
Module 4: Pragmatic Reasoning

Responsibility:
Analyses Gricean maxims, speech acts (assertion, directive, commissive, expressive, declarative),
conversational implicatures (implicit requests vs literal questions), and social stances.
"""

import re
from typing import Any, Dict, List, Optional
from ..contracts.models import (
    CognitiveState,
    IntentHypothesis,
    NormalizedInput,
    SemanticRepresentation,
)


class PragmaticReasoning:
    def process(
        self,
        normalized_input: NormalizedInput,
        semantic_rep: SemanticRepresentation,
        hypotheses: List[IntentHypothesis],
        cognitive_state: Optional[CognitiveState] = None,
    ) -> Dict[str, Any]:
        if not normalized_input or not semantic_rep:
            raise ValueError("PragmaticReasoning requires normalized_input and semantic_rep.")

        text = normalized_input.normalized_text.lower()
        top_intent = hypotheses[0].intent_id if hypotheses else "general_conversation"

        speech_act = self._classify_speech_act(text, top_intent)
        implicatures = self._extract_implicatures(text, top_intent, speech_act)
        social_stance = self._detect_social_stance(text)
        politeness = self._assess_politeness(text)

        is_implicit = any(imp.get("type") == "implicit_directive" for imp in implicatures)

        return {
            "speech_act": speech_act,
            "implicatures": implicatures,
            "social_stance": social_stance,
            "politeness": politeness,
            "is_implicit_request": is_implicit,
        }

    def _classify_speech_act(self, text: str, top_intent: str) -> str:
        if (
            re.search(r"^(please\s+)?(do|run|fix|start|stop|show|tell|deploy|give|find|restart)\b", text, re.IGNORECASE)
            or text.startswith("can you ")
            or text.startswith("could you ")
        ):
            return "directive"
        if re.search(r"^(i\s+will|i\s+promise|i\s+can\s+do\s+that|let\s+me)\b", text, re.IGNORECASE):
            return "commissive"
        if top_intent in ("express_gratitude", "social_greeting", "social_playful_banter", "acknowledgment_positive") or re.search(r"^(sorry|congrats|wow|ouch|kidding|haha)\b", text, re.IGNORECASE):
            return "expressive"
        if top_intent in ("conversational_repair", "architectural_critique"):
            return "meta_dialogue_repair"
        if re.search(r"^(i\s+declare|hereby|status\s+is\s+set)\b", text, re.IGNORECASE):
            return "declarative"
        return "assertive"

    def _extract_implicatures(self, text: str, top_intent: str, speech_act: str) -> List[Dict[str, Any]]:
        implicatures: List[Dict[str, Any]] = []

        if top_intent == "social_playful_banter" or re.search(r"\b(just\s+kidding|kidding|just\s+joking)\b", text, re.IGNORECASE):
            implicatures.append({
                "type": "playful_retraction",
                "description": "User indicates previous statement or provocation was teasing/humorous; invites warm rapport and playful alignment.",
                "confidence": 0.98,
            })

        if top_intent == "conversational_repair" or re.search(r"\b(blabbering|misunderstand|nonsense)\b", text, re.IGNORECASE):
            implicatures.append({
                "type": "demand_clarity_and_repair",
                "description": "User flags previous assistant turn as confusing, repetitive, or misplaced; demands direct, humble discourse repair.",
                "confidence": 0.95,
            })

        if top_intent == "architectural_critique":
            implicatures.append({
                "type": "demand_dynamic_generation",
                "description": "User rejects rigid template matching and demands dynamic, intelligent natural generation across diverse questions.",
                "confidence": 0.96,
            })

        if re.search(r"^(can|could|would)\s+you\b", text, re.IGNORECASE):
            implicatures.append({
                "type": "implicit_directive",
                "description": "Surface question acts as an action request rather than a query of physical or cognitive capability.",
                "confidence": 0.92,
            })

        if re.search(r"\b(too slow|down|broken|failing|error)\b", text, re.IGNORECASE) and "?" not in text:
            implicatures.append({
                "type": "implicit_directive",
                "description": "Problem statement implicates desire for diagnosis or corrective remedy.",
                "confidence": 0.85,
            })

        if top_intent == "express_gratitude":
            implicatures.append({
                "type": "conversational_closure",
                "description": "Expression of thanks suggests user goal was satisfied or acknowledged.",
                "confidence": 0.88,
            })

        return implicatures

    def _detect_social_stance(self, text: str) -> Dict[str, str]:
        stance = "collaborative"
        urgency = "normal"

        if re.search(r"\b(asap|urgent|hurry|emergency|immediately|right\s+now)\b", text, re.IGNORECASE):
            urgency = "high"
            stance = "pressing"
        elif re.search(r"\b(frustrated|annoyed|again\?|not\s+working\s+again|ridiculous)\b", text, re.IGNORECASE):
            stance = "frustrated"
        elif re.search(r"\b(haha|lol|rofl|funny|joke)\b", text, re.IGNORECASE):
            stance = "playful"

        return {"primary_stance": stance, "urgency_level": urgency}

    def _assess_politeness(self, text: str) -> Dict[str, Any]:
        has_please = bool(re.search(r"\b(please|kindly|pls)\b", text, re.IGNORECASE))
        has_thanks = bool(re.search(r"\b(thanks|thank\s+you)\b", text, re.IGNORECASE))
        has_softener = bool(re.search(r"\b(could\s+you|would\s+you\s+mind|if\s+possible)\b", text, re.IGNORECASE))

        level = "neutral"
        if has_please or has_thanks or has_softener:
            level = "polite"
        elif re.search(r"^[a-z]+!+$", text, re.IGNORECASE):
            level = "blunt"

        return {"level": level, "has_courtesy_markers": has_please or has_thanks}
