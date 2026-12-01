"""Project Genesis // Cognitive AI
Module 6: Reference Resolver

Responsibility:
Resolves anaphora and deictic references ("it", "that", "this", "they"),
elliptical queries ("Why?", "Status?"), and temporal anchors.
"""

from datetime import datetime, timedelta
import re
from typing import Any, Dict, List, Optional
from ..contracts.models import (
    CognitiveState,
    NormalizedInput,
    SemanticRepresentation,
)


class ReferenceResolver:
    def resolve(
        self,
        normalized_input: NormalizedInput,
        semantic_rep: SemanticRepresentation,
        cognitive_state: Optional[CognitiveState] = None,
    ) -> Dict[str, Any]:
        if not normalized_input or not semantic_rep:
            raise ValueError("ReferenceResolver requires normalized_input and semantic_rep.")

        text = normalized_input.normalized_text
        tokens = normalized_input.tokens
        discourse = cognitive_state.discourse_stack if cognitive_state else []

        anaphora_resolutions: List[Dict[str, Any]] = []
        resolved_text = text

        pronoun_matches = list(re.finditer(r"\b(it|that|this|these|those|they)\b", text, re.IGNORECASE))
        if pronoun_matches and discourse:
            most_salient = discourse[-1]
            for m in pronoun_matches:
                pronoun = m.group(0)
                anaphora_resolutions.append({
                    "pronoun": pronoun,
                    "resolved_to": most_salient,
                    "confidence": 0.88,
                    "source": "discourse_stack_salience",
                })
                resolved_text = re.sub(rf"\b{pronoun}\b", most_salient, resolved_text, flags=re.IGNORECASE)

        is_elliptical = False
        ellipsis_expansion: Optional[str] = None

        if len(tokens) <= 2:
            lower = re.sub(r"[?!.,]", "", text).lower().strip()
            if lower in ("why", "how", "how so"):
                is_elliptical = True
                topic = cognitive_state.active_topic if cognitive_state else "previous statement"
                ellipsis_expansion = f"Explain the rationale or cause regarding {topic}"
            elif lower in ("status", "check"):
                is_elliptical = True
                target = discourse[-1] if discourse else "system"
                ellipsis_expansion = f"What is the current status of {target}?"

        temporal_resolutions = self._resolve_temporal(text)

        return {
            "raw_text": text,
            "resolved_text": ellipsis_expansion or resolved_text,
            "has_resolutions": bool(anaphora_resolutions or is_elliptical or temporal_resolutions),
            "anaphora_resolutions": anaphora_resolutions,
            "is_elliptical": is_elliptical,
            "ellipsis_expansion": ellipsis_expansion,
            "temporal_resolutions": temporal_resolutions,
        }

    def _resolve_temporal(self, text: str) -> List[Dict[str, str]]:
        resolutions = []
        now = datetime.now()

        if re.search(r"\byesterday\b", text, re.IGNORECASE):
            d = now - timedelta(days=1)
            resolutions.append({"term": "yesterday", "anchor_iso": d.strftime("%Y-%m-%d")})
        if re.search(r"\b(today|now)\b", text, re.IGNORECASE):
            resolutions.append({"term": "today", "anchor_iso": now.strftime("%Y-%m-%d")})
        if re.search(r"\btomorrow\b", text, re.IGNORECASE):
            d = now + timedelta(days=1)
            resolutions.append({"term": "tomorrow", "anchor_iso": d.strftime("%Y-%m-%d")})

        return resolutions
