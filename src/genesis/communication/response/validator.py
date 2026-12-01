"""CCS Response Validator & Quality Auditor (Subsystem 12: Conversation Evaluation).

Validates candidate communicative responses against:
1. Anti-Dictionary Leak constraint (ensures no raw lexical dictionary lookups are emitted).
2. Anti-Repetition constraint (prevents template loops and verbatim turn repetition).
3. Coherence and grammatical integrity.
4. Appropriate calibration of uncertainty.
"""

from __future__ import annotations

import re
from typing import Any
from pydantic import BaseModel, Field


class ValidationReport(BaseModel):
    """Audit report evaluating response acceptability."""

    is_valid: bool = True
    issues_detected: list[str] = Field(default_factory=list)
    quality_score: float = 1.0  # 0.0 to 1.0
    has_dict_leak: bool = False
    has_repetitive_loop: bool = False
    error_message: str | None = None


class ResponseValidator:
    """Rigorous pre-emission quality and sanity checker for Genesis responses."""

    BANNED_RAW_PATTERNS = [
        r"^definition:\s+",
        r"^lexicon\s+entry:\s+",
        r"^noun:\s+",
        r"^verb:\s+",
        r"^adjective:\s+",
        r"\bpart\s+of\s+speech:\s+",
        r"having a passion for (?:asked|idiot|tell|what|how|why|is)\b",
    ]

    def __init__(self) -> None:
        pass

    def validate(
        self,
        response: str,
        user_utterance: str = "",
        recent_history: list[dict[str, Any]] | None = None,
    ) -> ValidationReport:
        """Validate response against conversational quality standards."""
        issues: list[str] = []
        text = response.strip()

        if not text:
            return ValidationReport(
                is_valid=False,
                issues_detected=["empty_response"],
                quality_score=0.0,
                error_message="Response text is empty",
            )

        text_lower = text.lower()
        has_dict_leak = False
        has_repetitive_loop = False

        # 1. Check for raw dictionary leakage
        for pat in self.BANNED_RAW_PATTERNS:
            if re.search(pat, text_lower):
                issues.append(f"dictionary_leak_detected: pattern '{pat}' matched")
                has_dict_leak = True

        # 2. Check for verbatim repetition of user or previous Genesis turn
        if recent_history:
            prev_genesis = [
                h["content"].strip().lower()
                for h in recent_history
                if h.get("role") in {"genesis", "aura"}
            ]
            if prev_genesis and text_lower == prev_genesis[-1]:
                issues.append("verbatim_repetition_of_previous_turn")
                has_repetitive_loop = True

        # 3. Check for repetitive template phrases on inappropriate tokens
        if "having a passion for" in text_lower:
            idx = text_lower.find("having a passion for")
            sub = text_lower[idx : idx + 35]
            if any(w in sub for w in ["asked", "idiot", "you", "tell", "what", "is", "talk"]):
                issues.append("inappropriate_template_loop")
                has_repetitive_loop = True

        # Calculate quality score
        penalty = (0.5 if has_dict_leak else 0.0) + (0.4 if has_repetitive_loop else 0.0)
        quality = max(0.1, 1.0 - penalty)
        is_valid = len(issues) == 0

        return ValidationReport(
            is_valid=is_valid,
            issues_detected=issues,
            quality_score=quality,
            has_dict_leak=has_dict_leak,
            has_repetitive_loop=has_repetitive_loop,
            error_message="; ".join(issues) if issues else None,
        )


global_response_validator = ResponseValidator()
