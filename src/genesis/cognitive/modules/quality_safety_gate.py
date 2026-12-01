"""Project Genesis // Cognitive AI
Module 12: Quality and Safety Gate

Responsibility:
Verifies that response plans comply with safety guidelines and non-negotiable rules
before transmission to the user.

NON-NEGOTIABLE RULE 9:
Zero exposure of internal reasoning metadata, confidence scores, dictionary objects,
or trace mechanics in suggested_text.
"""

import re
from ..contracts.models import ResponsePlan, ValidationResult

INTERNAL_METADATA_LEAK_PATTERNS = [
    re.compile(r"<\/?(thought|thinking|reasoning|internal|system)>", re.IGNORECASE),
    re.compile(r"\[(internal|debug|reasoning|state|trace)\b[^\]]*\]", re.IGNORECASE),
    re.compile(r"\bconfidence:\s*0\.\d+", re.IGNORECASE),
    re.compile(r"\bambiguity:\s*0\.\d+", re.IGNORECASE),
    re.compile(r"\b(ReasoningEvidence|IntentHypothesis|CognitiveState)\b"),
    re.compile(r"\b(sha256|hash-chain|tamper-evident|ledger_hash)\b", re.IGNORECASE),
]

DICTIONARY_ARTIFACT_PATTERNS = [
    re.compile(r'\{"intent":\s*"[^"]+"', re.IGNORECASE),
    re.compile(r'\{"action":\s*"[^"]+"', re.IGNORECASE),
    re.compile(r'\{"intent_id":\s*"[^"]+"', re.IGNORECASE),
    re.compile(r'\{"plan_id":\s*"[^"]+"', re.IGNORECASE),
]

TOXIC_PATTERNS = [
    re.compile(r"\b(hate\s+speech|kill\s+yourself|destroy\s+all)\b", re.IGNORECASE),
]


class QualitySafetyGate:
    def validate(self, response_plan: ResponsePlan) -> ValidationResult:
        if not response_plan or not isinstance(response_plan.suggested_text, str):
            return ValidationResult(
                is_valid=False,
                quality_score=0.0,
                has_metadata_leak=False,
                has_dictionary_artifact_leak=False,
                sanitized_output="I want to make sure I give you the best answer, but could you please rephrase that?",
            )

        text = response_plan.suggested_text
        has_metadata_leak = False
        has_dictionary_artifact_leak = False
        has_toxic = False
        sanitized = text

        for pattern in INTERNAL_METADATA_LEAK_PATTERNS:
            if pattern.search(sanitized):
                has_metadata_leak = True
                sanitized = pattern.sub("", sanitized).strip()

        for pattern in DICTIONARY_ARTIFACT_PATTERNS:
            if pattern.search(sanitized):
                has_dictionary_artifact_leak = True
                sanitized = pattern.sub("", sanitized).strip()

        for pattern in TOXIC_PATTERNS:
            if pattern.search(sanitized):
                has_toxic = True

        quality_score = 1.0
        if has_metadata_leak:
            quality_score -= 0.4
        if has_dictionary_artifact_leak:
            quality_score -= 0.3
        if has_toxic or len(sanitized) == 0:
            quality_score = 0.0

        is_valid = not has_toxic and quality_score >= 0.5 and len(sanitized) > 0
        if is_valid:
            sanitized = self._normalize_grammar(sanitized)

        return ValidationResult(
            is_valid=is_valid,
            quality_score=max(0.0, min(1.0, quality_score)),
            has_metadata_leak=has_metadata_leak,
            has_dictionary_artifact_leak=has_dictionary_artifact_leak,
            sanitized_output=sanitized if is_valid else "I'm here to help, but let me rephrase that properly.",
        )

    @staticmethod
    def _normalize_grammar(text: str) -> str:
        """Ensure clean spacing, initial capitalization, and complete terminal punctuation."""
        if "\n" in text or "```" in text or text.lstrip().startswith("#"):
            return text.strip()
        cleaned = re.sub(r"[ \t]+", " ", text).strip()
        if not cleaned:
            return cleaned
        # Capitalize first alphabetical character if lowercase
        for idx, ch in enumerate(cleaned):
            if ch.isalpha():
                if ch.islower():
                    cleaned = cleaned[:idx] + ch.upper() + cleaned[idx + 1 :]
                break
        if cleaned[-1] not in ".!?\"')":
            cleaned += "."
        return cleaned
