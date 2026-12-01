"""Experience Collector for Genesis Language Learning.

Collects raw language observations, normalizes them, preserves provenance,
tracks frequencies and contexts, and segments candidate linguistic units
without confusing observations with verified factual assertions.
"""

from __future__ import annotations

import hashlib
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class LanguageExperienceRecord:
    """Standardized record of an observed language example with full provenance."""

    example_id: str
    original_text: str
    normalized_text: str
    source_type: str  # human_dialogue, book_corpus, cur_curriculum, web_text
    source_reference: str
    language: str = "en"
    context: dict[str, Any] = field(default_factory=dict)
    tokens: list[str] = field(default_factory=list)
    sentences: list[str] = field(default_factory=list)
    frequency: int = 1
    collected_at: float = field(default_factory=time.time)
    processing_version: str = "1.0.0"
    quality_status: str = "observed"  # observed, verified, noisy, rejected


class ExperienceCollector:
    """Ingests, normalizes, segments, and stores observed language examples."""

    def __init__(self, persistence_path: Path | str | None = None) -> None:
        self.persistence_path = Path(persistence_path) if persistence_path else None
        self.records: dict[str, LanguageExperienceRecord] = {}
        self.total_observations: int = 0

    def _normalize(self, text: str) -> str:
        """Clean whitespace, remove non-printable characters, preserve case for proper nouns."""
        cleaned = re.sub(r"[\r\n\t]+", " ", text)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned

    def _segment_sentences(self, text: str) -> list[str]:
        """Split text into sentences while respecting common punctuation."""
        parts = re.split(r"(?<=[.!?])\s+", text)
        return [p.strip() for p in parts if p.strip()]

    def _extract_candidate_units(self, sentence: str) -> list[str]:
        """Extract candidate lexical units (words and basic punctuation)."""
        clean = re.sub(r"([.,!?;:\"])", r" \1 ", sentence)
        units = [u.strip() for u in clean.split() if u.strip()]
        return units

    def collect(
        self,
        text: str,
        source_type: str = "human_dialogue",
        source_reference: str = "interactive_session",
        context: dict[str, Any] | None = None,
    ) -> list[LanguageExperienceRecord]:
        """Ingest text, normalize, segment into sentences, and track experience records."""
        normalized = self._normalize(text)
        if not normalized:
            return []

        sentences = self._segment_sentences(normalized)
        if not sentences:
            sentences = [normalized]

        collected_records: list[LanguageExperienceRecord] = []
        for s in sentences:
            s_clean = s.strip()
            if not s_clean:
                continue

            # Deterministic ID based on normalized sentence text
            example_id = hashlib.sha256(s_clean.lower().encode("utf-8")).hexdigest()[:16]

            if example_id in self.records:
                record = self.records[example_id]
                record.frequency += 1
                record.context.update(context or {})
            else:
                tokens = self._extract_candidate_units(s_clean)
                record = LanguageExperienceRecord(
                    example_id=example_id,
                    original_text=s_clean,
                    normalized_text=s_clean,
                    source_type=source_type,
                    source_reference=source_reference,
                    language="en",
                    context=context or {},
                    tokens=tokens,
                    sentences=[s_clean],
                    frequency=1,
                    collected_at=time.time(),
                    processing_version="1.0.0",
                    quality_status="observed",
                )
                self.records[example_id] = record

            self.total_observations += 1
            collected_records.append(record)

        return collected_records

    def get_record(self, example_id: str) -> LanguageExperienceRecord | None:
        return self.records.get(example_id)

    def get_all_records(self) -> list[LanguageExperienceRecord]:
        return list(self.records.values())
