"""Task definitions and lifecycle state machine for CPLE."""

from __future__ import annotations

import enum
import time
import uuid

from pydantic import BaseModel, Field


class TaskState(str, enum.Enum):
    """Lifecycle states of an autonomous learning task."""

    DISCOVERED = "DISCOVERED"
    QUEUED = "QUEUED"
    RESEARCHING = "RESEARCHING"
    EXTRACTED = "EXTRACTED"
    INTERPRETED = "INTERPRETED"
    REASONED = "REASONED"
    VALIDATING = "VALIDATING"
    ACCEPTED = "ACCEPTED"
    REJECTED = "REJECTED"
    FAILED = "FAILED"
    RETRYING = "RETRYING"
    DUPLICATE = "DUPLICATE"


class TaskPriority(int, enum.Enum):
    """Task execution priorities (lower number = higher priority)."""

    CRITICAL_PREREQUISITE = 1
    HIGH_FOUNDATION = 2
    NORMAL_CONCEPT = 3
    LOW_DETAIL = 4
    EXPLORATORY = 5


class ConceptFinding(BaseModel):
    """Atomic conceptual finding extracted and reasoned from research."""

    subject: str
    predicate: str
    object_val: str
    confidence: float = 0.95
    sources: list[str] = Field(default_factory=list)
    evidence_sentence: str = ""
    is_rule: bool = False
    is_example: bool = False
    context_domain: str = "general"


class LearningTask(BaseModel):
    """An independently trackable, asynchronous learning task."""

    task_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    domain: str = "General Knowledge"
    concept: str
    concept_type: str = "concept"  # "concept", "principle", "rule", "example", "syntax"
    parent_concept: str | None = None
    prerequisites: list[str] = Field(default_factory=list)
    priority: TaskPriority = TaskPriority.NORMAL_CONCEPT
    state: TaskState = TaskState.DISCOVERED
    created_at: float = Field(default_factory=time.time)
    started_at: float | None = None
    completed_at: float | None = None
    retry_count: int = 0
    max_retries: int = 2

    # Ingestion & Reasoning artifacts
    sources_read: list[dict[str, str]] = Field(default_factory=list)
    raw_text_chunks: list[str] = Field(default_factory=list)
    extracted_findings: list[ConceptFinding] = Field(default_factory=list)
    interpretation: str = ""
    reasoning_notes: list[str] = Field(default_factory=list)
    validation_verdict: str | None = None
    validation_reason: str = ""
    reward_score: float = 0.0

    @property
    def canonical_key(self) -> str:
        """Normalized unique identifier for deduplication."""
        return f"{self.domain.strip().lower()}::{self.concept.strip().lower()}"

    def transition_to(self, new_state: TaskState, reason: str = "") -> None:
        """Safely transition task to new state with timestamps."""
        self.state = new_state
        if new_state == TaskState.RESEARCHING and self.started_at is None:
            self.started_at = time.time()
        elif new_state in (TaskState.ACCEPTED, TaskState.REJECTED, TaskState.FAILED, TaskState.DUPLICATE):
            self.completed_at = time.time()
        if reason:
            self.reasoning_notes.append(f"State transition -> {new_state.value}: {reason}")
