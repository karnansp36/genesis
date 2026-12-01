"""Project Genesis // Cognitive AI
Shared Engineering Contracts (Pydantic v2 Models)

Strict specifications and deep immutability (frozen=True) for all 10 inter-module contracts.
"""

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field


class EntityItem(BaseModel):
    model_config = ConfigDict(frozen=True)
    name: str = Field(min_length=1)
    category: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)


class TripleItem(BaseModel):
    model_config = ConfigDict(frozen=True)
    subject: str = Field(min_length=1)
    predicate: str = Field(min_length=1)
    target: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)


class LexicalSenseItem(BaseModel):
    model_config = ConfigDict(frozen=True)
    word: str = Field(min_length=1)
    sense_id: str = Field(min_length=1)
    definition: str = Field(default="")


class UserMessage(BaseModel):
    model_config = ConfigDict(frozen=True)
    message_id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    raw_text: str
    timestamp: float = Field(ge=0.0)
    channel: Literal["web", "api", "cli"] = "web"
    metadata: Dict[str, Any] = Field(default_factory=dict)


class NormalizedInput(BaseModel):
    model_config = ConfigDict(frozen=True)
    message_id: str = Field(min_length=1)
    raw_text: str
    normalized_text: str
    tokens: List[str]
    corrections: Dict[str, str] = Field(default_factory=dict)
    preserved_punctuation: str = ""


class SemanticRepresentation(BaseModel):
    model_config = ConfigDict(frozen=True)
    message_id: str = Field(min_length=1)
    entities: List[EntityItem] = Field(default_factory=list)
    triples: List[TripleItem] = Field(default_factory=list)
    lexical_senses: List[LexicalSenseItem] = Field(default_factory=list)
    clauses: List[str] = Field(default_factory=list)


class IntentHypothesis(BaseModel):
    model_config = ConfigDict(frozen=True)
    intent_id: str = Field(min_length=1)
    domain: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    evidence_tokens: List[str] = Field(default_factory=list)
    is_clarification_required: bool = False


class CognitiveState(BaseModel):
    model_config = ConfigDict(frozen=True)
    session_id: str = Field(min_length=1)
    turn_index: int = Field(ge=0)
    active_topic: str
    active_concept: str
    discourse_stack: List[str] = Field(default_factory=list)
    unconfirmed_hypotheses: List[IntentHypothesis] = Field(default_factory=list)


class MemoryRecord(BaseModel):
    model_config = ConfigDict(frozen=True)
    record_id: str = Field(min_length=1)
    record_type: Literal["episodic_block", "semantic_triple", "user_anchor"]
    payload: Dict[str, Any]
    hash_sha256: str = Field(min_length=64)
    timestamp: float = Field(ge=0.0)


class Goal(BaseModel):
    model_config = ConfigDict(frozen=True)
    goal_id: str = Field(min_length=1)
    description: str = Field(min_length=1)
    status: Literal["hypothesized", "confirming", "confirmed", "active", "blocked", "achieved"]
    confidence: float = Field(ge=0.0, le=1.0)
    sub_goals: List[str] = Field(default_factory=list)


class GoalPlan(BaseModel):
    model_config = ConfigDict(frozen=True)
    plan_id: str = Field(min_length=1)
    primary_goal: Goal
    secondary_goals: List[Goal] = Field(default_factory=list)
    clarification_needed: bool = False


class ReasoningEvidence(BaseModel):
    model_config = ConfigDict(frozen=True)
    derivation_steps: List[str] = Field(default_factory=list)
    premises: List[str] = Field(default_factory=list)
    formal_model: str = "Bayesian Epistemic Inference O(1)"
    epistemic_confidence: float = Field(ge=0.0, le=1.0)
    iteration_count: int = Field(ge=1, le=5)  # Enforces <= 5 bounded iterations


class ResponsePlan(BaseModel):
    model_config = ConfigDict(frozen=True)
    plan_id: str = Field(min_length=1)
    action_type: Literal[
        "direct_answer",
        "clarify_ambiguity",
        "collaborative_debug",
        "empathic_chat",
        "task_execution",
    ]
    suggested_text: str = Field(min_length=1)
    target_concept: Optional[str] = None
    proposed_follow_up: Optional[str] = None


class ValidationResult(BaseModel):
    model_config = ConfigDict(frozen=True)
    is_valid: bool
    quality_score: float = Field(ge=0.0, le=1.0)
    has_metadata_leak: bool = False
    has_dictionary_artifact_leak: bool = False
    sanitized_output: str
