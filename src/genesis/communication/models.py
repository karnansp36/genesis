"""AURA CCS Data Models.

All data structures used across the CCS pipeline subsystems.
Uses dataclasses to avoid external dependencies.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Observation:
    """Raw input from a human turn."""
    raw_text: str
    source: str = "human"
    timestamp: float = 0.0
    session_id: str = "default"
    turn_number: int = 0


@dataclass
class Token:
    """A single lexical unit with linguistic annotation."""
    surface: str
    lemma: str
    pos: str  # NOUN/VERB/ADJ/ADV/DET/PREP/CONJ/PRON/AUX/PUNCT/NUM/UNK
    position: int
    is_content_word: bool


@dataclass
class SyntaxNode:
    """A node in the dependency parse tree."""
    token: Token
    role: str  # subject/predicate/object/modifier
    head_position: int
    children: list[int] = field(default_factory=list)


@dataclass
class LinguisticAnalysis:
    """Result of perception pipeline analysis."""
    observation: Observation
    tokens: list[Token]
    syntax_nodes: list[SyntaxNode]
    sentence_type: str  # declarative/interrogative/imperative/exclamatory
    is_question: bool
    subject: str | None
    predicate: str | None
    objects: list[str]
    confidence: float = 1.0


@dataclass
class SemanticInterpretation:
    """Semantic meaning extracted from linguistic analysis."""
    analysis: LinguisticAnalysis
    intent: str
    intent_confidence: float
    target_entities: list[str]
    propositions: list[str]
    context_references: list[str]
    ambiguities: list[str]


@dataclass
class ConversationState:
    """Running state of a conversation session."""
    session_id: str
    turns: list[dict[str, Any]] = field(default_factory=list)
    topic_stack: list[str] = field(default_factory=list)
    entity_registry: dict[str, Any] = field(default_factory=dict)
    last_question: str | None = None
    last_intent: str | None = None
    turn_count: int = 0


@dataclass
class ResponsePlan:
    """Plan for generating a response."""
    interpretation: SemanticInterpretation
    response_type: str
    main_message: str
    supporting_points: list[str]
    confidence: float
    requires_clarification: bool = False
    clarification_question: str | None = None
    grounded_facts: list[str] = field(default_factory=list)


@dataclass
class CommunicationFeedback:
    """Feedback on a communication turn for learning."""
    turn_id: str
    expected_response: str
    actual_response: str
    error_type: str | None
    correction: str | None


@dataclass
class CognitiveRequest:
    """Request to the cognitive system (memory, reasoning)."""
    intent: str
    target: str
    context: dict[str, Any] = field(default_factory=dict)
    session_id: str = "default"


@dataclass
class CognitiveResult:
    """Result from the cognitive system."""
    success: bool
    data: Any
    confidence: float
    source: str
    error: str | None = None
