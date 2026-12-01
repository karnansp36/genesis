"""Project Genesis // Cognitive AI Root Package"""

from .contracts import (
    EntityItem,
    TripleItem,
    LexicalSenseItem,
    UserMessage,
    NormalizedInput,
    SemanticRepresentation,
    IntentHypothesis,
    CognitiveState,
    MemoryRecord,
    Goal,
    GoalPlan,
    ReasoningEvidence,
    ResponsePlan,
    ValidationResult,
)
from .modules import (
    InputIntelligence,
    SemanticUnderstanding,
    IntentInference,
    PragmaticReasoning,
    ConversationStateManager,
    ReferenceResolver,
    MemoryEngine,
    UserWorldModel,
    GoalManager,
    ReasoningEngine,
    ResponsePlanner,
    QualitySafetyGate,
    LearningEvaluationEngine,
)
from .pipeline import CognitiveOrchestrator
from .evaluation import BenchmarkRunner
from .evolution import FailureCapture, RegressionGenerator, HumanApprovalGate

__all__ = [
    # Contracts
    "EntityItem",
    "TripleItem",
    "LexicalSenseItem",
    "UserMessage",
    "NormalizedInput",
    "SemanticRepresentation",
    "IntentHypothesis",
    "CognitiveState",
    "MemoryRecord",
    "Goal",
    "GoalPlan",
    "ReasoningEvidence",
    "ResponsePlan",
    "ValidationResult",
    # Modules
    "InputIntelligence",
    "SemanticUnderstanding",
    "IntentInference",
    "PragmaticReasoning",
    "ConversationStateManager",
    "ReferenceResolver",
    "MemoryEngine",
    "UserWorldModel",
    "GoalManager",
    "ReasoningEngine",
    "ResponsePlanner",
    "QualitySafetyGate",
    "LearningEvaluationEngine",
    # Pipeline
    "CognitiveOrchestrator",
    # Evaluation
    "BenchmarkRunner",
    # Evolution
    "FailureCapture",
    "RegressionGenerator",
    "HumanApprovalGate",
]
