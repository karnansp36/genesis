"""CCS Dialogue Subsystem — multi-turn conversation management."""
from .manager import DialogueManager
from .context import ContextManager
from .reference_resolution import ReferenceResolver
from .topic_tracking import TopicTracker
from .clarification import ClarificationEngine

__all__ = [
    "DialogueManager", "ContextManager", "ReferenceResolver",
    "TopicTracker", "ClarificationEngine",
]
