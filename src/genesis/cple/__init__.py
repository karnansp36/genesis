"""AURA Continuous Parallel Learning Engine (CPLE) — Genesis Core.

Autonomous, continuous, domain-independent learning architecture.
Replaces batch barriers with asynchronous streaming task execution,
hierarchical concept discovery, multi-source content caching, and
integrated interpretation, reasoning, and validation.
"""

from .pipeline.task import LearningTask, TaskState, TaskPriority
from .pipeline.queue import ContinuousTaskQueue
from .pipeline.cache import ContentCache
from .discovery.topic_discovery import UniversalTopicDiscoverer
from .knowledge.store import DomainAgnosticKnowledgeStore

__all__ = [
    "LearningTask",
    "TaskState",
    "TaskPriority",
    "ContinuousTaskQueue",
    "ContentCache",
    "UniversalTopicDiscoverer",
    "DomainAgnosticKnowledgeStore",
]
