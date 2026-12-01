"""Genesis Retrieval-Augmented Generation (RAG) Conversational Intelligence Subsystem.

Provides:
- SemanticVectorizer: Subword character n-gram + TF-IDF sparse vectorizer.
- ConversationRAGRetriever: Multi-turn history, episodic user anchors, and graph relation retrieval.
- SemanticIntentEvaluator: Vector prototype intent classification and robust entity extraction.
- ContextualRAGGenerator: Natural language generation grounded in retrieved conversation context.
"""

from genesis.communication.rag.embeddings import (
    SemanticVectorizer,
    global_semantic_vectorizer,
)
from genesis.communication.rag.conversation_rag import (
    TurnDocument,
    RAGContext,
    ConversationRAGRetriever,
    global_conversation_rag,
)
from genesis.communication.rag.semantic_intent_evaluator import (
    InteractionCategory,
    SemanticIntentEvaluator,
    global_semantic_intent_evaluator,
)
from genesis.communication.rag.rag_generator import (
    ContextualRAGGenerator,
    global_rag_generator,
)

__all__ = [
    "SemanticVectorizer",
    "global_semantic_vectorizer",
    "TurnDocument",
    "RAGContext",
    "ConversationRAGRetriever",
    "global_conversation_rag",
    "InteractionCategory",
    "SemanticIntentEvaluator",
    "global_semantic_intent_evaluator",
    "ContextualRAGGenerator",
    "global_rag_generator",
]
