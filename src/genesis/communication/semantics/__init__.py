"""CCS Semantics Subsystem — extracts meaning from linguistic structures."""
from .lexical import LexicalKnowledgeEngine
from .word_sense import WordSenseDisambiguator
from .entity import EntityRecognizer
from .relation import RelationshipExtractor
from .parser import SemanticParser
from .ambiguity import AmbiguityManager

__all__ = [
    "LexicalKnowledgeEngine", "WordSenseDisambiguator", "EntityRecognizer",
    "RelationshipExtractor", "SemanticParser", "AmbiguityManager",
]
