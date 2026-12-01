"""CCS Generation Subsystem — produces natural language output."""
from .grammar import GrammarEngine
from .sentence_planner import SentencePlanner
from .realization import SentenceRealizer
from .paragraph_builder import ParagraphBuilder
from .formatter import OutputFormatter

__all__ = [
    "GrammarEngine", "SentencePlanner", "SentenceRealizer",
    "ParagraphBuilder", "OutputFormatter",
]
