"""CCS Learning Subsystem — learns from conversations."""
from .experience_collector import ExperienceCollector, LanguageExperienceRecord
from .vocabulary_learning import VocabularyLearner, LexicalUnit
from .grammar_induction import GrammarInducer, SyntacticPattern
from .semantic_learning import SemanticLearner
from .feedback_learning import FeedbackLearner
from .transfer import TransferLearner

__all__ = [
    "ExperienceCollector",
    "LanguageExperienceRecord",
    "VocabularyLearner",
    "LexicalUnit",
    "GrammarInducer",
    "SyntacticPattern",
    "SemanticLearner",
    "FeedbackLearner",
    "TransferLearner",
]
