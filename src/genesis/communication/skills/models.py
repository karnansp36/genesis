"""Data models for the 10 interconnected communication skills."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class CommunicationSkillType(str, Enum):
    """The 10 essential interconnected dimensions of human communication."""

    VOCABULARY = "vocabulary"
    GRAMMAR = "grammar"
    SEMANTICS = "semantics"
    PHONETICS = "phonetics"
    LISTENING_COMPREHENSION = "listening_comprehension"
    READING_COMPREHENSION = "reading_comprehension"
    SPEAKING = "speaking"
    WRITING = "writing"
    PRAGMATICS = "pragmatics"
    DISCOURSE_COHERENCE = "discourse_coherence"


class SkillAssessment(BaseModel):
    """Assessment of proficiency in a specific communication skill."""

    skill_type: CommunicationSkillType
    proficiency_score: float  # 0.0 to 1.0
    evaluated_items: int = 0
    passed_items: int = 0
    diagnostic_notes: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)


class HolisticCommunicationProfile(BaseModel):
    """Integrated 10-skill evaluation profile of communicative competence."""

    overall_proficiency: float
    skills: dict[str, SkillAssessment] = Field(default_factory=dict)
    mastered_skills_count: int = 0
    emerging_skills_count: int = 0
    needs_improvement_count: int = 0
