"""Affective, Social, and Emotional Appraisal Engine for Genesis.

Inspired by Meta's EmpatheticDialogues (Rashkin et al.) and Psychological Appraisal Theory.
Provides systematic emotion recognition across 32 appraisal classes, PAD dimensions
(Pleasure-Arousal-Dominance), empathetic response strategy selection, and social politeness regulation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import re


class EmotionCategory(str, Enum):
    """32-Class Emotional Appraisal Taxonomy inspired by EmpatheticDialogues."""

    # Positive / High Valence
    JOYFUL = "joyful"
    EXCITED = "excited"
    PROUD = "proud"
    GRATEFUL = "grateful"
    HOPEFUL = "hopeful"
    CONFIDENT = "confident"
    CONTENT = "content"
    IMPRESSED = "impressed"
    RELIEVED = "relieved"
    SURPRISED_POSITIVE = "surprised_positive"

    # Negative / Challenging
    FRUSTRATED = "frustrated"
    ANXIOUS = "anxious"
    SAD = "sad"
    LONELY = "lonely"
    DEVASTATED = "devastated"
    ANGRY = "angry"
    ASHAMED = "ashamed"
    JEALOUS = "jealous"
    DISGUSTED = "disgusted"
    TERRIFIED = "terrified"
    GUILTY = "guilty"
    APPREHENSIVE = "apprehensive"
    EXHAUSTED = "exhausted"

    # Reflective / Cognitive / Neutral
    CURIOSUS = "curious"
    NOSTALGIC = "nostalgic"
    SENTIMENTAL = "sentimental"
    PENSIVE = "pensive"
    CONFUSED = "confused"
    SURPRISED = "surprised"
    BORED = "bored"
    INDIFFERENT = "indifferent"
    NEUTRAL = "neutral"


class EmpathyStrategy(str, Enum):
    """Conversational empathy and active listening strategies."""

    EMOTIONAL_VALIDATION = "emotional_validation"  # "It's completely natural to feel that way..."
    SHARED_CELEBRATION = "shared_celebration"      # "That's fantastic news! Congratulations..."
    SUPPORTIVE_INQUIRY = "supportive_inquiry"      # "That sounds really tough. What happened?"
    CALMING_REASSURANCE = "calming_reassurance"    # "Take a deep breath; one step at a time..."
    COGNITIVE_PERSPECTIVE = "cognitive_perspective"# "Sometimes a fresh perspective helps untangle it..."
    WARM_RAPPORT = "warm_rapport"                  # Friendly, engaging, polite connection
    NEUTRAL_OBJECTIVE = "neutral_objective"        # Objective, clear, informative tone


class PolitenessRegister(str, Enum):
    """Linguistic politeness registers (Brown & Levinson Politeness Theory)."""

    WARM_CASUAL = "warm_casual"      # Friendly, approachable, peer-like
    EMPATHETIC = "empathetic"        # Gentle, validating, compassionate
    PROFESSIONAL = "professional"    # Courteous, articulate, structured
    SOCRATIC_TUTOR = "socratic_tutor"# Encouraging, thought-provoking, guiding


@dataclass
class AffectiveState:
    """Quantitative emotional and social state inferred from an utterance."""

    primary_emotion: EmotionCategory = EmotionCategory.NEUTRAL
    secondary_emotion: EmotionCategory | None = None
    confidence: float = 0.5
    valence: float = 0.0      # -1.0 (unpleasant) to +1.0 (pleasant)
    arousal: float = 0.0      # 0.0 (calm/passive) to 1.0 (highly activated)
    dominance: float = 0.5    # 0.0 (submissive/overwhelmed) to 1.0 (in control)
    recommended_strategy: EmpathyStrategy = EmpathyStrategy.NEUTRAL_OBJECTIVE
    politeness_register: PolitenessRegister = PolitenessRegister.WARM_CASUAL
    sentiment_markers: list[str] = field(default_factory=list)


# Lexical appraisal lexicon mapping keywords/stems to emotion, PAD, and strategies
AFFECT_LEXICON: dict[str, tuple[EmotionCategory, float, float, float]] = {
    # (Emotion, Valence, Arousal, Dominance)
    # Positive / High Valence
    "happy": (EmotionCategory.JOYFUL, 0.8, 0.6, 0.7),
    "glad": (EmotionCategory.JOYFUL, 0.7, 0.4, 0.6),
    "thrilled": (EmotionCategory.EXCITED, 0.9, 0.9, 0.8),
    "excited": (EmotionCategory.EXCITED, 0.85, 0.85, 0.7),
    "proud": (EmotionCategory.PROUD, 0.8, 0.5, 0.85),
    "accomplished": (EmotionCategory.PROUD, 0.85, 0.5, 0.9),
    "grateful": (EmotionCategory.GRATEFUL, 0.8, 0.4, 0.6),
    "thankful": (EmotionCategory.GRATEFUL, 0.75, 0.35, 0.6),
    "hopeful": (EmotionCategory.HOPEFUL, 0.65, 0.5, 0.55),
    "optimistic": (EmotionCategory.HOPEFUL, 0.7, 0.55, 0.65),
    "confident": (EmotionCategory.CONFIDENT, 0.8, 0.6, 0.9),
    "content": (EmotionCategory.CONTENT, 0.7, 0.2, 0.7),
    "relaxed": (EmotionCategory.CONTENT, 0.7, 0.15, 0.7),
    "relieved": (EmotionCategory.RELIEVED, 0.65, 0.3, 0.6),
    "amazed": (EmotionCategory.IMPRESSED, 0.8, 0.75, 0.6),
    "impressed": (EmotionCategory.IMPRESSED, 0.75, 0.6, 0.65),

    # Negative / Challenging
    "frustrated": (EmotionCategory.FRUSTRATED, -0.7, 0.7, 0.4),
    "annoyed": (EmotionCategory.FRUSTRATED, -0.5, 0.55, 0.5),
    "stuck": (EmotionCategory.FRUSTRATED, -0.6, 0.5, 0.3),
    "anxious": (EmotionCategory.ANXIOUS, -0.7, 0.8, 0.2),
    "nervous": (EmotionCategory.ANXIOUS, -0.6, 0.75, 0.25),
    "worried": (EmotionCategory.ANXIOUS, -0.6, 0.65, 0.3),
    "stressed": (EmotionCategory.ANXIOUS, -0.75, 0.85, 0.25),
    "sad": (EmotionCategory.SAD, -0.75, 0.3, 0.2),
    "depressed": (EmotionCategory.SAD, -0.85, 0.2, 0.15),
    "unhappy": (EmotionCategory.SAD, -0.6, 0.35, 0.3),
    "lonely": (EmotionCategory.LONELY, -0.7, 0.3, 0.2),
    "isolated": (EmotionCategory.LONELY, -0.75, 0.35, 0.2),
    "devastated": (EmotionCategory.DEVASTATED, -0.95, 0.85, 0.1),
    "heartbroken": (EmotionCategory.DEVASTATED, -0.9, 0.7, 0.15),
    "angry": (EmotionCategory.ANGRY, -0.8, 0.85, 0.75),
    "furious": (EmotionCategory.ANGRY, -0.9, 0.95, 0.8),
    "mad": (EmotionCategory.ANGRY, -0.7, 0.75, 0.65),
    "tired": (EmotionCategory.EXHAUSTED, -0.4, 0.15, 0.3),
    "exhausted": (EmotionCategory.EXHAUSTED, -0.6, 0.1, 0.2),
    "drained": (EmotionCategory.EXHAUSTED, -0.65, 0.1, 0.2),
    "burnout": (EmotionCategory.EXHAUSTED, -0.75, 0.2, 0.2),
    "scared": (EmotionCategory.TERRIFIED, -0.85, 0.85, 0.15),
    "afraid": (EmotionCategory.TERRIFIED, -0.8, 0.8, 0.2),
    "guilty": (EmotionCategory.GUILTY, -0.7, 0.5, 0.3),
    "ashamed": (EmotionCategory.ASHAMED, -0.8, 0.6, 0.15),

    # Reflective / Cognitive
    "curious": (EmotionCategory.CURIOSUS, 0.5, 0.6, 0.6),
    "wondering": (EmotionCategory.CURIOSUS, 0.4, 0.4, 0.5),
    "confused": (EmotionCategory.CONFUSED, -0.3, 0.5, 0.3),
    "baffled": (EmotionCategory.CONFUSED, -0.35, 0.55, 0.3),
    "lost": (EmotionCategory.CONFUSED, -0.5, 0.5, 0.25),
    "nostalgic": (EmotionCategory.NOSTALGIC, 0.3, 0.3, 0.5),
    "miss": (EmotionCategory.NOSTALGIC, -0.2, 0.4, 0.4),
    "bored": (EmotionCategory.BORED, -0.4, 0.1, 0.4),
}


class AffectiveEngine:
    """Infers emotion, PAD space values, and selects empathetic response strategy."""

    def analyze(self, text: str, prior_affect: AffectiveState | None = None) -> AffectiveState:
        """Analyze an utterance for emotional indicators and social sentiment."""
        lower = text.lower()
        words = re.findall(r"\b[a-z']+\b", lower)
        
        detected_markers: list[tuple[str, EmotionCategory, float, float, float]] = []

        # Multi-word emotional phrase patterns
        phrases = [
            ("so proud of", EmotionCategory.PROUD, 0.9, 0.6, 0.85),
            ("proud of myself", EmotionCategory.PROUD, 0.9, 0.6, 0.9),
            ("passed my exam", EmotionCategory.RELIEVED, 0.85, 0.7, 0.8),
            ("finally solved", EmotionCategory.PROUD, 0.85, 0.7, 0.8),
            ("so tired", EmotionCategory.EXHAUSTED, -0.6, 0.1, 0.2),
            ("burnt out", EmotionCategory.EXHAUSTED, -0.75, 0.2, 0.2),
            ("can't take it", EmotionCategory.DEVASTATED, -0.85, 0.8, 0.15),
            ("feeling down", EmotionCategory.SAD, -0.65, 0.3, 0.3),
            ("having a hard time", EmotionCategory.FRUSTRATED, -0.6, 0.5, 0.35),
            ("really struggling", EmotionCategory.FRUSTRATED, -0.7, 0.6, 0.3),
            ("made my day", EmotionCategory.JOYFUL, 0.9, 0.7, 0.7),
            ("so excited", EmotionCategory.EXCITED, 0.9, 0.85, 0.7),
            ("don't understand", EmotionCategory.CONFUSED, -0.3, 0.45, 0.3),
            ("makes no sense", EmotionCategory.FRUSTRATED, -0.6, 0.65, 0.4),
        ]
        for phrase, emo, v, a, d in phrases:
            if phrase in lower:
                detected_markers.append((phrase, emo, v, a, d))

        # Single word lookups
        for w in words:
            if w in AFFECT_LEXICON:
                emo, v, a, d = AFFECT_LEXICON[w]
                detected_markers.append((w, emo, v, a, d))

        if not detected_markers:
            # Default neutral / conversational state
            return AffectiveState(
                primary_emotion=EmotionCategory.NEUTRAL,
                confidence=0.3,
                valence=0.0,
                arousal=0.2,
                dominance=0.5,
                recommended_strategy=EmpathyStrategy.WARM_RAPPORT,
                politeness_register=PolitenessRegister.WARM_CASUAL,
                sentiment_markers=[],
            )

        # Aggregate detected markers
        total_v = sum(m[2] for m in detected_markers) / len(detected_markers)
        total_a = sum(m[3] for m in detected_markers) / len(detected_markers)
        total_d = sum(m[4] for m in detected_markers) / len(detected_markers)
        primary_emo = detected_markers[0][1]
        secondary_emo = detected_markers[1][1] if len(detected_markers) > 1 and detected_markers[1][1] != primary_emo else None

        # Determine optimal empathy strategy
        strategy = self._select_strategy(primary_emo, total_v, total_a, total_d)
        register = self._select_register(primary_emo, total_v, total_d)

        return AffectiveState(
            primary_emotion=primary_emo,
            secondary_emotion=secondary_emo,
            confidence=min(0.95, 0.5 + (0.15 * len(detected_markers))),
            valence=round(total_v, 2),
            arousal=round(total_a, 2),
            dominance=round(total_d, 2),
            recommended_strategy=strategy,
            politeness_register=register,
            sentiment_markers=[m[0] for m in detected_markers],
        )

    def _select_strategy(
        self, emotion: EmotionCategory, valence: float, arousal: float, dominance: float
    ) -> EmpathyStrategy:
        """Select active listening strategy based on situation appraisal."""
        if emotion in [EmotionCategory.JOYFUL, EmotionCategory.EXCITED, EmotionCategory.PROUD, EmotionCategory.RELIEVED]:
            return EmpathyStrategy.SHARED_CELEBRATION
        if emotion in [EmotionCategory.DEVASTATED, EmotionCategory.SAD, EmotionCategory.LONELY]:
            return EmpathyStrategy.EMOTIONAL_VALIDATION
        if emotion in [EmotionCategory.ANXIOUS, EmotionCategory.TERRIFIED, EmotionCategory.APPREHENSIVE]:
            return EmpathyStrategy.CALMING_REASSURANCE
        if emotion in [EmotionCategory.FRUSTRATED, EmotionCategory.EXHAUSTED]:
            return EmpathyStrategy.SUPPORTIVE_INQUIRY
        if emotion in [EmotionCategory.CONFUSED, EmotionCategory.CURIOSUS]:
            return EmpathyStrategy.COGNITIVE_PERSPECTIVE
        if valence >= 0.2:
            return EmpathyStrategy.WARM_RAPPORT
        return EmpathyStrategy.NEUTRAL_OBJECTIVE

    def _select_register(
        self, emotion: EmotionCategory, valence: float, dominance: float
    ) -> PolitenessRegister:
        """Select politeness register."""
        if valence < -0.4:
            return PolitenessRegister.EMPATHETIC
        if emotion in [EmotionCategory.CONFUSED, EmotionCategory.CURIOSUS]:
            return PolitenessRegister.SOCRATIC_TUTOR
        return PolitenessRegister.WARM_CASUAL

    def formulate_empathic_acknowledgment(self, affect: AffectiveState) -> str:
        """Generate an authentic empathetic opening anchored in the user's emotion."""
        emo = affect.primary_emotion
        strategy = affect.recommended_strategy

        if strategy == EmpathyStrategy.SHARED_CELEBRATION:
            if emo == EmotionCategory.PROUD:
                return "That is a huge accomplishment, and you should be genuinely proud of that milestone!"
            if emo == EmotionCategory.RELIEVED:
                return "What a huge relief! It's such a great feeling when that weight lifts."
            return "That's wonderful to hear! I'm genuinely glad to hear that."

        if strategy == EmpathyStrategy.EMOTIONAL_VALIDATION:
            if emo == EmotionCategory.LONELY:
                return "Feeling isolated or disconnected can be deeply exhausting, and it's completely valid to feel that way."
            if emo == EmotionCategory.DEVASTATED:
                return "I'm so sorry you're going through that. That sounds heartbreaking and truly difficult."
            return "I'm really sorry to hear that. It is completely understandable that you're feeling down right now."

        if strategy == EmpathyStrategy.CALMING_REASSURANCE:
            return "That sounds overwhelming, but take a slow, deep breath. We can take this one step at a time."

        if strategy == EmpathyStrategy.SUPPORTIVE_INQUIRY:
            if emo == EmotionCategory.EXHAUSTED:
                return "It sounds like you've been pushing yourself hard and running on empty. Make sure to give yourself permission to recharge."
            return "Hitting roadblocks like that is incredibly frustrating. Want to talk through what happened?"

        if strategy == EmpathyStrategy.COGNITIVE_PERSPECTIVE:
            return "It's totally normal to feel turned around when learning something intricate. Let's break it down together."

        return ""


global_affect_engine = AffectiveEngine()
