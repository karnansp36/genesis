"""Pragmatic Understanding, Speech Act Theory, and Gricean Implicature Engine.

Implements:
1. Searle's 5 Fundamental Speech Act Categories (Assertive, Directive, Commissive, Expressive, Declarative).
2. Austin's distinction: Locutionary meaning, Illocutionary force, Perlocutionary effect.
3. Gricean Conversational Implicature: Detecting indirect requests, rhetorical questions, and conversational maxims.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import re


class SpeechActType(str, Enum):
    """Searle's 5 Fundamental Speech Act Classes."""

    ASSERTIVE = "assertive"      # Commits speaker to truth of proposition (informing, claiming, stating)
    DIRECTIVE = "directive"      # Attempts to get listener to do something (asking, requesting, commanding)
    COMMISSIVE = "commissive"    # Commits speaker to future action (promising, offering, agreeing)
    EXPRESSIVE = "expressive"    # Expresses psychological/emotional state (thanking, apologizing, greeting, venting)
    DECLARATIVE = "declarative"  # Brings about change in reality/state ("I surrender", "Reset chat", "Done")


class IllocutionaryForce(str, Enum):
    """Specific communicative functions within speech acts."""

    # Directives
    INQUIRY_FACTUAL = "inquiry_factual"            # Seeking objective information
    INQUIRY_EXPLANATORY = "inquiry_explanatory"    # Seeking conceptual understanding or pedagogy
    INQUIRY_OPINION = "inquiry_opinion"            # Asking for perspective or viewpoint
    REQUEST_ASSISTANCE = "request_assistance"      # Direct request for help
    INDIRECT_REQUEST = "indirect_request"          # Implicit request disguised as assertion or complaint
    ACTION_COMMAND = "action_command"              # "Do X"

    # Assertives
    STATEMENT_FACT = "statement_fact"              # Providing a proposition
    STATEMENT_OPINION = "statement_opinion"        # Subjective evaluation
    SELF_DISCLOSURE = "self_disclosure"            # Revealing personal state or background
    CORRECTION_REFUTATION = "correction_refutation"# Contesting a prior claim

    # Expressives
    GREETING = "greeting"                          # Social greeting
    CHECKIN = "checkin"                            # Social relationship inquiry ("How are you?")
    GRATITUDE = "gratitude"                        # Thanks
    EMOTIONAL_VENT = "emotional_vent"              # Venting stress, fatigue, or joy
    BANTER_HUMOR = "banter_humor"                  # Playful banter or tease

    # Commissives
    AGREEMENT = "agreement"                        # Confirming or accepting
    OFFER = "offer"                                # Proposing action

    # Declarative
    SESSION_COMMAND = "session_command"            # "Reset", "Replay", "Stop"


@dataclass
class PragmaticInterpretation:
    """Complete pragmatic breakdown of an utterance."""

    speech_act: SpeechActType
    illocutionary_force: IllocutionaryForce
    is_indirect: bool = False
    implied_request: str | None = None
    rhetorical: bool = False
    cooperative_expectation: str = ""
    politeness_level: float = 0.5   # 0.0 (blunt/rude) to 1.0 (highly deferential)
    dialogue_move: str = ""


class PragmaticsEngine:
    """Decodes illocutionary intent, conversational implicature, and speech acts."""

    def interpret(self, utterance: str, context_topic: str | None = None) -> PragmaticInterpretation:
        """Parse utterance into speech act and pragmatics."""
        clean = utterance.strip().lower()

        # 1. Declaratives / System level
        if clean in ["reset", "restart", "clear memory", "start over", "stop"]:
            return PragmaticInterpretation(
                speech_act=SpeechActType.DECLARATIVE,
                illocutionary_force=IllocutionaryForce.SESSION_COMMAND,
                cooperative_expectation="acknowledge_and_reset",
                dialogue_move="system_directive",
            )

        # 2. Expressives (Social, Affective, Banter)
        if any(clean.startswith(g) for g in ["hi", "hello", "hey", "good morning", "good evening", "greetings"]):
            if "how are you" in clean or "how was your day" in clean:
                return PragmaticInterpretation(
                    speech_act=SpeechActType.EXPRESSIVE,
                    illocutionary_force=IllocutionaryForce.CHECKIN,
                    cooperative_expectation="reciprocate_warmth_and_inquire",
                    dialogue_move="social_checkin",
                )
            return PragmaticInterpretation(
                speech_act=SpeechActType.EXPRESSIVE,
                illocutionary_force=IllocutionaryForce.GREETING,
                cooperative_expectation="warm_greeting_response",
                dialogue_move="social_greeting",
            )

        if any(w in clean for w in ["thank you", "thanks", "appreciate it", "grateful"]):
            return PragmaticInterpretation(
                speech_act=SpeechActType.EXPRESSIVE,
                illocutionary_force=IllocutionaryForce.GRATITUDE,
                cooperative_expectation="humble_acknowledgment",
                dialogue_move="gratitude_closure",
            )

        # Banter / Humor: e.g. "are you Skynet?", "are you going to take over the world?"
        if any(ph in clean for ph in ["skynet", "take over the world", "robot overlord", "terminate us", "are you alive"]):
            return PragmaticInterpretation(
                speech_act=SpeechActType.EXPRESSIVE,
                illocutionary_force=IllocutionaryForce.BANTER_HUMOR,
                is_indirect=True,
                rhetorical=True,
                cooperative_expectation="playful_banter_and_reassurance",
                dialogue_move="lighthearted_reassurance",
            )

        # 3. Indirect Requests (Gricean Implicatures)
        # "I don't understand X" -> Indirect request for pedagogical explanation of X
        struggle_match = re.search(r"(?:i don't understand|i don't get|i am struggling with|can't figure out|confused about)\s+([a-zA-Z0-9_\s]+)", clean)
        if struggle_match:
            concept = struggle_match.group(1).strip()
            return PragmaticInterpretation(
                speech_act=SpeechActType.DIRECTIVE,
                illocutionary_force=IllocutionaryForce.INDIRECT_REQUEST,
                is_indirect=True,
                implied_request=f"explain_{concept}",
                cooperative_expectation="provide_socratic_pedagogy",
                dialogue_move="request_tutoring",
            )

        # Physical indirect requests: "I'm freezing in here" / "it's too dark"
        if any(ph in clean for ph in ["it's cold", "it's freezing", "it's too dark", "can't see"]):
            return PragmaticInterpretation(
                speech_act=SpeechActType.DIRECTIVE,
                illocutionary_force=IllocutionaryForce.INDIRECT_REQUEST,
                is_indirect=True,
                implied_request="adjust_environment",
                cooperative_expectation="acknowledge_software_boundary_with_empathy",
                dialogue_move="physical_boundary_response",
            )

        # 4. Directives (Questions & Direct Requests)
        if clean.endswith("?") or any(clean.startswith(qw) for qw in ["what", "how", "why", "when", "where", "who", "which", "can you", "could you", "explain"]):
            # Check for rhetorical questions: e.g. "Who wouldn't want to learn?"
            if "who wouldn't" in clean or "isn't it obvious" in clean:
                return PragmaticInterpretation(
                    speech_act=SpeechActType.ASSERTIVE,
                    illocutionary_force=IllocutionaryForce.STATEMENT_OPINION,
                    rhetorical=True,
                    cooperative_expectation="acknowledge_shared_agreement",
                    dialogue_move="validate_rhetorical",
                )

            # Explanatory queries
            if any(w in clean for w in ["explain", "how does", "why does", "what is the difference", "break down"]):
                return PragmaticInterpretation(
                    speech_act=SpeechActType.DIRECTIVE,
                    illocutionary_force=IllocutionaryForce.INQUIRY_EXPLANATORY,
                    cooperative_expectation="structured_conceptual_explanation",
                    dialogue_move="pedagogical_explanation",
                )

            # Opinion queries
            if any(w in clean for w in ["what do you think", "do you believe", "your opinion", "is it better to"]):
                return PragmaticInterpretation(
                    speech_act=SpeechActType.DIRECTIVE,
                    illocutionary_force=IllocutionaryForce.INQUIRY_OPINION,
                    cooperative_expectation="balanced_reasoned_perspective",
                    dialogue_move="philosophical_dialogue",
                )

            # Factual / QA queries
            return PragmaticInterpretation(
                speech_act=SpeechActType.DIRECTIVE,
                illocutionary_force=IllocutionaryForce.INQUIRY_FACTUAL,
                cooperative_expectation="accurate_grounded_answer",
                dialogue_move="factual_inquiry",
            )

        # 5. Assertives (Refutations, Feedback, Self-Disclosures)
        if any(clean.startswith(neg) for neg in ["no,", "no ", "that's wrong", "incorrect", "actually,", "that is false"]):
            return PragmaticInterpretation(
                speech_act=SpeechActType.ASSERTIVE,
                illocutionary_force=IllocutionaryForce.CORRECTION_REFUTATION,
                cooperative_expectation="receptive_epistemic_revision",
                dialogue_move="handle_correction",
            )

        if any(w in clean for w in ["i feel", "i am", "i'm", "i started", "i work"]):
            return PragmaticInterpretation(
                speech_act=SpeechActType.ASSERTIVE,
                illocutionary_force=IllocutionaryForce.SELF_DISCLOSURE,
                cooperative_expectation="empathetic_validation_and_continuity",
                dialogue_move="incorporate_user_model",
            )

        # Default Assertive
        return PragmaticInterpretation(
            speech_act=SpeechActType.ASSERTIVE,
            illocutionary_force=IllocutionaryForce.STATEMENT_FACT,
            cooperative_expectation="conversational_continuation",
            dialogue_move="discourse_followup",
        )


global_pragmatics_engine = PragmaticsEngine()
