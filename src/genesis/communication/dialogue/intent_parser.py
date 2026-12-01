"""Utterance Understanding and Communicative Intent Parser for Genesis.

Analyzes complete human utterances according to Speech Act Theory, Pragmatics,
and Conversational Discourse principles. Distinguishes social gestures, requests,
emotional disclosures, and conversational follow-ups from explicit concept explanations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import re


class SpeechAct(str, Enum):
    DIRECTIVE = "DIRECTIVE"        # Requests, commands, advice ("Can you make coffee?", "Help me")
    ROGATIVE = "ROGATIVE"          # Questions seeking information ("How was your day?", "What is loops?")
    EXPRESSIVE = "EXPRESSIVE"      # Emotions, apologies, social gestures ("I am tired", "Thanks", "Sorry")
    ASSERTIVE = "ASSERTIVE"        # Statements of fact or belief ("I am learning Python", "Coffee is great")
    COMMISSIVE = "COMMISSIVE"      # Promises, offers ("I will practice tomorrow")


class CommunicativeIntent(str, Enum):
    # Availability & Human-AI Rapport
    AVAILABILITY_CHECK = "AVAILABILITY_CHECK"             # "Are you free now?", "Are you available?", "You there?"
    AI_PREFERENCE_INQUIRY = "AI_PREFERENCE_INQUIRY"       # "Do you like to play video games?", "Do you like music?"
    AI_NATURE_INQUIRY = "AI_NATURE_INQUIRY"               # "Do you sleep?", "Do you eat?", "Where are you from?"

    # Action & Practical Requests
    PHYSICAL_ACTION_REQUEST = "PHYSICAL_ACTION_REQUEST"   # "Can you make a coffee for me?", "Open window"
    ASSISTANCE_REQUEST = "ASSISTANCE_REQUEST"             # "Can you help me with Python?", "Guide me"
    PRACTICE_REQUEST = "PRACTICE_REQUEST"                 # "Can we practice conversation?", "Quiz me"

    # Social & Rapport
    SOCIAL_CHECKIN = "SOCIAL_CHECKIN"                     # "How was your day?", "How are you doing?", "What's up?"
    SOCIAL_GREETING = "SOCIAL_GREETING"                   # "Hello", "Hi there", "Good morning"
    FAREWELL = "FAREWELL"                                 # "Goodbye", "See you later", "Bye"
    GRATITUDE = "GRATITUDE"                               # "Thank you", "Thanks for helping"

    # Emotional & Self-Disclosure
    EMOTIONAL_DISCLOSURE = "EMOTIONAL_DISCLOSURE"         # "I am tired", "I feel stressed", "I'm so excited"
    USER_SELF_DISCLOSURE = "USER_SELF_DISCLOSURE"         # "I am learning Python", "I started recently"
    USER_STRUGGLE_STATEMENT = "USER_STRUGGLE_STATEMENT"   # "Understanding loops", "I struggle with syntax"

    # Informational & Explanatory Questions
    EXPLANATION_REQUEST = "EXPLANATION_REQUEST"           # "Can you explain Python loops?", "Explain entropy"
    CAPABILITY_QUERY = "CAPABILITY_QUERY"                 # "Can you speak English?", "What can you do?"
    SYSTEM_IDENTITY_QUERY = "SYSTEM_IDENTITY_QUERY"       # "Who are you?", "What is your purpose?"
    OPINION_QUERY = "OPINION_QUERY"                       # "What do you think about AI?", "Is Python good?"
    INFORMATION_QUERY = "INFORMATION_QUERY"               # "What is communication?", "Tell me about Tokyo"

    # Conversational Discourse & Flow
    FOLLOW_UP_QUESTION = "FOLLOW_UP_QUESTION"             # "Why is that?", "What about loops?", "How so?"
    CONFIRMATION_AGREEMENT = "CONFIRMATION_AGREEMENT"     # "Yes, exactly", "I agree", "That makes sense"
    DISAGREEMENT_CORRECTION = "DISAGREEMENT_CORRECTION"   # "No, that's wrong", "Actually it's different"
    CLARIFICATION_REQUEST = "CLARIFICATION_REQUEST"       # "What do you mean?", "Could you rephrase?"
    TOPIC_SHIFT = "TOPIC_SHIFT"                           # "Anyway, tell me about space", "On another note..."
    OPEN_ENDED_CONVERSATION = "OPEN_ENDED_CONVERSATION"   # General dialogue continuation


@dataclass
class UtteranceAnalysis:
    """Rich semantic and pragmatic interpretation of a user utterance."""

    raw_text: str
    clean_text: str
    primary_intent: CommunicativeIntent
    speech_act: SpeechAct
    action_verb: str = ""
    target_entities: list[str] = field(default_factory=list)
    is_physical_action: bool = False
    is_explicit_explanation: bool = False
    emotional_signal: str = "neutral"
    implied_meaning: str = ""
    expected_response_type: str = ""
    confidence: float = 0.95


class IntentParser:
    """Deterministic, high-accuracy conversational intent and speech-act parser."""

    # Physical actions an AI software cannot physically perform
    PHYSICAL_VERBS = {
        "make", "brew", "cook", "prepare", "bring", "pour", "clean", "wash",
        "open", "close", "turn", "carry", "deliver", "fetch", "drive", "grab", "cut",
    }
    PHYSICAL_OBJECTS = {
        "coffee", "espresso", "latte", "cappuccino", "tea", "food", "dinner", "lunch", "breakfast", "drink", "water",
        "door", "window", "light", "car", "dishes", "clothes", "room",
    }

    # Social check-in cues
    CHECKIN_PATTERNS = [
        "how was your day", "how is your day", "how has your day been",
        "how are you", "how are you doing", "how r u", "how you doing",
        "hows it going", "how is it going", "how are things",
        "whats up", "what's up", "what are you doing", "what are you up to",
        "how do you feel", "how are you feeling",
    ]

    # Emotional state cues
    EMOTION_PATTERNS = {
        "tired": ["tired", "exhausted", "sleepy", "drained", "worn out", "fatigued"],
        "stressed": ["stressed", "overwhelmed", "anxious", "nervous", "worried"],
        "happy": ["happy", "excited", "thrilled", "great", "wonderful", "delighted"],
        "frustrated": ["frustrated", "annoyed", "upset", "angry", "stuck"],
        "sad": ["sad", "down", "unhappy", "depressed", "blue"],
    }

    # Explanation trigger cues (MUST be explicit requests to explain/teach)
    EXPLANATION_TRIGGERS = [
        "explain", "can you explain", "could you explain", "teach me about",
        "how does", "what does", "define", "what is the meaning of",
        "what is the definition of", "help me understand", "walk me through",
        "tell me about", "what would happen if", "what happens if", "what would happen", "what happens",
    ]

    def parse(self, text: str, context_topic: str | None = None, last_intent: str | None = None) -> UtteranceAnalysis:
        """Analyze complete communicative intent from surface utterance and discourse state."""
        raw = text.strip()
        text_lower = raw.lower()
        clean = re.sub(r"[^\w\s]", "", text_lower).strip()

        # 1. Social Check-ins ("How was your day?", "How are you doing?")
        for p in self.CHECKIN_PATTERNS:
            if p in clean:
                return UtteranceAnalysis(
                    raw_text=raw,
                    clean_text=clean,
                    primary_intent=CommunicativeIntent.SOCIAL_CHECKIN,
                    speech_act=SpeechAct.ROGATIVE,
                    action_verb="social_inquiry",
                    target_entities=["day" if "day" in clean else "wellbeing"],
                    is_physical_action=False,
                    is_explicit_explanation=False,
                    implied_meaning="The speaker is establishing friendly rapport and asking about my state.",
                    expected_response_type="Reciprocate social warmth, acknowledge AI nature gently, ask about their day.",
                )

        # 2. Greetings ("Hello", "Hi", "Good morning")
        greeting_words = {"hello", "hi", "hey", "greetings", "good morning", "good afternoon", "good evening"}
        if clean in greeting_words or any(clean.startswith(g + " ") for g in greeting_words):
            return UtteranceAnalysis(
                raw_text=raw,
                clean_text=clean,
                primary_intent=CommunicativeIntent.SOCIAL_GREETING,
                speech_act=SpeechAct.EXPRESSIVE,
                action_verb="greet",
                target_entities=[],
                is_physical_action=False,
                is_explicit_explanation=False,
                implied_meaning="Opening a conversational interaction.",
                expected_response_type="Friendly greeting acknowledging the user and inviting conversation.",
            )

        # 2b. System Identity & Self-Introduction ("Who are you?", "Tell me about yourself")
        identity_patterns = [
            "who are you", "what are you", "what is your name", "whats your name",
            "tell me about yourself", "who made you", "what do you do",
            "introduce yourself", "can you introduce yourself",
        ]
        if any(p in clean for p in identity_patterns):
            return UtteranceAnalysis(
                raw_text=raw,
                clean_text=clean,
                primary_intent=CommunicativeIntent.SYSTEM_IDENTITY_QUERY,
                speech_act=SpeechAct.ROGATIVE,
                action_verb="identify",
                is_physical_action=False,
                is_explicit_explanation=False,
                expected_response_type="Friendly introduction as AURA/Genesis, highlighting autonomous learning and memory.",
            )

        # 3. Farewells ("Goodbye", "Bye", "See you")
        farewell_words = {
            "bye", "goodbye", "see you", "see ya", "farewell", "have a good day",
            "have a nice day", "talk to you later", "catch you later",
        }
        if any(w in clean for w in farewell_words):
            return UtteranceAnalysis(
                raw_text=raw,
                clean_text=clean,
                primary_intent=CommunicativeIntent.FAREWELL,
                speech_act=SpeechAct.EXPRESSIVE,
                action_verb="farewell",
                is_physical_action=False,
                is_explicit_explanation=False,
                expected_response_type="Polite and warm conversational closing.",
            )

        # 4. Gratitude ("Thank you", "Thanks")
        if any(w in clean for w in ["thank you", "thanks", "appreciate it", "grateful"]):
            return UtteranceAnalysis(
                raw_text=raw,
                clean_text=clean,
                primary_intent=CommunicativeIntent.GRATITUDE,
                speech_act=SpeechAct.EXPRESSIVE,
                action_verb="thank",
                is_physical_action=False,
                is_explicit_explanation=False,
                expected_response_type="Gracious acknowledgment and readiness for further assistance.",
            )

        # 4b. Availability & Presence Check ("Are you free now?", "Are you available?", "You there?")
        availability_triggers = [
            "are you free", "are you available", "are you busy",
            "are you there", "are you around", "can you chat", "can we chat", "can you talk right now",
            "are you awake", "you there", "can you talk", "got a minute", "you around", "got a sec",
            "got a second", "do you have a minute", "free to talk",
        ]
        if any(t in clean for t in availability_triggers):
            return UtteranceAnalysis(
                raw_text=raw,
                clean_text=clean,
                primary_intent=CommunicativeIntent.AVAILABILITY_CHECK,
                speech_act=SpeechAct.ROGATIVE,
                action_verb="check_availability",
                target_entities=["availability"],
                is_physical_action=False,
                is_explicit_explanation=False,
                implied_meaning="User is checking if I am available and ready to converse.",
                expected_response_type="Confirm active presence with enthusiasm and invite the user to talk.",
            )

        # 4c. AI Preferences & Hobbies ("Do you like to play video games?", "Do you like music?", "Do you play games?")
        preference_triggers = [
            "do you like", "do you play", "do you enjoy", "do you listen", "do you watch",
            "what is your favorite", "whats your favorite", "what are your hobbies",
            "do you have hobbies", "what do you do for fun", "what do you like",
            "are you interested in", "have you played", "have you ever played",
            "what do you think about", "what is your take on", "do you know about",
            "what are your thoughts on",
        ]
        if any(clean.startswith(t) or f" {t} " in f" {clean} " for t in preference_triggers):
            substantive = clean
            for t in preference_triggers:
                if t in substantive:
                    substantive = substantive.split(t, 1)[1].strip()
                    break
            substantive = re.sub(r"^(to|play|listen to|watch|eat|read|drink|the|a|an)\s+", "", substantive).strip()
            topic_ent = substantive or "activities"
            return UtteranceAnalysis(
                raw_text=raw,
                clean_text=clean,
                primary_intent=CommunicativeIntent.AI_PREFERENCE_INQUIRY,
                speech_act=SpeechAct.ROGATIVE,
                action_verb="inquire_preference",
                target_entities=[topic_ent],
                is_physical_action=False,
                is_explicit_explanation=False,
                implied_meaning=f"User is asking whether I enjoy or engage in '{topic_ent}'.",
                expected_response_type=f"Clarify AI software nature regarding '{topic_ent}', share knowledge/enthusiasm, and ask human their favorites.",
            )

        # 4d. AI Nature & Embodiment Inquiries ("Do you sleep?", "Do you eat?", "Where do you live?")
        nature_triggers = [
            "do you sleep", "do you eat", "where do you live", "where are you from",
            "are you real", "are you human", "are you a human", "are you a robot",
            "do you have feelings", "do you have a family", "how old are you",
            "when were you born", "what do you look like",
        ]
        if any(t in clean for t in nature_triggers):
            return UtteranceAnalysis(
                raw_text=raw,
                clean_text=clean,
                primary_intent=CommunicativeIntent.AI_NATURE_INQUIRY,
                speech_act=SpeechAct.ROGATIVE,
                action_verb="inquire_nature",
                target_entities=[t.split()[-1] for t in nature_triggers if t in clean][:1],
                is_physical_action=False,
                is_explicit_explanation=False,
                implied_meaning="User is curious about my AI nature, existence, or physical attributes.",
                expected_response_type="Honest, friendly explanation of software existence without hallucinating human physical traits.",
            )

        # 5. Physical Action Requests ("Can you make a coffee for me?", "Bake bread", "Open the door")
        words = clean.split()
        has_physical_verb = any(v in words for v in self.PHYSICAL_VERBS)
        phys_match = re.search(
            r"\b(?:make|brew|cook|bake|prepare|bring|fetch|pour|clean|wash|open|close|carry|deliver|grab|pick up|fix|paint|sweep|mop)\s+(?:me\s+)?(?:a|an|the|some)?\s*([a-z0-9\s_-]+?)(?:\s+(?:for\s+me|for\s+us|please|right now))?(?:\?|$)",
            clean,
        )
        extracted_obj = phys_match.group(1).strip() if phys_match else ""
        has_physical_obj = bool(extracted_obj) or any(o in words for o in self.PHYSICAL_OBJECTS)
        is_request_form = (
            clean.startswith(("can you", "could you", "will you", "would you", "please", "make me", "make a", "prepare a", "cook", "bake", "bring"))
            or ("for me" in clean and has_physical_verb)
        )

        if (has_physical_verb and has_physical_obj) or (is_request_form and (has_physical_verb or has_physical_obj)):
            detected_verb = [v for v in self.PHYSICAL_VERBS if v in words]
            verb_act = detected_verb[0] if detected_verb else "prepare"
            target_obj = extracted_obj or ([o for o in self.PHYSICAL_OBJECTS if o in words] or ["item"])[0]

            return UtteranceAnalysis(
                raw_text=raw,
                clean_text=clean,
                primary_intent=CommunicativeIntent.PHYSICAL_ACTION_REQUEST,
                speech_act=SpeechAct.DIRECTIVE,
                action_verb=verb_act,
                target_entities=[target_obj],
                is_physical_action=True,
                is_explicit_explanation=False,
                implied_meaning=f"User is requesting to physically {verb_act} {target_obj}.",
                expected_response_type=(
                    f"Explain AI limitation politely (no physical body/hands to make {target_obj}), "
                    f"but warmly offer intellectual recipe guidance, brewing tips, or assistance."
                ),
            )

        # 6. Emotional Disclosures ("I am tired", "I feel stressed", "I'm so happy")
        for emo_type, triggers in self.EMOTION_PATTERNS.items():
            if any(t in clean for t in triggers) and any(p in clean for p in ["i am", "im", "i feel", "feeling", "been"]):
                return UtteranceAnalysis(
                    raw_text=raw,
                    clean_text=clean,
                    primary_intent=CommunicativeIntent.EMOTIONAL_DISCLOSURE,
                    speech_act=SpeechAct.EXPRESSIVE,
                    action_verb="express_emotion",
                    target_entities=[emo_type],
                    emotional_signal=emo_type,
                    is_physical_action=False,
                    is_explicit_explanation=False,
                    implied_meaning=f"User is sharing that they feel {emo_type} and seeks empathetic acknowledgment.",
                    expected_response_type="Empathetic validation, comfort, and an open supportive inquiry.",
                )

        # 7. Disagreement or User Correction ("No, that's wrong", "Actually it's...")
        if clean.startswith(("no ", "nope", "that is wrong", "thats wrong", "not what i meant", "actually ")):
            return UtteranceAnalysis(
                raw_text=raw,
                clean_text=clean,
                primary_intent=CommunicativeIntent.DISAGREEMENT_CORRECTION,
                speech_act=SpeechAct.ASSERTIVE,
                action_verb="correct",
                is_physical_action=False,
                is_explicit_explanation=False,
                implied_meaning="User is clarifying or correcting an earlier statement.",
                expected_response_type="Acknowledge correction graciously, update understanding, and re-engage.",
            )

        # 8. Confirmation / Agreement ("Yes", "Yes please", "Sure", "I agree", "Please do")
        confirmation_phrases = {
            "yes", "yeah", "yep", "sure", "exactly", "i agree", "that makes sense",
            "definitely", "right", "of course", "please do", "yes please", "id love to",
            "i would love to", "sounds good", "great", "ok", "okay",
        }
        if clean in confirmation_phrases or clean.startswith(("yes ", "yeah ", "sure ", "please ")):
            if len(clean.split()) > 3 and any(w in clean for w in ["had", "have", "deadline", "deadlines", "project", "projects", "work", "busy", "exhausted", "tired", "stressed", "week"]):
                pass  # Fall through to conversational elaboration or emotional follow-up
            else:
                return UtteranceAnalysis(
                    raw_text=raw,
                    clean_text=clean,
                    primary_intent=CommunicativeIntent.CONFIRMATION_AGREEMENT,
                    speech_act=SpeechAct.ASSERTIVE,
                    action_verb="agree",
                    is_physical_action=False,
                    is_explicit_explanation=False,
                    implied_meaning="User agrees with Genesis or accepts an offer.",
                    expected_response_type="Reinforce shared understanding and proceed to next step.",
                )

        # 9. Explicit Concept Explanation Request ("Can you explain Python loops?", "Explain entropy")
        is_expl_query = any(clean.startswith(t) or f" {t} " in f" {clean} " for t in self.EXPLANATION_TRIGGERS)
        if is_expl_query:
            # Extract target concept
            subj = clean
            for t in self.EXPLANATION_TRIGGERS:
                if t in subj:
                    parts = subj.split(t, 1)
                    if len(parts) > 1 and parts[1].strip():
                        subj = parts[1].strip()
                        break
            subj = re.sub(r"^(about|to me|for me|the concept of|what|is|are|a|an)\s+", "", subj).strip()
            return UtteranceAnalysis(
                raw_text=raw,
                clean_text=clean,
                primary_intent=CommunicativeIntent.EXPLANATION_REQUEST,
                speech_act=SpeechAct.ROGATIVE,
                action_verb="explain",
                target_entities=[subj] if subj else ["concept"],
                is_physical_action=False,
                is_explicit_explanation=True,
                implied_meaning=f"User wants an intuitive, structured conceptual explanation of '{subj}'.",
                expected_response_type="Intuitive overview, concrete example, and an offer for deeper walkthrough.",
            )

        # 10. User Struggle / Follow-up Turn (e.g., User: "Understanding loops", when context was Python)
        if any(clean.startswith(p) for p in ["understanding ", "struggling with ", "learning ", "working on "]):
            if context_topic and last_intent in [CommunicativeIntent.USER_SELF_DISCLOSURE, CommunicativeIntent.SOCIAL_CHECKIN]:
                return UtteranceAnalysis(
                    raw_text=raw,
                    clean_text=clean,
                    primary_intent=CommunicativeIntent.USER_STRUGGLE_STATEMENT,
                    speech_act=SpeechAct.ASSERTIVE,
                    action_verb="share_focus",
                    target_entities=[clean.replace("understanding", "").strip() or context_topic],
                    is_physical_action=False,
                    is_explicit_explanation=False,
                    implied_meaning=f"User is answering a previous inquiry about what they are focusing on ({clean}).",
                    expected_response_type="Empathetic validation of the challenge, intuitive tip, and offer to practice.",
                )

        # 11. User Self-Disclosure ("I am learning Python", "I was studying biology", "I've been coding", "I work as an engineer")
        self_disc_match = re.search(
            r"^(?:well\s+)?(?:i\s+am|i'm|im|i\s+have\s+been|i've\s+been|i\s+was|i\s+spend|i\s+spent|i\s+work|i\s+live|i\s+started|i\s+recently|i\s+usually|i\s+love\s+to|i\s+like\s+to|i\s+enjoy|i\s+built|i\s+created)\s+(?:just\s+|really\s+|also\s+)?([a-z0-9_\-\s]+)",
            clean,
        )
        if self_disc_match:
            rest = self_disc_match.group(1).strip()
            stop_words = {
                "a", "an", "the", "as", "in", "at", "on", "with", "to", "for", "of", "about",
                "some", "my", "recently", "currently", "just", "really", "very", "and", "or",
                "also", "then", "been", "was", "were", "am", "is", "are", "doing", "having",
            }
            entities = [w for w in re.findall(r"[a-z0-9_\-]+", rest) if w not in stop_words and len(w) > 2]
            return UtteranceAnalysis(
                raw_text=raw,
                clean_text=clean,
                primary_intent=CommunicativeIntent.USER_SELF_DISCLOSURE,
                speech_act=SpeechAct.ASSERTIVE,
                action_verb="disclose",
                target_entities=entities[:4],
                is_physical_action=False,
                is_explicit_explanation=False,
                implied_meaning=f"User is sharing personal activity, background, or focus ({clean}).",
                expected_response_type="Enthusiastic validation, relevant conversational follow-up, and shared rapport.",
            )

        # 12. Clarification / Repair ("What do you mean?", "I don't get it")
        if any(p in clean for p in ["what do you mean", "dont understand", "dont get it", "could you clarify", "can you clarify"]):
            return UtteranceAnalysis(
                raw_text=raw,
                clean_text=clean,
                primary_intent=CommunicativeIntent.CLARIFICATION_REQUEST,
                speech_act=SpeechAct.ROGATIVE,
                action_verb="clarify",
                is_physical_action=False,
                is_explicit_explanation=False,
                expected_response_type="Rephrase simply using an intuitive everyday analogy.",
            )

        # 13. System Identity / Capability Queries ("Who are you?", "Can you speak English?")
        if any(p in clean for p in ["who are you", "what are you", "your name", "tell me about yourself"]):
            return UtteranceAnalysis(
                raw_text=raw,
                clean_text=clean,
                primary_intent=CommunicativeIntent.SYSTEM_IDENTITY_QUERY,
                speech_act=SpeechAct.ROGATIVE,
                action_verb="identify",
                is_physical_action=False,
                is_explicit_explanation=False,
                expected_response_type="Friendly introduction as AURA/Genesis, highlighting autonomous learning.",
            )

        if any(p in clean for p in ["can you speak", "do you know english", "can we talk", "do you understand", "what language do you", "what language do you use"]):
            return UtteranceAnalysis(
                raw_text=raw,
                clean_text=clean,
                primary_intent=CommunicativeIntent.CAPABILITY_QUERY,
                speech_act=SpeechAct.ROGATIVE,
                action_verb="verify_capability",
                target_entities=["english"],
                is_physical_action=False,
                is_explicit_explanation=False,
                expected_response_type="Confident affirmation of conversational capabilities with an invitation to chat.",
            )

        # 14. Hybrid Semantic Intent Understanding Fallback
        # If deterministic pattern matching didn't catch an explicit rule, consult the
        # semantic prototype classifier to understand paraphrases, intent variations, and implicit cues.
        try:
            from .semantic_intent import global_semantic_classifier
            intent, conf, semantic_analysis = global_semantic_classifier.classify(raw, active_topic=context_topic)
            if semantic_analysis is not None and conf >= 0.40:
                return semantic_analysis
        except Exception:
            pass

        # 15. Default Conversational Open Question / Dialogue Turn
        non_content_words = {
            "is", "are", "do", "does", "did", "can", "could", "would", "will", "the", "a", "an",
            "to", "of", "in", "on", "at", "for", "with", "by", "from", "about", "like",
            "free", "play", "know", "have", "has", "had", "want", "need", "get", "got",
            "now", "here", "there", "then", "just", "very", "too", "also", "your", "my",
            "you", "i", "me", "we", "us", "they", "them", "he", "she", "it", "this", "that",
            "what", "who", "why", "how", "when", "where", "which", "some", "any", "much", "many",
            "point", "thing", "things", "talk", "tell", "speak", "ask", "say", "said",
            "love", "playing", "interested", "ever", "take", "think", "around", "minute",
            "second", "sec", "makes", "make", "special", "item", "good", "great", "busy",
            "enjoy", "favorite", "doing", "going", "well",
            "was", "were", "been", "am", "being", "having",
            "advantage", "advantages", "disadvantage", "disadvantages", "pros", "cons",
            "benefit", "benefits", "feature", "features", "aspect", "aspects",
            "difference", "differences", "example", "examples", "detail", "details",
            "relaxing", "listening", "chilling", "hanging", "anyway", "note", "another",
            "happen", "happens", "happened", "mean", "means", "would",
        }
        substantive_tokens = [w for w in clean.split() if len(w) > 2 and w not in non_content_words]
        return UtteranceAnalysis(
            raw_text=raw,
            clean_text=clean,
            primary_intent=CommunicativeIntent.OPEN_ENDED_CONVERSATION,
            speech_act=SpeechAct.ROGATIVE if raw.endswith("?") else SpeechAct.ASSERTIVE,
            action_verb="converse",
            target_entities=substantive_tokens[:3],
            is_physical_action=False,
            is_explicit_explanation=False,
            expected_response_type="Context-aware natural dialogue response maintaining conversational flow.",
        )


# Global singleton intent parser
global_intent_parser = IntentParser()
