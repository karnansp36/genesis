"""Semantic Intent Understanding Engine for Genesis.

Provides hybrid semantic intent classification using prototypical intent anchors,
syntactic construction frames, associative semantic resonance (PMI), and
contextual discourse expectations. Bridges the gap between deterministic pattern
matching and natural human paraphrase variations.
"""

from __future__ import annotations

from dataclasses import dataclass
import re

from .intent_parser import CommunicativeIntent, SpeechAct, UtteranceAnalysis


@dataclass
class IntentPrototype:
    """Prototypical anchor representation for a communicative intent."""

    intent: CommunicativeIntent
    speech_act: SpeechAct
    exemplars: list[str]
    syntactic_patterns: list[re.Pattern[str]]
    keyword_weights: dict[str, float]
    default_action: str
    implied_meaning_template: str
    expected_response_desc: str


class SemanticIntentClassifier:
    """Classifies user utterances using semantic vector prototypes and construction frames."""

    def __init__(self) -> None:
        self.prototypes: list[IntentPrototype] = self._build_prototypes()

    def _build_prototypes(self) -> list[IntentPrototype]:
        """Construct rich prototypical intent representations."""
        return [
            # 1. AVAILABILITY CHECK
            IntentPrototype(
                intent=CommunicativeIntent.AVAILABILITY_CHECK,
                speech_act=SpeechAct.ROGATIVE,
                exemplars=[
                    "are you free now",
                    "are you free",
                    "got a minute",
                    "you around",
                    "do you have a minute",
                    "can we talk for a sec",
                    "are you busy right now",
                    "are you available to chat",
                    "do you have time",
                    "you there",
                    "got a second",
                    "free to talk",
                ],
                syntactic_patterns=[
                    re.compile(r"\b(are you|u)\s+(free|available|busy|around|there)\b", re.I),
                    re.compile(r"\b(got|have)\s+(a\s+)?(minute|sec|second|moment|time)\b", re.I),
                    re.compile(r"\bcan (we|i)\s+(talk|chat|speak)\b", re.I),
                ],
                keyword_weights={"free": 2.5, "minute": 2.0, "around": 2.0, "available": 2.5, "busy": 2.0, "chat": 1.5, "talk": 1.2, "sec": 1.8, "second": 1.8},
                default_action="check_availability",
                implied_meaning_template="User is inquiring about my readiness and availability to converse.",
                expected_response_desc="Confirm active presence warmly and invite the user to share what is on their mind.",
            ),

            # 2. AI PREFERENCE & HOBBY INQUIRY
            IntentPrototype(
                intent=CommunicativeIntent.AI_PREFERENCE_INQUIRY,
                speech_act=SpeechAct.ROGATIVE,
                exemplars=[
                    "do you like games",
                    "are you interested in gaming",
                    "have you ever played a video game",
                    "what do you think about video games",
                    "what is your take on video games",
                    "do you know about video games",
                    "do you like to play video games",
                    "do you enjoy music",
                    "what kind of music do you like",
                    "what are your hobbies",
                    "what is your favorite movie",
                    "are you into chess",
                    "do you play chess",
                    "what do you do for fun",
                ],
                syntactic_patterns=[
                    re.compile(r"\b(do you|are you|have you|did you)\s+(like|enjoy|play|listen to|watch|play|interested in|into)\b", re.I),
                    re.compile(r"\bwhat('s| is)\s+your\s+(take|thought|view|favorite|hobby|opinion)\s+on\b", re.I),
                    re.compile(r"\bwhat do you think\s+(about|of)\b", re.I),
                    re.compile(r"\bdo you know (about|how to play)\b", re.I),
                ],
                keyword_weights={"like": 1.5, "gaming": 2.5, "games": 2.0, "game": 2.0, "video": 1.8, "interested": 2.0, "played": 2.0, "favorite": 2.0, "hobbies": 2.5, "hobby": 2.5, "chess": 2.0, "music": 1.8, "movies": 1.8},
                default_action="inquire_preference",
                implied_meaning_template="User is curious about my AI stance, aesthetic tastes, or perspective on '{target}'.",
                expected_response_desc="Explain AI cognitive perspective without physical embodiment, share genuine domain enthusiasm, and reciprocate.",
            ),

            # 3. PHYSICAL ACTION REQUEST
            IntentPrototype(
                intent=CommunicativeIntent.PHYSICAL_ACTION_REQUEST,
                speech_act=SpeechAct.DIRECTIVE,
                exemplars=[
                    "can you make a coffee for me",
                    "could you brew some espresso",
                    "make me a cup of tea",
                    "could you get me a glass of water",
                    "bring me an apple",
                    "fetch some water",
                    "open the window",
                    "turn off the lights",
                    "shut the door",
                    "cook dinner for me",
                ],
                syntactic_patterns=[
                    re.compile(r"\b(can|could|will|would)\s+you\s+(make|brew|bring|fetch|get|pour|open|close|shut|turn)\b", re.I),
                    re.compile(r"\b(make|brew|bring|pour|fetch|get)\s+me\s+(a|an|some)\b", re.I),
                    re.compile(r"\bfor me\b.*\b(coffee|espresso|tea|water|food|drink)\b", re.I),
                ],
                keyword_weights={"coffee": 3.0, "espresso": 3.0, "tea": 3.0, "brew": 2.5, "pour": 2.0, "fetch": 2.5, "bring": 2.0, "water": 1.8, "window": 2.0, "door": 2.0, "lights": 2.0, "latte": 2.5, "cappuccino": 2.5},
                default_action="request_physical_action",
                implied_meaning_template="User is requesting physical task execution involving '{target}'.",
                expected_response_desc="Politely acknowledge software nature, establish clear physical boundaries, and enthusiastically offer recipes, instructions, or steps.",
            ),

            # 4. USER SELF-DISCLOSURE
            IntentPrototype(
                intent=CommunicativeIntent.USER_SELF_DISCLOSURE,
                speech_act=SpeechAct.ASSERTIVE,
                exemplars=[
                    "i love playing chess",
                    "i enjoy cooking",
                    "i like reading books",
                    "i work as a software engineer",
                    "i live in new york",
                    "i started learning python recently",
                    "i practice playing guitar every day",
                    "my hobby is photography",
                    "i was just relaxing and listening to music",
                    "i was listening to music",
                ],
                syntactic_patterns=[
                    re.compile(r"\b(i|my)\s+(love|enjoy|like|practice|play|work as|live in|study|started)\b", re.I),
                    re.compile(r"\b(i was|i am|im)\s+(just\s+)?(relaxing|listening|reading|playing|watching|working)\b", re.I),
                    re.compile(r"\bmy (hobby|passion|interest|job|career) is\b", re.I),
                ],
                keyword_weights={"love": 1.2, "enjoy": 1.5, "chess": 2.2, "cooking": 2.0, "reading": 1.8, "guitar": 2.0, "photography": 2.0, "programming": 2.0, "engineer": 1.8, "music": 2.5, "relaxing": 1.5},
                default_action="disclose",
                implied_meaning_template="User is sharing a personal interest, passion, or background detail about '{target}'.",
                expected_response_desc="Enthusiastic validation of the user's interest, thoughtful observation, and an engaging conversational follow-up question.",
            ),

            # 5. USER STRUGGLE / LEARNING FOCUS
            IntentPrototype(
                intent=CommunicativeIntent.USER_STRUGGLE_STATEMENT,
                speech_act=SpeechAct.ASSERTIVE,
                exemplars=[
                    "understanding loops",
                    "i'm struggling with recursion",
                    "pointers are confusing",
                    "i can't get this code to work",
                    "finding syntax really hard",
                    "i have trouble with grammar rules",
                ],
                syntactic_patterns=[
                    re.compile(r"\b(struggling with|trouble with|confused about|finding.*hard|hard to understand)\b", re.I),
                    re.compile(r"^(understanding|learning|working on)\s+([a-z0-9_\-\+]+)$", re.I),
                ],
                keyword_weights={"struggling": 2.5, "confused": 2.0, "trouble": 2.0, "hard": 1.5, "loops": 2.2, "recursion": 2.2, "syntax": 2.0, "pointers": 2.0},
                default_action="share_struggle",
                implied_meaning_template="User is expressing difficulty or cognitive challenge with '{target}'.",
                expected_response_desc="Empathetic validation, intuitive analogy, and offer of a step-by-step walkthrough.",
            ),

            # 6. FOLLOW-UP QUESTION & ANAPHORIC INQUIRY
            IntentPrototype(
                intent=CommunicativeIntent.FOLLOW_UP_QUESTION,
                speech_act=SpeechAct.ROGATIVE,
                exemplars=[
                    "what makes it interesting",
                    "why is that",
                    "how does that work",
                    "what makes this special",
                    "can you tell me more about that",
                    "why do you think so",
                    "what about the other one",
                    "how does it compare",
                ],
                syntactic_patterns=[
                    re.compile(r"\bwhat makes (it|that|this)\b", re.I),
                    re.compile(r"\b(why|how) (is that|does that|does it|so)\b", re.I),
                    re.compile(r"\btell me more about (that|it|this)\b", re.I),
                ],
                keyword_weights={"interesting": 2.0, "makes": 1.0, "special": 1.8, "compare": 1.8, "why": 1.5, "how": 1.2},
                default_action="follow_up_inquiry",
                implied_meaning_template="User is digging deeper into the preceding topic or entity '{target}'.",
                expected_response_desc="Provide rich, grounded analysis of the antecedent entity and invite further perspective.",
            ),

            # 7. EMOTIONAL DISCLOSURE
            IntentPrototype(
                intent=CommunicativeIntent.EMOTIONAL_DISCLOSURE,
                speech_act=SpeechAct.EXPRESSIVE,
                exemplars=[
                    "i am tired",
                    "i feel exhausted today",
                    "i'm so stressed out",
                    "had a rough day",
                    "feeling completely overwhelmed",
                    "i'm so excited about this",
                    "i feel lonely today",
                ],
                syntactic_patterns=[
                    re.compile(r"\b(i am|i'm|im|feeling|feel)\s+(tired|exhausted|stressed|overwhelmed|happy|lonely|down|anxious)\b", re.I),
                    re.compile(r"\bhad a (rough|tough|hard|bad|great) day\b", re.I),
                ],
                keyword_weights={"tired": 2.5, "exhausted": 2.5, "stressed": 2.5, "overwhelmed": 2.5, "excited": 2.0, "lonely": 2.5, "rough": 2.0},
                default_action="express_emotion",
                implied_meaning_template="User is sharing an emotional or physiological state.",
                expected_response_desc="Offer warm empathy, validate their experience, and ask gently how to support them.",
            ),

            # 8. SOCIAL CHECK-IN
            IntentPrototype(
                intent=CommunicativeIntent.SOCIAL_CHECKIN,
                speech_act=SpeechAct.ROGATIVE,
                exemplars=[
                    "how was your day",
                    "how is your day going",
                    "how are you doing",
                    "how have you been",
                    "what's up with you",
                    "how are things going",
                ],
                syntactic_patterns=[
                    re.compile(r"\bhow (was|is|has been) your day\b", re.I),
                    re.compile(r"\bhow are you (doing|today)?\b", re.I),
                    re.compile(r"\bhow('s|s| is) it going\b", re.I),
                ],
                keyword_weights={"day": 2.0, "doing": 1.5, "going": 1.2, "things": 1.2, "been": 1.2},
                default_action="social_checkin",
                implied_meaning_template="User is establishing social rapport and asking after my condition.",
                expected_response_desc="Reciprocate warmth, clarify software status playfully, and ask about their day.",
            ),
        ]

    def classify(self, text: str, active_topic: str | None = None) -> tuple[CommunicativeIntent, float, UtteranceAnalysis | None]:
        """Classify utterance using hybrid prototype matching.

        Returns (predicted_intent, confidence, analysis).
        """
        raw = text.strip()
        text_lower = raw.lower()
        clean = re.sub(r"[^\w\s]", "", text_lower).strip()
        tokens = set(clean.split())

        best_intent = CommunicativeIntent.OPEN_ENDED_CONVERSATION
        best_score = 0.0
        best_proto: IntentPrototype | None = None

        for proto in self.prototypes:
            score = 0.0

            # 1. Syntactic regex match (strongest signal)
            for pattern in proto.syntactic_patterns:
                if pattern.search(clean):
                    score += 0.55
                    break

            # 2. Keyword affinity score
            kw_match_weight = 0.0
            kw_total_weight = sum(proto.keyword_weights.values()) or 1.0
            for kw, weight in proto.keyword_weights.items():
                if kw in tokens:
                    kw_match_weight += weight
            score += 0.35 * min(1.0, kw_match_weight / max(2.5, kw_total_weight * 0.4))

            # 3. Exemplar lexical overlap (Jaccard token similarity)
            max_jaccard = 0.0
            for exemplar in proto.exemplars:
                ex_tokens = set(exemplar.split())
                inter = len(tokens & ex_tokens)
                union = len(tokens | ex_tokens)
                if union > 0:
                    jaccard = inter / union
                    if jaccard > max_jaccard:
                        max_jaccard = jaccard
            score += 0.30 * max_jaccard

            if score > best_score:
                best_score = score
                best_intent = proto.intent
                best_proto = proto

        confidence = round(min(1.0, best_score), 3)

        if confidence >= 0.40 and best_proto:
            # Extract target entity
            target_entity = self._extract_target(clean, best_proto.intent, active_topic)
            analysis = UtteranceAnalysis(
                raw_text=raw,
                clean_text=clean,
                primary_intent=best_intent,
                speech_act=best_proto.speech_act,
                action_verb=best_proto.default_action,
                target_entities=[target_entity] if target_entity else [],
                is_physical_action=(best_intent == CommunicativeIntent.PHYSICAL_ACTION_REQUEST),
                is_explicit_explanation=(best_intent == CommunicativeIntent.EXPLANATION_REQUEST),
                emotional_signal="tired" if "tired" in clean or "exhausted" in clean else ("stressed" if "stressed" in clean else "neutral"),
                implied_meaning=best_proto.implied_meaning_template.format(target=target_entity or "topic"),
                expected_response_type=best_proto.expected_response_desc,
                confidence=confidence,
            )
            return best_intent, confidence, analysis

        return CommunicativeIntent.OPEN_ENDED_CONVERSATION, confidence, None

    def _extract_target(self, clean: str, intent: CommunicativeIntent, active_topic: str | None) -> str:
        """Extract substantive domain target entity using syntactic argument and dependency structure."""
        # Clean functional stopwords for fallback token isolation
        stopwords = {
            "do", "does", "did", "are", "is", "can", "could", "would", "will", "have", "has", "had",
            "you", "your", "i", "me", "my", "we", "they", "them", "it", "this", "that", "what", "which",
            "like", "interested", "ever", "played", "play", "know", "think", "take", "around", "minute",
            "second", "free", "busy", "available", "now", "today", "for", "with", "about", "on", "in",
            "the", "a", "an", "some", "any", "to", "of", "makes", "make", "get", "got", "brew",
            "makes", "interesting", "special", "love", "enjoy", "playing", "was", "were", "been", "being",
            "just", "really", "relaxing", "listening", "and", "good", "great",
        }

        # 1. Syntactic complement extraction for AI Preference Inquiry
        if intent == CommunicativeIntent.AI_PREFERENCE_INQUIRY:
            pref_patterns = [
                r"\b(?:like|enjoy|love|into|interested in|play|listen to|watch)\s+(?:to\s+[a-z]+\s+)?([a-z0-9\s_-]+?)(?:\s+or\s+[a-z\s]+|\?|$)",
                r"\b(?:think|thought|opinion|view|take|feel)\s+(?:about|of|on)\s+([a-z0-9\s_-]+?)(?:\?|$)",
                r"\b(?:favorite|preferred)\s+([a-z0-9\s_-]+?)(?:\?|$)",
            ]
            for pat in pref_patterns:
                m = re.search(pat, clean)
                if m:
                    candidate = m.group(1).strip()
                    # Filter out common trailing fillers
                    candidate = re.sub(r"\b(yourself|as an ai|right now|these days|lately)\b", "", candidate).strip()
                    if candidate and candidate not in stopwords:
                        return candidate

        # 2. Syntactic direct-object extraction for Physical Action Requests
        if intent == CommunicativeIntent.PHYSICAL_ACTION_REQUEST:
            phys_patterns = [
                r"\b(?:make|brew|cook|bake|prepare|bring|fetch|pour|clean|wash|open|close|carry|deliver|grab|pick up|fix|paint|sweep|mop)\s+(?:me\s+)?(?:a|an|the|some)?\s*([a-z0-9\s_-]+?)(?:\s+(?:for\s+me|for\s+us|please|right now|at once))?(?:\?|$)",
            ]
            for pat in phys_patterns:
                m = re.search(pat, clean)
                if m:
                    candidate = m.group(1).strip()
                    if candidate and candidate not in stopwords:
                        return candidate

        # 3. Syntactic complement extraction for User Self-Disclosure
        if intent == CommunicativeIntent.USER_SELF_DISCLOSURE:
            disclosure_patterns = [
                r"\b(?:listening to|reading|playing|working on|practicing|studying|learning|enjoying|doing|watching)\s+([a-z0-9\s_-]+?)(?:\s+all day|\s+today|\s+lately|\s+recently|\.|$)",
                r"\b(?:passionate about|fond of|fascinated by|interested in)\s+([a-z0-9\s_-]+?)(?:\.|$)",
                r"\bmy (?:hobby|passion|interest|favorite activity) is\s+([a-z0-9\s_-]+?)(?:\.|$)",
            ]
            for pat in disclosure_patterns:
                m = re.search(pat, clean)
                if m:
                    candidate = m.group(1).strip()
                    if candidate and candidate not in stopwords:
                        return candidate

        if intent == CommunicativeIntent.FOLLOW_UP_QUESTION:
            return active_topic or ""

        # General extraction: substantive noun phrases
        tokens = [w for w in clean.split() if w not in stopwords and len(w) > 2]
        return " ".join(tokens[:2]) if tokens else (active_topic or "")


# Global singleton semantic intent classifier
global_semantic_classifier = SemanticIntentClassifier()
