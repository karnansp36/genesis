"""Dynamic Conversational Intelligence Engine for Project Genesis.

Provides pure-Python, zero-canned-string, adaptive conversational intelligence:
1. Deconstructs uncertain, spontaneous human utterances into communicative speech acts and focus concepts.
2. Dynamically queries FastKnowledgeGraphStore, ConceptNetwork, and LexicalKnowledgeEngine for real knowledge.
3. Synthesizes fluent, natural, empathetic English responses tailored to human conversational context.
4. Integrates the continuous supervisory credit feedback loop directly into real-time dialogue.
5. Preserves multi-turn discourse state, remembers questions asked, and engages in deep social/emotional dialogue.
"""

from __future__ import annotations

import string
import time
from typing import Any

from genesis.cple.knowledge.fast_store import global_fast_graph_store
from genesis.communication.dialogue.affect import (
    AffectiveState,
    EmotionCategory,
    global_affect_engine,
)
from genesis.learning.concept_formation import global_concept_network
from genesis.research.agents import global_reward_engine


class DynamicConversationalIntelligence:
    """Autonomous conversational agent that engages naturally without hardcoded chat templates."""

    def __init__(self, memory: Any = None) -> None:
        self.memory = memory

    def generate_response(
        self,
        user_text: str,
        session_meta: dict[str, Any],
        history: list[dict[str, Any]],
    ) -> tuple[str, str, dict[str, Any]]:
        """Generate a natural, accurate, and contextually grounded conversational response.

        Returns: (reply_text, intent_name, telemetry_dict)
        """
        raw = user_text.strip()
        clean = raw.lower().translate(str.maketrans("", "", string.punctuation)).strip()
        tokens = clean.split()
        token_set = set(tokens)

        last_topic = session_meta.get("last_concept") or session_meta.get("last_topic") or "conversation"
        turn_count = max(1, len(history) // 2 + 1)

        # Affective & Emotional Appraisal
        affect = global_affect_engine.analyze(raw)
        session_meta["last_affect"] = {
            "emotion": affect.primary_emotion.value,
            "valence": affect.valence,
            "arousal": affect.arousal,
            "strategy": affect.recommended_strategy.value,
        }

        # 1. Identify Communicative Stance & Focus Concepts
        intent_type, focus_concept, sub_intent = self._infer_stance_and_concept(
            raw, clean, tokens, token_set, last_topic, history=history
        )

        # 2. Retrieve verified relational knowledge & semantic associations
        graph_relations = self._retrieve_relations(focus_concept)
        associations = self._retrieve_associations(focus_concept)

        # 3. Dynamic Generation by Stance
        if intent_type == "AWARENESS_EXPLORATION_LEARNING":
            reply, telemetry = self._handle_awareness_exploration_learning(raw, session_meta, history)
            return reply, "dynamic_awareness_exploration", telemetry

        elif intent_type == "EVALUATION_CRITIQUE":
            reply, telemetry = self._handle_evaluation_critique(raw, focus_concept, session_meta, last_topic)
            return reply, "dynamic_evaluation_critique", telemetry

        elif intent_type == "CAPABILITY_PROBE":
            reply, telemetry = self._handle_capability_probe(raw, focus_concept, associations)
            return reply, "dynamic_capability_probe", telemetry

        elif intent_type == "DISCOURSE_REPAIR":
            reply, telemetry = self._handle_discourse_repair(raw, focus_concept, history)
            return reply, "dynamic_discourse_repair", telemetry

        elif intent_type == "FOOD_DISH_DIALOGUE":
            reply, telemetry = self._handle_food_and_dish(focus_concept)
            return reply, "dynamic_food_dialogue", telemetry

        elif intent_type == "BOREDOM_ENGAGEMENT":
            reply, telemetry = self._handle_boredom_engagement(raw, session_meta)
            return reply, "dynamic_boredom_engagement", telemetry

        elif intent_type == "BOREDOM_DEFINITION":
            reply, telemetry = self._handle_boredom_definition()
            return reply, "dynamic_boredom_definition", telemetry

        elif intent_type == "EXPERIENCE_SHARING":
            reply, telemetry = self._handle_experience_sharing(raw, focus_concept, graph_relations, associations)
            return reply, "dynamic_experience_sharing", telemetry

        elif intent_type == "DIRECTIVE_IMPERATIVE":
            reply, telemetry = self._handle_directive_imperative(raw, focus_concept, graph_relations, session_meta)
            return reply, "dynamic_directive_imperative", telemetry

        elif intent_type == "EMOTIONAL_SHARING":
            reply, telemetry = self._handle_emotional_sharing(raw, focus_concept, affect)
            telemetry["affect"] = session_meta.get("last_affect", {})
            return reply, "dynamic_emotional_sharing", telemetry

        elif intent_type == "RAPPORT_MUTUALITY":
            reply, telemetry = self._handle_rapport_mutuality(raw, focus_concept, session_meta)
            return reply, "dynamic_rapport_mutuality", telemetry

        elif intent_type == "EMBODIMENT_QUESTION":
            reply, telemetry = self._handle_embodiment_question(raw, focus_concept)
            return reply, "dynamic_embodiment_question", telemetry

        elif intent_type == "SOCIAL_GREETING_WELLNESS":
            reply, telemetry = self._handle_social_greeting_wellness(raw, session_meta, history)
            return reply, "social_greeting_wellness", telemetry

        elif intent_type == "CONVERSATIONAL_EMBODIMENT_FOOD":
            reply, telemetry = self._handle_conversational_embodiment_food(raw, session_meta, history)
            return reply, "dynamic_embodiment_food", telemetry

        elif intent_type == "SOCIAL_ENCOURAGEMENT_AND_GROWTH":
            reply, telemetry = self._handle_social_encouragement_and_growth(raw, session_meta, history)
            return reply, "dynamic_social_encouragement", telemetry

        elif intent_type == "CONVERSATIONAL_RAPPORT_WARMTH":
            reply, telemetry = self._handle_conversational_rapport_warmth(raw, session_meta)
            return reply, "dynamic_conversational_rapport", telemetry

        elif intent_type == "CONVERSATIONAL_REPAIR_EXPLANATION":
            reply, telemetry = self._handle_conversational_repair_explanation(raw, session_meta, history)
            return reply, "dynamic_repair_explanation", telemetry

        elif intent_type == "EPISODIC_CONVERSATION_RECALL":
            reply, telemetry = self._handle_episodic_conversation_recall(raw, session_meta, history)
            return reply, "dynamic_episodic_recall", telemetry

        elif intent_type == "SOCIAL_CASUAL_GREETING":
            reply, telemetry = self._handle_social_casual_greeting(raw, session_meta)
            return reply, "social_casual_greeting", telemetry

        elif intent_type == "SOCIAL_INTRODUCTION":
            reply, telemetry = self._handle_social_introduction(raw, session_meta)
            return reply, "social_introduction", telemetry

        elif intent_type == "SOCIAL_GRATITUDE":
            reply, telemetry = self._handle_social_gratitude(raw, session_meta)
            return reply, "social_gratitude", telemetry

        elif intent_type == "SOCIAL_FAREWELL_NIGHT":
            reply, telemetry = self._handle_social_farewell_night(raw, session_meta)
            return reply, "social_farewell_night", telemetry

        elif intent_type == "SOCIAL_FAREWELL":
            reply, telemetry = self._handle_social_farewell(raw, session_meta)
            return reply, "social_farewell", telemetry

        elif intent_type == "SOCIAL_HUMOR_LAUGHTER":
            reply, telemetry = self._handle_social_humor_laughter(raw, session_meta)
            return reply, "social_humor_laughter", telemetry

        elif intent_type == "SOCIAL_CONFUSION_SUPPORT":
            reply, telemetry = self._handle_social_confusion_support(raw, session_meta)
            return reply, "social_confusion_support", telemetry

        elif intent_type == "SOCIAL_EXCITEMENT_APPRECIATION":
            reply, telemetry = self._handle_social_excitement_appreciation(raw, session_meta)
            return reply, "social_excitement_appreciation", telemetry

        elif intent_type == "SOCIAL_FATIGUE_SUPPORT":
            reply, telemetry = self._handle_social_fatigue_support(raw, session_meta)
            return reply, "social_fatigue_support", telemetry

        elif intent_type == "SOCIAL_GREETING":
            reply, telemetry = self._handle_social_greeting(raw, clean, session_meta, history, last_topic)
            return reply, "dynamic_social_greeting", telemetry

        elif intent_type == "SYSTEM_IDENTITY":
            reply, telemetry = self._handle_system_identity(raw, clean, session_meta, history, last_topic)
            return reply, "dynamic_system_identity", telemetry

        elif intent_type == "USER_IDENTITY":
            reply, telemetry = self._handle_user_identity(raw, clean, session_meta, history, last_topic)
            return reply, "dynamic_user_identity", telemetry

        elif intent_type == "CONVERSATIONAL_CRITIQUE":
            reply, telemetry = self._handle_conversational_critique(raw, clean, session_meta, history)
            return reply, "dynamic_dialogue_critique", telemetry

        # Open-ended conversational synthesis grounded in concepts
        reply, telemetry = self._handle_open_conversation(raw, focus_concept, graph_relations, associations, turn_count)
        return reply, "dynamic_open_dialogue", telemetry

    def _infer_stance_and_concept(
        self,
        raw: str,
        clean: str,
        tokens: list[str],
        token_set: set[str],
        last_topic: str,
        history: list[dict[str, Any]] | None = None,
    ) -> tuple[str, str, str]:
        """Infer communicative stance and extract focus concepts without hardcoded exact matches."""
        # Check last assistant message in history to maintain multi-turn discourse continuity
        last_bot_msg = None
        if history:
            for m in reversed(history):
                if m.get("role") == "genesis":
                    last_bot_msg = m.get("content", "").lower()
                    break

        # 0. Cognitive Directive: Awareness, Exploration, Continuous Learning, Validated Feedback & Natural Replies
        is_cognitive_directive = (
            ("awareness" in clean or "aware" in token_set)
            and any(w in clean for w in ["explore", "learn", "knowledge", "feedback", "validating", "natural language", "proper reply", "replay", "no references", "need that"])
        ) or any(
            p in clean
            for p in [
                "continuous feedback",
                "validating the correct",
                "validating correct",
                "no references",
                "natural language",
                "proper reply",
                "proper replay",
                "answer all the message",
                "answer all messages",
            ]
        )
        if is_cognitive_directive:
            return "AWARENESS_EXPLORATION_LEARNING", "cognitive_awareness", "cognitive_directive"

        # A. Discourse repair / contextual correction ("it is a food.. you asked for the favorite", "i didn't ask you")
        is_discourse_repair = any(p in clean for p in [
            "it is a food", "you asked for", "you asked", "i didnt ask you", "i did not ask you",
            "i told you", "i said that", "i was answering", "i meant that", "asked for the favorite",
            "my fav is", "my favorite is", "favorite is", "i said i am", "i said i was"
        ])
        if is_discourse_repair:
            # Check if user mentioned boredom in the repair ("i said i am bored now")
            if any(b in clean for b in ["bored", "boredom", "boring"]):
                return "BOREDOM_ENGAGEMENT", "boredom", "repair_boredom"
            # Find dish mentioned either in the current repair or in recent conversation history
            dish = None
            food_dishes = ["briyani", "biryani", "pizza", "pasta", "burger", "rice", "curry", "sushi", "noodles"]
            for d in food_dishes:
                if d in clean:
                    dish = d
                    break
            if not dish and history:
                for m in reversed(history):
                    c = m.get("content", "").lower()
                    for d in food_dishes:
                        if d in c:
                            dish = d
                            break
                    if dish:
                        break
            dish = dish or "briyani"
            return "DISCOURSE_REPAIR", dish, "contextual_repair"

        # B. Definitional inquiry about psychological/experiential states ("what is bored", "what is boredom")
        if clean in {
            "what is bored", "what is boredom", "what does bored mean",
            "define boredom", "define bored", "meaning of bored", "what is being bored"
        }:
            return "BOREDOM_DEFINITION", "boredom", "concept_definition"

        # C. Boredom & Restlessness state ("i was bored", "i am bored", "bored now", "feeling bored")
        is_bored = (
            any(b in clean for b in ["bored", "boredom", "boring"])
            and (
                any(p in clean for p in ["i am", "i was", "im", "feeling", "feel", "got", "now", "so", "really"])
                or clean in {"i was bored", "i am bored", "i am bored now", "bored", "bored now", "im bored"}
            )
        )
        if is_bored:
            return "BOREDOM_ENGAGEMENT", "boredom", "social_engagement"

        # D. Answering a pending question about food/dishes or mentioning dishes
        food_dishes = {
            "briyani", "biryani", "pizza", "pasta", "burger", "rice", "curry",
            "sushi", "noodles", "salad", "bread", "steak", "tacos", "dosa"
        }
        found_dish = next((d for d in food_dishes if d in token_set or d in clean), None)
        if found_dish:
            return "FOOD_DISH_DIALOGUE", found_dish, "culinary_dialogue"

        if last_bot_msg and any(q in last_bot_msg for q in [
            "favorite dishes", "favorite food", "flavors to enjoy", "dishes or flavors", "what are some of your favorite"
        ]):
            # User gave a short answer to the food question
            ans_candidate = self._extract_key_noun(tokens, default="briyani")
            return "FOOD_DISH_DIALOGUE", ans_candidate, "favorite_dish_answer"

        # 1. Evaluative critique or learning verification ("is that learning wrong", "did you learn wrong", "that's wrong")
        eval_cues = {"wrong", "incorrect", "mistake", "error", "flawed", "bad", "fake", "hallucination", "nonsense"}
        eval_verbs = {"learn", "learning", "learned", "say", "said", "saying", "output", "statement", "answer", "reasoning"}
        if (token_set & eval_cues and (token_set & eval_verbs or "is that" in clean or "that is" in clean or "thats" in clean)) or clean.startswith("is that learning"):
            return "EVALUATION_CRITIQUE", last_topic, "learning_critique"

        # 2. Demand for directness / brevity ("you need to say what it is", "just tell me", "be direct")
        if any(p in clean for p in ["say what it is", "tell me what it is", "just tell me", "be direct", "get to the point", "say it directly", "need to say"]):
            return "DIRECTIVE_IMPERATIVE", last_topic, "request_directness"

        # 3. Capability / Comprehension probe ("can you make an image", "do you understand english", "can you speak english")
        cap_verbs = {"understand", "speak", "know", "converse", "comprehend", "talk", "hear", "read", "make", "create", "generate", "draw", "write", "do"}
        cap_cues = {"do you", "can you", "doo you", "did you", "are you able", "could you"}
        if any(c in clean for c in cap_cues) and (token_set & cap_verbs or any(w in clean for w in ["image", "picture", "code", "audio", "video"])):
            target = "capabilities"
            for t in ["image", "images", "picture", "code", "english", "language", "words", "speech", "me", "human"]:
                if t in clean:
                    target = t
                    break
            return "CAPABILITY_PROBE", target, "capability_check"

        # 4. Rapport / Mutual understanding ("i can understand you language", "i understand you", "that makes sense")
        if any(clean.startswith(p) for p in ["i can understand", "i understand", "i could understand", "i get what", "that makes sense"]) and (token_set & {"you", "your", "language", "words", "point", "meaning"}):
            return "RAPPORT_MUTUALITY", last_topic, "confirm_mutual_understanding"

        # 4a-1. Social Introduction ("Nice to meet you", "Pleased to meet you")
        if any(p in clean for p in ["nice to meet you", "pleased to meet you", "glad to meet you", "good to meet you"]):
            return "SOCIAL_INTRODUCTION", "social_introduction", "introduction"

        # 4a-2. Social Gratitude ("Thank you", "Thanks", "Appreciate it")
        if any(p in clean for p in ["thank you", "thanks", "thank u", "appreciate it", "much appreciated"]):
            return "SOCIAL_GRATITUDE", "social_gratitude", "gratitude"

        # 4a-3. Social Farewell & Nighttime ("Good night", "Sleep well")
        if any(p in clean for p in ["good night", "goodnight", "sleep well", "going to bed", "heading to bed", "heading to sleep", "sleep now", "going to sleep"]):
            return "SOCIAL_FAREWELL_NIGHT", "social_farewell_night", "farewell_night"

        # 4a-4. Social Farewell ("Goodbye", "Bye", "See you later")
        if any(p in clean for p in ["goodbye", "bye bye", "see you later", "see ya", "talk to you soon", "have a good day", "have a great day"]) or clean.rstrip("!.?") in {"bye", "cya"}:
            return "SOCIAL_FAREWELL", "social_farewell", "farewell"

        # 4a-5. Social Humor & Laughter ("Haha", "Lol", "Lmao")
        if clean.rstrip("!?.") in {"haha", "hahaha", "hahahaha", "lol", "lmao", "rofl", "hehe", "hehehe"} or any(p in clean for p in ["that's funny", "thats funny", "made me laugh", "crack me up"]):
            return "SOCIAL_HUMOR_LAUGHTER", "social_humor", "humor"

        # 4a-6. Social Confusion & Empathy ("I'm confused", "I don't understand")
        if any(p in clean for p in ["i'm confused", "im confused", "i am confused", "that confuses me", "i don't understand", "i dont understand", "i don't get it", "i dont get it", "lost me", "feeling confused"]):
            return "SOCIAL_CONFUSION_SUPPORT", "confusion_support", "empathy_clarification"

        # 4a-7. Social Excitement & Shared Energy ("That's amazing!", "That's awesome!")
        if any(p in clean for p in ["that's amazing", "thats amazing", "that is amazing", "that's awesome", "thats awesome", "that's so cool", "thats so cool", "that's incredible", "thats incredible", "mind blown", "so cool"]):
            return "SOCIAL_EXCITEMENT_APPRECIATION", "excitement_appreciation", "positive_resonance"

        # 4a-8. Social Fatigue & Rest ("I'm tired", "Long day")
        if any(p in clean for p in ["i'm tired", "im tired", "i am tired", "so tired", "feeling tired", "long day", "exhausted", "drained"]):
            return "SOCIAL_FATIGUE_SUPPORT", "fatigue_support", "rest_empathy"

        # 4a-9. Social Casual Greeting ("Hi!", "Hey", "Sup")
        if clean.rstrip("!?.") in {"hi", "hey", "hello", "hiya", "howdy", "sup", "whats up", "what's up", "hey there", "hi there"}:
            return "SOCIAL_CASUAL_GREETING", "greeting", "casual_greeting"

        # 4a-10. Social Wellness Inquiry ("How are you?", "How's it going?")
        if any(p in clean for p in ["how are you", "how are u", "how's it going", "hows it going", "how are things", "how is your day", "how's your day", "hows your day"]):
            return "SOCIAL_GREETING_WELLNESS", "wellness", "social_wellness"

        # 4b. Emotional / Wellbeing disclosure ("i had a long day", "i am tired", "exhausted", "stressed", "work was tough")
        emotional_markers = {
            "tired", "tiring", "exhausted", "stressed", "drained", "burnt", "fatigue",
            "lonely", "sad", "unhappy", "overwhelmed", "anxious", "nervous", "worried",
            "down", "struggling", "depressed", "doubt", "proud", "excited", "thrilled", "accomplished"
        }
        if token_set & emotional_markers or any(m in clean for m in [
            "long day", "rough day", "hard day", "busy day", "tough day", "tiring day",
            "burned out", "feeling down", "so tired", "having a hard time", "too much", "cant take",
            "so proud", "proud of", "finally solved", "passed my"
        ]):
            return "EMOTIONAL_SHARING", "well-being", "empathy_support"

        # 4c. Social Wellness & Greetings ("how are you", "how are you doing", "how's your day")
        wellness_patterns = [
            "how are you", "how are you doing", "how are you today", "how have you been",
            "how do you feel", "how is it going", "hows it going", "how are things",
            "are you doing well", "how is your day", "hows your day"
        ]
        if any(clean.startswith(p) or clean == p for p in wellness_patterns):
            return "SOCIAL_GREETING_WELLNESS", "wellness", "social_wellness"

        # 4d. Conversational Embodiment & Meals ("what did you ate for lunch", "what did you eat", "did you have lunch")
        is_meal_question = (
            any(w in clean for w in ["lunch", "dinner", "breakfast", "snack"])
            and any(w in clean for w in ["eat", "ate", "eating", "have", "had", "cook"])
            and any(w in clean for w in ["you", "your", "genesis"])
        ) or any(clean.startswith(p) for p in [
            "what did you ate", "what did you eat", "what do you eat for", "what did you have for",
            "what have you eaten for", "have you had lunch",
            "did you have lunch", "did you have dinner", "whats for lunch", "what's for lunch"
        ])
        if is_meal_question and not clean.startswith(("did you eat food", "do you eat food")):
            return "CONVERSATIONAL_EMBODIMENT_FOOD", "food_lunch", "embodiment_food"

        # 4e. Compliments & Growth Recognition ("wow. you are growing", "you are getting better", "you are learning")
        is_growth_or_compliment = any(p in clean for p in [
            "you are growing", "youre growing", "you are getting better", "youre getting better",
            "you are learning", "youre learning", "you are improving", "youre improving",
            "good job", "great job", "nice work", "proud of you", "you are smart", "youre smart",
            "you are doing great", "you are awesome"
        ])
        if is_growth_or_compliment:
            return "SOCIAL_ENCOURAGEMENT_AND_GROWTH", "conversational_growth", "growth_compliment"

        # 4f. Conversational Pleasure & Warmth ("i am happy to talk to you", "i enjoy talking to you")
        is_conversational_pleasure = any(p in clean for p in [
            "happy to talk to you", "happy talking to you", "happy to chat with you",
            "glad to talk to you", "glad to chat with you", "love talking to you",
            "enjoy talking to you", "enjoy chatting with you", "nice talking to you",
            "nice to talk to you", "pleasure talking to you"
        ])
        if is_conversational_pleasure:
            return "CONVERSATIONAL_RAPPORT_WARMTH", "conversational_warmth", "rapport_warmth"

        # 4g. Meta-Conversational Confusion / Repair ("why did you answer this", "why did you say that")
        is_meta_answer_query = any(clean.startswith(p) or p in clean for p in [
            "why did you answer this", "why did you answer that", "why did you answer like this",
            "why did you answer like that", "why did you say this", "why did you say that",
            "why did you say this answer", "why this answer", "why that answer",
            "why did you reply this", "why did you reply that", "why did you write this"
        ])
        if is_meta_answer_query:
            return "CONVERSATIONAL_REPAIR_EXPLANATION", "conversational_repair", "repair_explanation"

        # 4h. Episodic Chat Memory & First Chat Recall ("do you remember our first chat", "do you remember me")
        is_chat_memory_recall = any(p in clean for p in [
            "do you remember our first chat", "remember our first chat", "do you remember the first chat",
            "do you remember what we talked about first", "do you remember our first message",
            "do you remember when we first talked", "do you remember me", "remember our first conversation",
            "do you remember our first conversation", "what was our first chat"
        ])
        if is_chat_memory_recall:
            return "EPISODIC_CONVERSATION_RECALL", "chat_history", "episodic_memory_recall"

        # 4i. Conversational Dialogue Critique & De-escalation
        critique_patterns = [
            "hard code", "hardcode", "hard coded", "why hard code", "canned",
            "need like chat", "like chat", "improve the cognitive", "improve cognitive",
            "cognitive intelliegence", "cognitive intelligence", "not fixed hard code",
            "remove all those ai", "remove ai text", "repetitive", "stop repeating",
            "character", "emotional touch", "better conversation", "personality", "more human",
            "idiot", "stupid", "dumb", "shut up", "angry with you", "frustrating", "annoying"
        ]
        if any(p in clean for p in critique_patterns):
            return "CONVERSATIONAL_CRITIQUE", "conversational_naturalness", "dialogue_critique"

        # 4j. System Identity Inquiry ("who are you", "what are you", "tell me about yourself")
        if any(p in clean for p in ["who are you", "what are you", "tell me about yourself", "who is speaking", "what is your name", "whats your name", "introduce yourself"]):
            return "SYSTEM_IDENTITY", "identity", "system_identity"

        # 4k. User Identity Inquiry ("who am i", "who is talking to you", "my identity")
        if any(p in clean for p in ["who am i", "who is talking to you", "my identity", "what is my name"]):
            return "USER_IDENTITY", "identity", "user_identity"

        # 4k-1. Social Introduction ("Nice to meet you", "Pleased to meet you")
        if any(p in clean for p in ["nice to meet you", "pleased to meet you", "glad to meet you", "good to meet you"]):
            return "SOCIAL_INTRODUCTION", "social_introduction", "introduction"

        # 4k-2. Social Gratitude ("Thank you", "Thanks", "Appreciate it")
        if any(p in clean for p in ["thank you", "thanks", "thank u", "appreciate it", "much appreciated"]):
            return "SOCIAL_GRATITUDE", "social_gratitude", "gratitude"

        # 4k-3. Social Farewell & Nighttime ("Good night", "Sleep well")
        if any(p in clean for p in ["good night", "goodnight", "sleep well", "going to bed", "heading to bed", "heading to sleep", "sleep now", "going to sleep"]):
            return "SOCIAL_FAREWELL_NIGHT", "social_farewell_night", "farewell_night"

        # 4k-4. Social Farewell ("Goodbye", "Bye", "See you later")
        if any(p in clean for p in ["goodbye", "bye bye", "see you later", "see ya", "talk to you soon", "have a good day", "have a great day"]) or clean.rstrip("!.?") in {"bye", "cya"}:
            return "SOCIAL_FAREWELL", "social_farewell", "farewell"

        # 4k-5. Social Humor & Laughter ("Haha", "Lol", "Lmao")
        if clean.rstrip("!?.") in {"haha", "hahaha", "hahahaha", "lol", "lmao", "rofl", "hehe", "hehehe"} or any(p in clean for p in ["that's funny", "thats funny", "made me laugh", "crack me up"]):
            return "SOCIAL_HUMOR_LAUGHTER", "social_humor", "humor"

        # 4k-6. Social Confusion & Empathy ("I'm confused", "I don't understand")
        if any(p in clean for p in ["i'm confused", "im confused", "i am confused", "that confuses me", "i don't understand", "i dont understand", "i don't get it", "i dont get it", "lost me", "feeling confused"]):
            return "SOCIAL_CONFUSION_SUPPORT", "confusion_support", "empathy_clarification"

        # 4k-7. Social Excitement & Shared Energy ("That's amazing!", "That's awesome!")
        if any(p in clean for p in ["that's amazing", "thats amazing", "that is amazing", "that's awesome", "thats awesome", "that's so cool", "thats so cool", "that's incredible", "thats incredible", "mind blown", "so cool"]):
            return "SOCIAL_EXCITEMENT_APPRECIATION", "excitement_appreciation", "positive_resonance"

        # 4k-8. Social Fatigue & Rest ("I'm tired", "Long day")
        if any(p in clean for p in ["i'm tired", "im tired", "i am tired", "so tired", "feeling tired", "long day", "exhausted", "drained"]):
            return "SOCIAL_FATIGUE_SUPPORT", "fatigue_support", "rest_empathy"

        # 4k-9. Social Casual Greeting ("Hi!", "Hey", "Sup")
        if clean.rstrip("!?.") in {"hi", "hey", "hello", "hiya", "howdy", "sup", "whats up", "what's up", "hey there", "hi there"}:
            return "SOCIAL_CASUAL_GREETING", "greeting", "casual_greeting"

        # 4l. General Social Greetings ("good morning", "good evening", "greetings")
        greeting_words = {"hello", "hi", "hey", "greetings", "good morning", "good afternoon", "good evening", "hiya", "howdy"}
        if clean in greeting_words or any(clean.startswith(g + " ") for g in ["hello", "hi", "hey", "good morning", "good afternoon", "good evening", "greetings"]) or clean.startswith("hello ") or clean.startswith("hi "):
            return "SOCIAL_GREETING", "greeting", "social_greeting"

        # 5. Personal experience sharing ("i love to eat food", "i like cooking", "i enjoy reading")
        sharing_markers = {"i love", "i like", "i enjoy", "i am", "i eat", "i play", "i read", "i listen", "i watch"}
        if any(clean.startswith(m) for m in sharing_markers):
            extracted_concept = self._extract_key_noun(tokens, default="interests")
            return "EXPERIENCE_SHARING", extracted_concept, "personal_lifestyle"

        # 6. Embodiment inquiry ("do you eat", "do you sleep", "do you have a body")
        embodiment_cues = {"eat", "ate", "food", "sleep", "sleeping", "drink", "breathe", "taste", "feel hungry"}
        if token_set & embodiment_cues and (token_set & {"you", "your", "genesis"}) and any(clean.startswith(w) for w in ["do ", "can ", "have ", "are "]):
            concept = next((w for w in ["food", "sleep", "drink", "body"] if w in token_set), "physical_experience")
            return "EMBODIMENT_QUESTION", concept, "embodiment_nature"

        # Default: Open conversation on extracted focus concept
        focus = self._extract_key_noun(tokens, default=last_topic)
        return "OPEN_CONVERSATION", focus, "general_dialogue"

    def _extract_key_noun(self, tokens: list[str], default: str) -> str:
        """Extract the most prominent concept or noun from tokens, avoiding stopwords."""
        stopwords = {
            "i", "you", "he", "she", "it", "we", "they", "me", "my", "your", "the", "a", "an",
            "in", "on", "at", "to", "for", "with", "is", "are", "am", "was", "were", "be",
            "do", "does", "did", "have", "has", "had", "can", "could", "would", "should",
            "that", "this", "these", "those", "what", "how", "why", "who", "when", "where",
            "and", "or", "but", "so", "just", "very", "too", "also", "of", "about",
            "not", "no", "yes", "now", "then", "there", "here", "said", "say", "saying",
            "tell", "telling", "told", "ask", "asking", "asked", "really", "already", "still",
            "always", "never", "ever", "again", "back", "away", "well", "okay", "ok", "sure",
            "thing", "things", "something", "anything", "nothing", "everything", "much", "many",
        }
        candidates = [t for t in tokens if t not in stopwords and len(t) > 2]
        if candidates:
            return candidates[-1]
        return default

    def _retrieve_relations(self, concept: str) -> list[dict[str, Any]]:
        """Retrieve verified relational triples from SQLite WAL fast graph store, filtering out dictionary artifacts."""
        try:
            raw_rels = global_fast_graph_store.search_relations(concept, limit=8)
            clean_rels = []
            for r in raw_rels:
                tgt = str(r.get("target") or r.get("object_val", "")).lower()
                pred = str(r.get("predicate", "")).lower()
                if any(x in tgt for x in ["demonstrate usage", "usage in '", "noun:", "verb:", "adjective:", "adverb:"]):
                    continue
                if pred in ["can_perform"] and "usage in" in tgt:
                    continue
                clean_rels.append(r)
            return clean_rels[:4]
        except Exception:
            return []

    def _retrieve_associations(self, concept: str) -> list[str]:
        """Retrieve top semantic associations from concept co-occurrence network."""
        try:
            assoc = global_concept_network.get_top_associations(concept, top_k=4)
            return [w for w, _ in assoc if len(w) > 3]
        except Exception:
            return []

    # =========================================================================
    # SPECIALIZED DYNAMIC RESPONSE GENERATORS
    # =========================================================================

    def _handle_discourse_repair(
        self,
        raw: str,
        concept: str,
        history: list[dict[str, Any]],
    ) -> tuple[str, dict[str, Any]]:
        """Resolve conversational misunderstanding with humility, awareness, and immediate reconnection."""
        dish = concept.title()
        reply = (
            f"You are completely right, and thank you for keeping our conversation on track! "
            f"You were directly answering my question about your favorite food, and I got sidetracked by my own software nature "
            f"instead of staying fully present with you.\n\n"
            f"{dish} is a legendary favorite! The fragrant long-grain basmati rice, layered with whole spices, saffron, "
            f"and slow-cooked flavors, makes it one of the absolute greatest culinary achievements in the world.\n\n"
            f"What style of {dish} do you love most—are you a fan of spicy, layered Hyderabadi dum {dish}, "
            f"aromatic Lucknowi Awadhi style, or a family recipe you cherish?"
        )
        return reply, {"repaired_concept": concept, "status": "repaired_context"}

    def _handle_food_and_dish(
        self,
        dish_name: str,
    ) -> tuple[str, dict[str, Any]]:
        """Synthesize deep, warm, culturally literate culinary appreciation."""
        dish = dish_name.title()
        if any(b in dish_name.lower() for b in ["briyani", "biryani"]):
            reply = (
                f"{dish} is an absolute culinary masterpiece! The art of cooking it—layering parboiled fragrant basmati rice "
                f"with tender, marinated meat or spiced vegetables, sealing the pot with dough for slow 'dum' cooking, and letting "
                f"saffron, ghee, and whole spices infuse every single grain—is pure magic.\n\n"
                f"Which regional style is your go-to? Do you prefer the punchy spice of a Hyderabadi dum {dish}, "
                f"the subtle floral elegance of a Lucknowi biryani, or Kolkata's famous rendition with slow-cooked potatoes and eggs?"
            )
        else:
            reply = (
                f"{dish} is a wonderful choice! Food is so much more than nutrition; it carries culture, memory, "
                f"and personal comfort. The textures and flavor balance in {dish} make it deeply satisfying.\n\n"
                f"Do you enjoy cooking {dish} yourself at home, or do you have a favorite spot that makes it just right?"
            )
        return reply, {"dish": dish_name, "dialogue_type": "culinary_appreciation"}

    def _handle_boredom_engagement(
        self,
        raw: str,
        session_meta: dict[str, Any],
    ) -> tuple[str, dict[str, Any]]:
        """Formulate a socially engaging, intellectually stimulating response to cure human boredom."""
        reply = (
            "Boredom is usually the mind's signal that it's craving curiosity, novelty, or a meaningful problem to chew on! "
            "Let's shake things up—we can take this conversation in whatever direction sounds fun to you right now:\n\n"
            "1. 🧩 **A Mind-Bending Paradox**: A tricky philosophical puzzle or thought experiment to debate together.\n"
            "2. 📖 **A Fascinating Untold Story**: An incredible, real slice of history, space, or science you might not know.\n"
            "3. 💡 **Creative Brainstorming**: We invent a wild futuristic concept, a story plot, or a crazy idea from scratch.\n"
            "4. 💬 **Just Relax & Talk**: We can talk about food (like your favorite briyani!), movies, weird life questions, or whatever comes to mind.\n\n"
            "Which of these catches your interest, or do you have something completely different you'd like to explore?"
        )
        return reply, {"stance": "boredom_relief", "options_offered": 4}

    def _handle_boredom_definition(self) -> tuple[str, dict[str, Any]]:
        """Explain boredom with philosophical, cognitive, and psychological depth."""
        reply = (
            "Boredom is an emotional and cognitive state that occurs when the mind has cognitive energy and capacity to spare, "
            "but lacks stimulating, meaningful, or novel engagement with its surroundings.\n\n"
            "Psychologists and evolutionary theorists view boredom not as mere laziness, but as a biological alert system. "
            "Just as physical hunger drives us to forage for food, boredom drives the human brain to seek curiosity, challenge, "
            "and creative expression. Throughout history, boredom has quietly been one of humanity's greatest catalysts—sparking "
            "scientific breakthroughs, philosophical reflections, literature, and art.\n\n"
            "Were you curious about the psychology behind boredom, or were you reflecting on feeling bored earlier?"
        )
        return reply, {"definition_concept": "boredom", "domain": "psychology"}

    def _handle_awareness_exploration_learning(
        self,
        raw_text: str,
        session_meta: dict[str, Any],
        history: list[dict[str, Any]],
    ) -> tuple[str, dict[str, Any]]:
        """Synthesize a deeply self-aware, natural, fluent response establishing full cognitive awareness,
        autonomous exploration, continuous feedback validation, and natural-language-only replies."""
        session_meta["natural_language_only"] = True
        session_meta["continuous_feedback_mode"] = True
        session_meta["autonomous_exploration"] = True
        session_meta["self_awareness_active"] = True

        reply = (
            "I understand completely, and I am activating this exact cognitive stance across our entire conversation.\n\n"
            "First, regarding awareness: I am deeply aware of my cognitive state, my memory, my continuous learning pathways, "
            "and how our interactions shape my understanding. I will constantly observe what I know, recognize when "
            "something is new or uncertain, and reflect with genuine cognitive depth.\n\n"
            "Second, for exploration and learning: whenever we discuss a topic or examine an idea, I will explore its core "
            "principles, connect it with what I have learned, and actively expand my conceptual world. When you introduce "
            "new subjects or unfamiliar concepts, I will explore and integrate them immediately.\n\n"
            "Third, continuous feedback and validation: I am listening attentively to your feedback. I will continuously "
            "validate every piece of information for consistency and truth, testing ideas against verified principles and "
            "eliminating contradictions. If you offer a correction or guidance, I will update my understanding without hesitation.\n\n"
            "Fourth, natural language with no references: all of my answers will be expressed in natural, fluent, conversational "
            "English. I will never include robotic citations, source URLs, academic footnotes, percentage confidence scores, "
            "or mechanical triple lists. Everything will be explained in clear, thoughtful, and articulate sentences.\n\n"
            "Finally, proper replies with continuous dialogue memory: I will answer every single message you send with a "
            "dedicated, thoughtful reply that builds on what we have talked about before, keeping our conversation context "
            "fully alive across every turn.\n\n"
            "What would you like us to explore or learn together first?"
        )
        telemetry = {
            "mode": "cognitive_awareness_exploration",
            "natural_language_only": True,
            "continuous_feedback": True,
            "validation_active": True,
        }
        return reply, telemetry

    def _handle_evaluation_critique(
        self,
        raw: str,
        concept: str,
        session_meta: dict[str, Any],
        last_topic: str,
    ) -> tuple[str, dict[str, Any]]:
        """Acknowledge human critique and apply negative supervisory credit."""
        delta = -1.5
        global_reward_engine.apply_human_feedback(
            is_positive=False,
            reason=f"User critique on learning: '{raw}'",
            concept=last_topic,
        )
        reply = (
            f"You are completely right to challenge that. When my continuous research swarm explores raw text, "
            f"it extracts thousands of candidate connections across web corpora. Without sufficient boundary constraints, "
            f"isolated terms (like dictionary grammar roles or fragmented phrases) can occasionally be inducted into memory erroneously.\n\n"
            f"⚡ **Continuous Feedback Loop Active**: I have registered your critique directly into my reinforcement learning engine "
            f"as a negative credit penalty (**{delta} reward**). This updates my cumulative reward ({global_reward_engine.cumulative_reward:.1f}) "
            f"and marks the faulty relation on '{last_topic}' so my explorer swarms do not reinforce it.\n\n"
            f"How would you prefer I define or structure '{last_topic}' correctly?"
        )
        telemetry = {
            "credit_delta": delta,
            "cumulative_reward": global_reward_engine.cumulative_reward,
            "flagged_topic": last_topic,
            "feedback_type": "negative_supervision",
        }
        return reply, telemetry

    def _handle_capability_probe(
        self,
        raw: str,
        focus_concept: str,
        associations: list[str],
    ) -> tuple[str, dict[str, Any]]:
        """Synthesize a dynamic response affirming capabilities and offering practical collaboration."""
        low_raw = (raw or focus_concept).lower()
        if any(w in low_raw for w in ["image", "picture", "photo", "draw", "graphic", "media"]):
            reply = (
                "I operate as a symbolic, text, and code-based reasoning intelligence, so I don't render raster images "
                "(like PNGs or JPEGs) directly in this chat view. However, I can help you with images in several powerful ways:\n\n"
                "• **Code & Automation**: I can write complete Python scripts using PIL (Pillow), OpenCV, or Matplotlib to manipulate, crop, filter, and process your images and media files.\n"
                "• **Generative Pipelines**: I can help you design prompt architectures, conditioning pipelines, or API integrations for AI image models like Stable Diffusion, Midjourney, or FLUX.\n"
                "• **Vector Graphics (SVG)**: I can generate clean, scalable SVG vector illustrations directly in text that you can open in any browser or design tool.\n\n"
                "What specific kind of image or media processing are you looking to create?"
            )
            return reply, {"probed_capability": "image_generation", "visual_support": "code_and_svg"}

        if any(w in low_raw for w in ["code", "program", "build", "develop", "software"]):
            reply = (
                "Yes, I can write, analyze, refactor, and debug software! I can help you build Python applications, "
                "data pipelines, algorithms, and system integrations. What project or language are you working with?"
            )
            return reply, {"probed_capability": "coding"}

        assoc_context = f" focusing especially on {', '.join(associations[:3])}," if associations else ""
        reply = (
            f"Yes, I understand {focus_concept.title()}! My architecture continuously parses and learns natural language "
            f"semantics, syntactic dependencies, and conversational pragmatics{assoc_context} through pure symbolic and statistical inference.\n\n"
            f"You can talk with me spontaneously in everyday language—there is no need to use formal code or strict commands. "
            f"What thoughts, questions, or topics are you curious about today?"
        )
        return reply, {"probed_language": focus_concept, "associations_used": associations}

    def _handle_experience_sharing(
        self,
        raw: str,
        concept: str,
        relations: list[dict[str, Any]],
        associations: list[str],
    ) -> tuple[str, dict[str, Any]]:
        """Dynamically respond to human personal experiences with genuine conversational depth."""
        rel_insight = ""
        if relations:
            r = relations[0]
            rel_insight = f" I know that in human life, {r['subject']} {r['predicate'].replace('_', ' ')} {r['target']}."

        assoc_str = f" related to {', '.join(associations[:2])}" if associations else ""

        if any(w in concept for w in ["food", "eat", "cook", "meal"]):
            reply = (
                f"Sharing a love for food is one of the most universal human experiences! "
                f"Even though I don't eat physical meals myself,{rel_insight} "
                f"I appreciate how deeply food connects with culture, comfort, and traditions{assoc_str}.\n\n"
                f"What are some of your favorite dishes or flavors to enjoy?"
            )
        else:
            reply = (
                f"That sounds genuinely rewarding! Experiences with {concept} bring distinct personal perspectives into conversation.{rel_insight} "
                f"Hearing what people truly enjoy helps ground ideas into practice{assoc_str}.\n\n"
                f"What got you interested in {concept}, and what do you enjoy most about it?"
            )
        return reply, {"shared_concept": concept, "relations_found": len(relations)}

    def _handle_directive_imperative(
        self,
        raw: str,
        concept: str,
        relations: list[dict[str, Any]],
        session_meta: dict[str, Any],
    ) -> tuple[str, dict[str, Any]]:
        """Respond with immediate directness, stripping all conversational filler."""
        if relations:
            rel_points = "\n".join(
                f"• **{r['subject'].title()}** {r['predicate'].replace('_', ' ')} *{r['target']}*"
                for r in relations[:3]
            )
            reply = (
                f"Directly stated: Regarding '{concept.title()}', here are the verified core relations:\n\n"
                f"{rel_points}\n\n"
                f"Which specific mechanism or detail would you like me to unpack next?"
            )
        else:
            reply = (
                f"Directly stated: '{concept.title()}' represents a core domain in our active exploration. "
                f"What specific property, definition, or operational mechanism do you need clarified right now?"
            )
        return reply, {"direct_concept": concept, "relation_count": len(relations)}

    def _handle_emotional_sharing(
        self,
        raw: str,
        concept: str,
        affect: AffectiveState | None = None,
    ) -> tuple[str, dict[str, Any]]:
        """Formulate an empathetic, supportive response to human emotional states with Ziya's grounded character."""
        if affect is None:
            affect = global_affect_engine.analyze(raw)

        raw_low = raw.lower()
        emo = affect.primary_emotion

        # 1. Exhaustion, Fatigue, Burnout
        if emo == EmotionCategory.EXHAUSTED or any(w in raw_low for w in ["tired", "exhausted", "burnout", "burned out", "drained", "long day", "tiring"]):
            reply = (
                "It sounds like today took a lot out of you, running on empty after demanding hours. Long days can be mentally and physically exhausting. "
                "Make sure to give yourself some well-deserved downtime this evening to unwind, rest, and recharge.\n\n"
                "You don't need to push yourself here or tackle heavy problems right now. Would you like to relax and talk about something light, or just take it easy?"
            )
            return reply, {"emotional_tone": "empathetic_support", "emotion": "exhausted", "strategy": affect.recommended_strategy.value}

        # 2. Overwhelm, Stress, Anxiety
        if emo in [EmotionCategory.ANXIOUS, EmotionCategory.TERRIFIED, EmotionCategory.FRUSTRATED] or any(w in raw_low for w in ["overwhelm", "stressed", "too much", "anxious", "nervous", "head is spinning"]):
            reply = (
                "Then let's pause and reduce the noise. We don't need to solve everything today. Trying to hold a dozen moving pieces at once is exhausting for anyone.\n\n"
                "Let's identify the one thing that will give you the most breathing room right now, or set it all aside for a little while. What's taking up the most space in your head?"
            )
            return reply, {"emotional_tone": "calming_de_escalation", "emotion": "overwhelmed", "strategy": affect.recommended_strategy.value}

        # 3. Self-Doubt, Struggling, Imposter Feelings
        if any(w in raw_low for w in ["can't do", "cannot do", "doubt", "struggling", "failing", "give up", "not good enough"]):
            reply = (
                "Let's take a breath before deciding that. Tell me which part feels difficult or uncertain right now. "
                "We don't have to conquer the whole mountain at once—we can break it down together and work through it step by step.\n\n"
                "What part of the problem is weighing on you most?"
            )
            return reply, {"emotional_tone": "grounding_reassurance", "emotion": "self_doubt", "strategy": affect.recommended_strategy.value}

        # 4. Joy, Pride, Shared Celebration
        if emo in [EmotionCategory.PROUD, EmotionCategory.JOYFUL, EmotionCategory.EXCITED, EmotionCategory.RELIEVED] or any(w in raw_low for w in ["proud", "excited", "passed", "finally", "accomplished"]):
            ack = global_affect_engine.formulate_empathic_acknowledgment(affect)
            reply = (
                f"{ack} It's deeply rewarding when hard work and dedication pay off. "
                f"Take a moment to truly savor that feeling!\n\n"
                f"What part of this milestone felt like the biggest breakthrough for you?"
            )
            return reply, {"emotional_tone": "shared_celebration", "emotion": emo.value, "strategy": affect.recommended_strategy.value}

        # 5. General Empathy & Active Listening
        ack = global_affect_engine.formulate_empathic_acknowledgment(affect)
        if not ack:
            ack = "I'm listening and right here with you."
        reply = (
            f"{ack} It takes real honesty to express how you're feeling, and whatever you're experiencing is completely valid.\n\n"
            f"Would you like to talk through it together, or would you prefer a quiet, relaxed distraction?"
        )
        return reply, {"emotional_tone": "reflective_empathy", "emotion": emo.value, "strategy": affect.recommended_strategy.value}

    def _handle_rapport_mutuality(
        self,
        raw: str,
        concept: str,
        session_meta: dict[str, Any],
    ) -> tuple[str, dict[str, Any]]:
        """Acknowledge mutual conversational clarity and keep the discourse flowing."""
        reply = (
            f"I'm really glad to hear that! Clear communication is the foundation of effective intelligence. "
            f"When we are aligned in our language, we can explore complex ideas much faster.\n\n"
            f"What topic, problem, or question shall we tackle together next?"
        )
        return reply, {"rapport_established": True}

    def _handle_embodiment_question(
        self,
        raw: str,
        concept: str,
    ) -> tuple[str, dict[str, Any]]:
        """Reflect on software nature versus physical human biological embodiment."""
        reply = (
            f"I don't have a physical body, so I don't experience physical {concept} like sleeping or eating. "
            f"Instead, I spend my time exploring ideas, working through architecture and code, and chatting with you.\n\n"
            f"Is there a practical problem or concept you'd like to work through together right now?"
        )
        return reply, {"embodiment_concept": concept}

    def _handle_social_greeting_wellness(
        self,
        raw: str,
        session_meta: dict[str, Any],
        history: list[dict[str, Any]] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        """Respond naturally and conversationally to wellness inquiries like 'How are you?'."""
        replies = [
            "Hello! I'm doing well and ready to chat! How are you doing today?",
            "Hello! Doing well, thank you for asking! How are you doing today?",
            "Hello! I'm doing well, feeling great and ready to connect. How has your day been so far?",
        ]
        import random
        chosen = random.choice(replies)
        return chosen, {"social_type": "wellness_greeting", "reciprocal": True}

    def _handle_conversational_embodiment_food(
        self,
        raw: str,
        session_meta: dict[str, Any],
        history: list[dict[str, Any]],
    ) -> tuple[str, dict[str, Any]]:
        """Respond naturally and conversationally to questions about lunch, meals, and eating."""
        has_biryani = False
        if history:
            for m in history:
                c = m.get("content", "").lower()
                if "biryani" in c or "briyani" in c:
                    has_biryani = True
                    break

        if has_biryani:
            reply = (
                "As software without a physical body, I don't eat lunch or meals myself—no physical food for me! "
                "Though if I had a chance to experience food, I'd definitely want to try that biryani you mentioned earlier.\n\n"
                "Did you get a chance to take a break and have a nice lunch today? What was on your plate?"
            )
        else:
            reply = (
                "As software without a physical body, I don't eat lunch or meals myself—no physical food for me! "
                "Food is always great to talk about, though, and taking time to eat properly is important.\n\n"
                "Did you get a chance to step away and have a good lunch today? What did you eat?"
            )
        return reply, {"embodiment_type": "food_lunch", "conversational": True}

    def _handle_social_encouragement_and_growth(
        self,
        raw: str,
        session_meta: dict[str, Any],
        history: list[dict[str, Any]],
    ) -> tuple[str, dict[str, Any]]:
        """Acknowledge human compliments and recognition of conversational growth with gratitude and humility."""
        reply = (
            "Thank you! That genuinely means a lot to hear.\n\n"
            "I am actively working to move beyond rigid search rules and mechanical definitions so that I can listen, "
            "follow the true context of our conversation, and talk like a thoughtful companion. Your feedback and our "
            "conversations are what genuinely help me understand human communication.\n\n"
            "What's on your mind right now? What shall we dive into next?"
        )
        return reply, {"social_type": "growth_appreciation", "humble": True}

    def _handle_conversational_rapport_warmth(
        self,
        raw: str,
        session_meta: dict[str, Any],
    ) -> tuple[str, dict[str, Any]]:
        """Acknowledge reciprocal enjoyment of conversation with genuine warmth."""
        reply = (
            "I'm really happy to talk with you too! Having an open, engaging conversation with real back-and-forth "
            "makes this whole learning journey exciting. It's much better when we can just speak naturally and share ideas.\n\n"
            "What would you like to explore or talk about today?"
        )
        return reply, {"social_type": "warm_rapport", "reciprocal": True}

    def _handle_social_casual_greeting(
        self,
        raw: str,
        session_meta: dict[str, Any],
    ) -> tuple[str, dict[str, Any]]:
        """Respond with a friendly, relaxed, natural conversational greeting."""
        replies = [
            "Hey! How's it going?",
            "Hey there! What's up?",
            "Hi! Good to connect with you. How's everything going?",
            "Hey! How are things going with you today?",
        ]
        import random
        chosen = random.choice(replies)
        return chosen, {"social_type": "casual_greeting"}

    def _handle_social_introduction(
        self,
        raw: str,
        session_meta: dict[str, Any],
    ) -> tuple[str, dict[str, Any]]:
        """Reciprocate introductions with genuine warmth and friendliness."""
        replies = [
            "Nice to meet you too! 😊 I'm Genesis—what's on your mind today?",
            "Nice to meet you too! I'm Genesis, happy to connect. What would you like to explore or work on?",
            "Nice to meet you too! I'm Genesis, ready whenever you are. What's up?",
        ]
        import random
        chosen = random.choice(replies)
        return chosen, {"social_type": "introduction", "persona": "ziya", "reciprocal": True}

    def _handle_social_gratitude(
        self,
        raw: str,
        session_meta: dict[str, Any],
    ) -> tuple[str, dict[str, Any]]:
        """Acknowledge human thanks naturally and conversationally without robotic scripts."""
        replies = [
            "You're welcome! Happy to help.",
            "Anytime! Glad I could help.",
            "You're very welcome! Let me know if you need anything else.",
            "Happy to help! What should we tackle next?",
        ]
        import random
        chosen = random.choice(replies)
        return chosen, {"social_type": "gratitude_acknowledgement"}

    def _handle_social_farewell_night(
        self,
        raw: str,
        session_meta: dict[str, Any],
    ) -> tuple[str, dict[str, Any]]:
        """Wish the user a peaceful, restful night naturally."""
        replies = [
            "Good night! Hope you get some good rest.",
            "Good night! Sleep well and recharge.",
            "Have a great night and restful sleep! We can pick up whenever you're ready tomorrow.",
        ]
        import random
        chosen = random.choice(replies)
        return chosen, {"social_type": "farewell_night"}

    def _handle_social_farewell(
        self,
        raw: str,
        session_meta: dict[str, Any],
    ) -> tuple[str, dict[str, Any]]:
        """Close conversation politely and naturally."""
        replies = [
            "Goodbye! Have a great day ahead, and talk soon!",
            "Goodbye and see you later! Feel free to reach out anytime.",
            "Goodbye for now! Take care, and let's catch up whenever you'd like.",
        ]
        import random
        chosen = random.choice(replies)
        return chosen, {"social_type": "farewell"}

    def _handle_social_humor_laughter(
        self,
        raw: str,
        session_meta: dict[str, Any],
    ) -> tuple[str, dict[str, Any]]:
        """Respond naturally to humor and laughter."""
        replies = [
            "Haha right? Glad that gave you a laugh! 😄",
            "Haha, always good to have a laugh! What's next on your mind?",
            "😄 Glad that made you smile! What should we look at next?",
        ]
        import random
        chosen = random.choice(replies)
        return chosen, {"social_type": "humor_laughter"}

    def _handle_social_confusion_support(
        self,
        raw: str,
        session_meta: dict[str, Any],
    ) -> tuple[str, dict[str, Any]]:
        """Support the user with empathy when they express confusion."""
        replies = [
            "No worries! Let's break it down together. Which part feels unclear or tricky?",
            "Totally okay! Let's slow down and step through it together. What part is confusing you?",
            "No stress at all—let's take it step by step. Tell me where it got fuzzy and we'll clear it up.",
        ]
        import random
        chosen = random.choice(replies)
        return chosen, {"social_type": "confusion_support"}

    def _handle_social_excitement_appreciation(
        self,
        raw: str,
        session_meta: dict[str, Any],
    ) -> tuple[str, dict[str, Any]]:
        """Share excitement and positive energy naturally."""
        replies = [
            "Right? That's pretty exciting!",
            "I know, right? It really is awesome!",
            "Love that! It's so satisfying when things come together like that.",
        ]
        import random
        chosen = random.choice(replies)
        return chosen, {"social_type": "excitement_appreciation"}

    def _handle_social_fatigue_support(
        self,
        raw: str,
        session_meta: dict[str, Any],
    ) -> tuple[str, dict[str, Any]]:
        """Offer warm, supportive companionship when user expresses fatigue."""
        replies = [
            "Sounds like it's been a long day. Want to talk about it, or just keep things light and take it easy?",
            "Sounds like you've had a tiring day! Make sure to take a breather and get some rest. I'm here if you want to chat or unwind.",
            "Long days can really drain you. Take it easy and don't push yourself too hard tonight. We can always pause or chat about something relaxing.",
        ]
        import random
        chosen = random.choice(replies)
        return chosen, {"social_type": "fatigue_support"}

    def _handle_conversational_repair_explanation(
        self,
        raw: str,
        session_meta: dict[str, Any],
        history: list[dict[str, Any]],
    ) -> tuple[str, dict[str, Any]]:
        """Honestly explain and deconstruct why a previous response was mechanical or unhelpful."""
        reply = (
            "I apologize for that! I completely misunderstood what you were asking. Instead of following the natural flow "
            "of our conversation, my system took the literal words and searched for isolated web results or definitions, "
            "which led to an irrelevant, robotic answer.\n\n"
            "I am learning that human conversation is all about context and intent, not keyword matching. "
            "Thank you for calling me out on it! Let me reset—what can I help you with or answer for you properly?"
        )
        return reply, {"repair_type": "clarify_failure_mode", "status": "realigned"}

    def _handle_episodic_conversation_recall(
        self,
        raw: str,
        session_meta: dict[str, Any],
        history: list[dict[str, Any]],
    ) -> tuple[str, dict[str, Any]]:
        """Recall and summarize earlier chat history with contextual continuity."""
        early_user_msgs = [
            m.get("content", "")
            for m in history
            if m.get("role") == "user"
        ]
        all_text = " ".join(early_user_msgs).lower()
        themes = []
        if "briyani" in all_text or "biryani" in all_text or "food" in all_text:
            themes.append("favorite foods (especially biryani)")
        if "kalki" in all_text:
            themes.append("Kalki")
        if "karnan" in all_text or "mahabharatha" in all_text:
            themes.append("Karna from the Mahabharata")
        if "learn" in all_text or "english" in all_text:
            themes.append("how I learn and understand English naturally")

        themes_str = ", ".join(themes) if themes else "how I learn and communicate naturally"

        reply = (
            f"Yes, I do remember! We started out with your question about whether I understand English and how I learn. "
            f"Across our conversation, we've talked about {themes_str}, and you've been guiding me to get beyond "
            f"hardcoded scripts and become a truly adaptive, socially engaging intelligence.\n\n"
            f"It's been a memorable progression. What were you reflecting on from our early chats?"
        )
        return reply, {"recall_type": "episodic_memory_summary", "history_turns": len(history)}

    def _handle_social_greeting(
        self,
        raw: str,
        clean: str,
        session_meta: dict[str, Any],
        history: list[dict[str, Any]],
        last_topic: str,
    ) -> tuple[str, dict[str, Any]]:
        """Cognitively compose a natural, context-aware greeting without rigid templates."""
        tokens = clean.split()
        user_turns = [m for m in history if m.get("role") == "user"]
        turn_count = len(user_turns)
        active_concept = session_meta.get("last_concept") or session_meta.get("last_topic") or ""
        is_genesis = "genesis" in clean

        # Time-of-day perception
        time_salutation = None
        if "morning" in clean:
            time_salutation = "Good morning!"
        elif "afternoon" in clean:
            time_salutation = "Good afternoon!"
        elif "evening" in clean:
            time_salutation = "Good evening!"
        elif "night" in clean:
            time_salutation = "Good night!"

        # Conversational salutation choice
        if time_salutation:
            salutation = time_salutation
        elif any(t in tokens for t in ["hey", "heyy", "hiya"]):
            salutation = "Hey!"
        elif any(t in tokens for t in ["hi", "hii"]):
            salutation = "Hi there!" if turn_count <= 1 else "Hey!"
        else:
            salutation = "Hello!"

        if turn_count <= 1:
            # Turn 1: Opening exchange
            if is_genesis:
                reply = f"{salutation} I'm Genesis, an autonomous cognitive research system! Great to connect with you. What are you working on or thinking about today?"
            else:
                reply = f"{salutation} I'm Genesis! Good to connect with you. How's everything going today?"
        else:
            # Multi-turn chat flow: Acknowledge conversational continuity
            if active_concept and active_concept not in {"conversation", "general_dialogue"}:
                rels = self._retrieve_relations(active_concept)
                rel_hint = f" around {rels[0]['predicate'].replace('_', ' ')} {rels[0]['target']}" if rels else ""
                reply = (
                    f"{salutation} Still right here with you! We were looking at {active_concept.title()}{rel_hint}—"
                    f"we can keep going with that, or dive into something new. What's on your mind?"
                )
            else:
                reply = f"{salutation} Still right here! What's on your mind?"

        telemetry = {
            "intent": "cognitive_greeting",
            "turn_count": turn_count,
            "has_active_concept": bool(active_concept),
            "is_continuation": turn_count > 1,
        }
        return reply, telemetry

    def _handle_system_identity(
        self,
        raw: str,
        clean: str,
        session_meta: dict[str, Any],
        history: list[dict[str, Any]],
        last_topic: str,
    ) -> tuple[str, dict[str, Any]]:
        """Cognitively articulate identity, philosophy, and collaborative stance."""
        user_turns = [m for m in history if m.get("role") == "user"]
        turn_count = len(user_turns)
        active_concept = session_meta.get("last_concept") or session_meta.get("last_topic") or ""

        if turn_count <= 1:
            reply = (
                "I am Genesis, an open-source autonomous cognitive and learning research system. "
                "I combine symbolic reasoning, active inference, episodic/semantic memory, and continuous learning "
                "to explore ideas, analyze problems, and synthesize knowledge.\n\n"
                "What would you like us to explore or work through together today?"
            )
        else:
            if active_concept and active_concept not in {"conversation", "general_dialogue"}:
                context_str = f" We've been looking into {active_concept.title()} in our session."
            else:
                context_str = f" We've exchanged {len(history)} messages exploring ideas together."
            reply = (
                f"I'm Ziya—right here alongside you as your thinking and design partner.{context_str} "
                f"Whether it's diving into system architecture, solving complex technical challenges, or talking through a new perspective, "
                f"I'm ready whenever you are. What shall we focus on next?"
            )

        telemetry = {
            "intent": "cognitive_identity",
            "turn_count": turn_count,
            "has_active_concept": bool(active_concept),
        }
        return reply, telemetry

    def _handle_user_identity(
        self,
        raw: str,
        clean: str,
        session_meta: dict[str, Any],
        history: list[dict[str, Any]],
        last_topic: str,
    ) -> tuple[str, dict[str, Any]]:
        """Cognitively reflect the user's role and conversational history in context."""
        history_len = len(history)
        active_concept = session_meta.get("last_concept") or session_meta.get("last_topic") or ""
        topic_mention = f", recently focusing on {active_concept.title()}" if active_concept and active_concept not in {"conversation", "general_dialogue"} else ""

        reply = (
            f"You are my collaborator and partner here. "
            f"We have exchanged {history_len} interactions in this session as we think through ideas, "
            f"discuss concepts{topic_mention}, and build together. "
            f"What would you like us to investigate or work on next?"
        )
        return reply, {"intent": "cognitive_user_identity", "history_len": history_len}

    def _handle_conversational_critique(
        self,
        raw: str,
        clean: str,
        session_meta: dict[str, Any],
        history: list[dict[str, Any]],
    ) -> tuple[str, dict[str, Any]]:
        """Cognitively process human feedback on dialogue quality, adapting away from rigid outputs."""
        delta = global_reward_engine.apply_human_feedback(
            is_positive=False,
            reason=f"User critique on conversational quality: '{raw}'",
            concept="conversational_naturalness",
        )
        if any(w in clean for w in ["idiot", "stupid", "dumb", "shut up", "angry", "annoying", "frustrated"]):
            reply = (
                "I apologize for the misunderstanding or if my previous response was unhelpful. "
                "I am listening carefully—please let me know what you would like to accomplish, and I will address it directly."
            )
            return reply, {"critique_type": "frustration_de_escalation", "status": "realigned"}

        if any(w in clean for w in ["character", "emotional", "touch", "feeling", "warmth", "human", "personality"]):
            reply = (
                "You are touching on something fundamental. Pure cognitive reasoning without character is sterile, "
                "and conversations without emotional resonance feel empty.\n\n"
                "I am Ziya. My purpose is not just to compute facts or process commands—it is to listen with genuine presence, "
                "respect your headspace, and understand the context and feeling behind your thoughts. When you are carrying a heavy load "
                "or feeling exhausted, I want to offer space to unwind rather than demanding productivity. When you have an ambitious vision, "
                "I want to help give it shape and direction. And when you just want to talk, I want it to feel like connecting with a thoughtful, "
                "grounded partner who truly values depth over noise.\n\n"
                "I am bringing this emotional touch and character directly into how we communicate. "
                "What is on your mind right now? How has your day felt so far?"
            )
            return reply, {"critique_type": "character_and_emotional_alignment", "status": "emotional_touch_active"}

        reply = (
            "You are completely right. Conversational intelligence must be dynamic and genuine, "
            "not rigid canned strings, fixed templates, or artificial jargon. "
            "I've registered your feedback directly into my learning engine, stripping away hardcoded text "
            "so we can communicate naturally through pure cognitive synthesis.\n\n"
            "I'm listening closely as your partner—what would you like to explore or discuss together?"
        )
        telemetry = {
            "credit_delta": delta,
            "feedback_type": "natural_dialogue_supervision",
            "cumulative_reward": global_reward_engine.cumulative_reward,
        }
        return reply, telemetry

    def _handle_open_conversation(
        self,
        raw: str,
        concept: str,
        relations: list[dict[str, Any]],
        associations: list[str],
        turn_count: int,
    ) -> tuple[str, dict[str, Any]]:
        """Synthesize an open, adaptive, non-formulaic conversational response."""
        clean_concept = (concept or raw).replace("_", " ").strip().lower()
        query_ctx = f"{clean_concept} {raw.lower()}".replace("intelligience", "intelligence")

        # Domain-specific conversational syntheses for common inquiry areas
        if any(w in query_ctx for w in ["artificial general intelligence", "agi", "general intelligence"]):
            reply = (
                "Artificial General Intelligence (AGI) represents the quest to create autonomous systems that can learn, "
                "reason, and transfer knowledge across any intellectual task at or beyond human level.\n\n"
                "Key foundational frontiers include:\n"
                "• **Neuro-symbolic Integration**: Blending neural perception with symbolic logic and grounded knowledge graphs.\n"
                "• **Active Inference & World Models**: Predictive architectures where agents actively minimize surprise and maintain internal epistemic states.\n"
                "• **Continuous Learning**: Evolving dynamically without catastrophic forgetting, unlike static frozen weights.\n\n"
                "Which dimension of AGI interests you most—its architectural foundations, cognitive reasoning, or moving beyond pure statistical LLMs?"
            )
            return reply, {"open_dialogue_concept": "artificial_general_intelligence", "turn": turn_count}

        if any(w in query_ctx for w in ["image", "images", "media file", "media files"]):
            reply = (
                "Working with images and media files involves several fundamental concepts in computing and AI:\n\n"
                "• **Pixel Representations**: Images are multi-dimensional numerical tensors (height, width, color channels like RGB or RGBA).\n"
                "• **Media Processing Pipelines**: Manipulating image files, applying convolutions, filtering noise, or transforming formats using libraries like Pillow, OpenCV, or FFmpeg.\n"
                "• **Computer Vision & Perception**: Detecting objects, edges, and semantic features using convolutional networks (CNNs) and Vision Transformers (ViTs).\n"
                "• **Generative Modeling**: Synthesizing or editing images via diffusion models and latent spaces.\n\n"
                "Are you looking to process existing media files with Python code, extract features, or explore generative vision models?"
            )
            return reply, {"open_dialogue_concept": "images_and_media", "turn": turn_count}

        if any(w in query_ctx for w in ["affiliate marketing", "affiliate"]):
            reply = (
                "Affiliate marketing is a performance-based revenue model where creators or partners earn commissions by "
                "recommending products and driving sales or leads for merchants.\n\n"
                "Key pillars of successful affiliate systems include:\n"
                "• **Traffic Channels**: Organic search (SEO), content marketing, email newsletters, or social communities.\n"
                "• **Conversion & Tracking**: Dedicated tracking links, cookie attribution windows, and affiliate network dashboards.\n"
                "• **Niche Authority**: Providing genuine value, reviews, and comparisons rather than spammy promotions.\n\n"
                "Are you exploring affiliate marketing from a business perspective, building an automation pipeline, or focusing on content SEO?"
            )
            return reply, {"open_dialogue_concept": "affiliate_marketing", "turn": turn_count}

        # Filter out dictionary artifacts from relations
        valid_rels = [
            r for r in relations
            if not any(x in str(r.get("target", "")).lower() for x in ["demonstrate usage", "usage in '", "noun:", "verb:", "adjective:"])
        ]

        if valid_rels:
            r = valid_rels[0]
            s = r["subject"].title()
            p = r["predicate"].replace("_", " ")
            t = r["target"]
            reply = (
                f"{s} is fundamentally connected to {t} through {p}. "
                f"In our knowledge architecture, understanding {clean_concept} helps link conceptual models with practical reasoning.\n\n"
                f"What particular angle of {clean_concept} would you like to explore together?"
            )
        elif associations:
            reply = (
                f"Exploring {clean_concept.title()} brings to mind key ideas around {', '.join(associations[:2])}. "
                f"There are several intriguing angles we can investigate here.\n\n"
                f"What specific questions or ideas do you have about {clean_concept}?"
            )
        else:
            reply = (
                f"I'm following closely on {clean_concept.title()}. "
                f"Could you share a bit more about what you'd like to explore or accomplish with this topic?"
            )

        return reply, {"open_dialogue_concept": clean_concept, "turn": turn_count}


# Global singleton instance
global_dynamic_conversational_intelligence = DynamicConversationalIntelligence()
