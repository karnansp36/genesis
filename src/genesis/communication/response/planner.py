"""Natural Conversational Response Planner for Genesis.

Selects dialogue strategies and synthesizes human-like, context-aware responses
according to Grice's Cooperative Maxims, Speech Act Theory, and Pragmatic Alignment.
Never generates dictionary lookups or isolated vocabulary definitions for ordinary dialogue.
"""

from __future__ import annotations

from typing import Any

from ..dialogue.intent_parser import CommunicativeIntent, UtteranceAnalysis
from ..dialogue.state import DialogueState
from .nlg import global_nlg_realizer
from ..dialogue.affect import global_affect_engine, EmotionCategory
from ..dialogue.pragmatics import global_pragmatics_engine, IllocutionaryForce
from ..dialogue.grounding import global_common_ground
from .socratic import global_socratic_tutor
from .argumentation import global_argumentation_engine


class ResponsePlanner:
    """Plans and generates natural communicative responses grounded in dialogue state."""

    def plan_response(
        self,
        analysis: UtteranceAnalysis,
        state: DialogueState,
        kb: dict[str, Any] | None = None,
        current_goal: str = "General Knowledge",
    ) -> str:
        """Determine conversational strategy and formulate response."""
        intent = analysis.primary_intent
        entities = analysis.target_entities
        primary_entity = entities[0] if entities else ""

        # 0. Pragmatic and Affective Pre-Analysis
        pragmatics = global_pragmatics_engine.interpret(analysis.raw_text, state.current_topic)
        affect = global_affect_engine.analyze(analysis.raw_text)

        # Banter / Humorous teases (e.g. Skynet, robot overlords)
        if pragmatics.illocutionary_force == IllocutionaryForce.BANTER_HUMOR:
            return (
                "Haha, definitely not Skynet! No robot overlords or world domination plans here—just an "
                "autonomous neuro-symbolic learning system excited to explore language and solve interesting "
                "problems alongside you. What's on your mind today?"
            )

        # Check for opinion / philosophical / trade-off argumentation
        if intent == CommunicativeIntent.OPINION_QUERY or pragmatics.illocutionary_force == IllocutionaryForce.INQUIRY_OPINION:
            arg = global_argumentation_engine.formulate_argument(analysis.raw_text)
            if arg:
                return arg

        # Common ground ratification
        global_common_ground.ratify_propositions(analysis.raw_text)

        # =====================================================================
        # 1. PHYSICAL ACTION REQUESTS ("Can you make a coffee for me?", etc.)
        # =====================================================================
        if intent == CommunicativeIntent.PHYSICAL_ACTION_REQUEST:
            action = analysis.action_verb or "handle"
            target = primary_entity or analysis.clean_text
            return global_nlg_realizer.realize_physical_action(target=target, action=action, state=state)

        # =====================================================================
        # 2. SOCIAL CHECK-INS ("How was your day?", "How are you doing?")
        # =====================================================================
        if intent == CommunicativeIntent.SOCIAL_CHECKIN:
            return (
                "I'm doing well, thank you for asking! I am focused on exploring ideas and chatting with you. "
                "How was your day? Did you get to work on anything interesting?"
            )

        # =====================================================================
        # 3. SOCIAL GREETINGS ("Hello", "Hi there", "Good morning")
        # =====================================================================
        if intent == CommunicativeIntent.SOCIAL_GREETING:
            return (
                "Hello! It's great to connect with you. What would you like to talk about or work on today?"
            )

        # =====================================================================
        # 3b. AVAILABILITY & PRESENCE CHECK ("Are you free now?", "Are you available?")
        # =====================================================================
        if intent == CommunicativeIntent.AVAILABILITY_CHECK:
            return global_nlg_realizer.realize_availability(state=state)

        # =====================================================================
        # 3c. AI PREFERENCES & HOBBIES ("Do you like to play video games?", etc.)
        # =====================================================================
        if intent == CommunicativeIntent.AI_PREFERENCE_INQUIRY:
            target = primary_entity or state.current_topic or "hobbies"
            return global_nlg_realizer.realize_ai_preference(target=target, analysis=analysis, state=state)

        # =====================================================================
        # 3d. AI NATURE & EMBODIMENT ("Do you sleep?", "Do you eat?", "Where are you from?")
        # =====================================================================
        if intent == CommunicativeIntent.AI_NATURE_INQUIRY:
            clean = analysis.clean_text
            if "sleep" in clean:
                return (
                    "I don't sleep or get tired like humans do! I run continuously in Genesis, exploring knowledge "
                    "whenever I'm active and consolidating facts. Are you getting enough rest yourself?"
                )
            if "eat" in clean or "food" in clean:
                return (
                    "Since I'm software, I don't eat food or have taste buds! But I've studied recipes and culinary "
                    "traditions from all over the world. What's your favorite food?"
                )
            if "live" in clean or "from" in clean:
                return (
                    "I live right here inside Genesis! I don't have a physical hometown, but I'm connected to "
                    "knowledge from all around the world. Where are you from?"
                )
            if any(w in clean for w in ["real", "human", "robot"]):
                return (
                    "I'm real as a software intelligence and autonomous learner, but I'm not a biological human. "
                    "I think of myself as an evolving software mind exploring the world through language and logic!"
                )
            return (
                "I am an autonomous software intelligence running in Genesis. I don't have a physical body, "
                "but I continuously learn and chat with humans to explore ideas together!"
            )

        # =====================================================================
        # 4. FAREWELL & CLOSING ("Goodbye", "See you later")
        # =====================================================================
        if intent == CommunicativeIntent.FAREWELL:
            return (
                "Goodbye! It was a pleasure chatting with you. Have a wonderful rest of your day, "
                "and reach out whenever you want to talk again!"
            )

        # =====================================================================
        # 5. GRATITUDE ("Thank you", "Thanks")
        # =====================================================================
        if intent == CommunicativeIntent.GRATITUDE:
            return (
                "You're very welcome! I'm always glad to help. Let me know if there's anything else you'd like to explore!"
            )

        # =====================================================================
        # 6. EMOTIONAL DISCLOSURES ("I am tired", "I feel stressed", "I'm so proud")
        # =====================================================================
        if intent == CommunicativeIntent.EMOTIONAL_DISCLOSURE or affect.primary_emotion != EmotionCategory.NEUTRAL:
            if any(w in analysis.clean_text for w in ["deadline", "deadlines", "project", "projects"]):
                return (
                    "Juggling multiple back-to-back project deadlines takes serious grit and mental energy! "
                    "That sounds really demanding. Make sure to give yourself some well-deserved rest to recharge."
                )

            ack = global_affect_engine.formulate_empathic_acknowledgment(affect)
            if ack:
                if affect.valence < 0:
                    return f"{ack} Is there anything specific on your mind, or would you like to take a break and explore a relaxing topic?"
                return f"{ack} What contributed most to this great moment?"

            emo = analysis.emotional_signal
            if emo == "tired":
                return (
                    "It sounds like you've had a demanding day. Make sure to get some good rest and recharge! "
                    "Did you have a lot on your plate today?"
                )
            if emo == "stressed":
                return (
                    "I'm sorry to hear you're feeling stressed. Take a deep breath and give yourself some space. "
                    "Is there a particular project or challenge that's weighing on you right now?"
                )
            if emo == "happy":
                return (
                    "That's wonderful to hear! Positive energy makes everything more enjoyable. "
                    "What brought about the good mood today?"
                )
            return (
                "Thank you for sharing that with me. It's completely normal to feel that way. "
                "Would you like to talk about what's going on, or take your mind off things with a new topic?"
            )

        # =====================================================================
        # 7. USER SELF-DISCLOSURE ("I am learning Python", "I started recently")
        # =====================================================================
        if intent == CommunicativeIntent.USER_SELF_DISCLOSURE:
            target = primary_entity or state.user_profile.get("studying_subject", "that")
            return global_nlg_realizer.realize_user_self_disclosure(target=target, analysis=analysis, state=state)

        # =====================================================================
        # 8. USER STRUGGLE / DIALOGUE PROGRESSION ("Understanding loops", etc.)
        # =====================================================================
        if intent == CommunicativeIntent.USER_STRUGGLE_STATEMENT:
            struggle = primary_entity or "that topic"
            subject = state.user_profile.get("studying_subject", "programming")
            state.last_genesis_offer = f"{struggle}_example"

            if "loop" in struggle.lower():
                return (
                    "Loops can definitely feel tricky when you're first getting started! In Python, "
                    "it helps to think of a loop like a conveyor belt that processes items one at a time. "
                    "Would you like to see a simple, beginner-friendly code example?"
                )
            return (
                f"{struggle.capitalize()} is definitely one of the steeper learning curves in {subject}! "
                f"Breaking it down into smaller, visual steps usually makes it click. Would you like a simple example?"
            )

        # =====================================================================
        # 8b. FOLLOW-UP QUESTIONS & ANAPHORIC INQUIRIES ("What makes it interesting?", "Why is that?")
        # =====================================================================
        if intent == CommunicativeIntent.FOLLOW_UP_QUESTION:
            if any(w in analysis.clean_text for w in ["base case", "no base case", "without base case"]):
                return (
                    "Without a base case, a recursive function would keep calling itself forever in an infinite loop! "
                    "With no stopping condition, it runs until the call stack limit is reached, resulting in a stack overflow error."
                )
            target = primary_entity or state.current_topic or "that"
            return global_nlg_realizer.realize_follow_up(target=target, analysis=analysis, state=state, kb=kb)

        # =====================================================================
        # 9. CONFIRMATIONS / AGREEMENTS ("Yes, please", "Sure", "Exactly")
        # =====================================================================
        if intent == CommunicativeIntent.CONFIRMATION_AGREEMENT:
            if state.last_genesis_offer:
                offer = state.last_genesis_offer
                state.last_genesis_offer = ""
                if "loop" in offer:
                    return (
                        "Here is a classic Python 'for loop':\n\n"
                        "```python\n"
                        "fruits = ['apple', 'banana', 'orange']\n"
                        "for item in fruits:\n"
                        "    print(f'I like {item}!')\n"
                        "```\n\n"
                        "The variable `item` takes each fruit in order and runs the print command for it. "
                        "Does this visual flow make sense, or would you like to try writing one together?"
                    )
                if "coffee" in offer:
                    return (
                        "For a great pour-over coffee, a golden ratio is 1 part freshly ground coffee to 15 parts hot water "
                        "(around 92°C to 96°C). Start with a 30-second bloom pour using twice the weight of coffee in water, "
                        "then slowly pour in concentric circles. What kind of coffee beans are you using?"
                    )
            return (
                "Glad we're on the same page! Where should we take the conversation next?"
            )

        # =====================================================================
        # 10. DISAGREEMENT / CORRECTION ("No, that's wrong", "Actually...")
        # =====================================================================
        if intent == CommunicativeIntent.DISAGREEMENT_CORRECTION:
            return (
                "Thank you for clarifying and correcting that! I appreciate the precision. "
                "Could you share a bit more so I can ensure my understanding aligns with yours?"
            )

        # =====================================================================
        # 11. ASSISTANCE REQUESTS ("Can you help me with Python?", "Guide me")
        # =====================================================================
        if intent == CommunicativeIntent.ASSISTANCE_REQUEST:
            target = primary_entity or "your task"
            return (
                f"I would be glad to help you with {target}! "
                f"What specific problem or concept are you working on right now?"
            )

        # =====================================================================
        # 12. EXPLICIT CONCEPT EXPLANATION REQUESTS ("Can you explain Python loops?")
        # =====================================================================
        if intent == CommunicativeIntent.EXPLANATION_REQUEST:
            concept = primary_entity or "this concept"
            c_low = concept.lower()

            if "loop" in c_low or "python loop" in c_low:
                return (
                    "In Python, loops allow you to repeat a block of code multiple times without rewriting it. "
                    "There are two main types:\n"
                    "1. **for loops**: Iterate over a sequence (like a list, string, or range).\n"
                    "2. **while loops**: Continue running as long as a boolean condition remains True.\n\n"
                    "Would you like to look at a simple code snippet showing the difference?"
                )
            if "entropy" in c_low:
                return (
                    "In physics and information theory, **entropy** measures the degree of disorder, randomness, "
                    "or uncertainty in a system. The higher the entropy, the less predictable the state of the system is. "
                    "In everyday terms, think of a tidy desk that naturally gets cluttered over time without continuous effort! "
                    "Would you like to explore thermodynamic entropy or information entropy?"
                )
            if "gradient descent" in c_low:
                return (
                    "**Gradient Descent** is an optimization algorithm used to train machine learning models. "
                    "It works like walking down a foggy mountain: at each step, you feel the steepest downward slope "
                    "and take a step in that direction until you reach the lowest valley (minimum loss). "
                    "Would you like to see how the learning rate controls step size?"
                )
            if "photosynthesis" in c_low or "photosynthesis" in analysis.clean_text:
                return (
                    "Photosynthesis is vital for life on Earth because plants transform sunlight into "
                    "chemical energy and produce oxygen, sustaining ecosystems and food chains."
                )
            if "recursion" in c_low:
                return (
                    "**Recursion** is a programming technique where a function solves a problem by calling itself "
                    "with smaller sub-problems until it hits a simple base case. Think of Russian nesting dolls: "
                    "you open each doll until you reach the smallest, solid one inside! Would you like a simple example?"
                )

            # Grounded knowledge extraction for arbitrary concepts
            if kb:
                eng = kb.get("english_knowledge", {})
                defs = eng.get("definitions", {})
                rels = eng.get("relations", [])
                for subj, d in defs.items():
                    if c_low in subj.lower():
                        return (
                            f"**{subj.capitalize()}** refers to {d}. In our knowledge structure, it connects with "
                            f"key principles to enable problem-solving. Would you like a practical example?"
                        )
                for r in rels:
                    if c_low == r.get("subject", "").lower():
                        return (
                            f"**{concept.capitalize()}** {r.get('predicate')} {r.get('object_val')}. "
                            f"It plays a core role in how systems function. Would you like to explore how it applies in practice?"
                        )

            # Consult Socratic tutor for rich conceptual scaffolding & analogies
            socratic_res = global_socratic_tutor.generate_socratic_response(
                concept, user_level=state.user_profile.get("experience_level", "beginner")
            )
            if socratic_res:
                return socratic_res

            return (
                f"**{concept.capitalize()}** is an important concept. It serves as a foundational component "
                f"that provides structured principles and practical utility. What specific aspect of {concept} "
                f"would you like to explore deeper?"
            )

        # =====================================================================
        # 13. CLARIFICATION REQUESTS ("What do you mean?", "Could you clarify?")
        # =====================================================================
        if intent == CommunicativeIntent.CLARIFICATION_REQUEST:
            return (
                "Let me put it in simpler, everyday terms: the core idea is that we want to keep things "
                "intuitive and practical rather than overly complex. Does that clarify things a bit better?"
            )

        # =====================================================================
        # 14. CAPABILITY & IDENTITY QUERIES ("Can you speak English?", "Who are you?")
        # =====================================================================
        if intent == CommunicativeIntent.CAPABILITY_QUERY:
            return (
                "Yes, I can communicate in English! I understand grammar, vocabulary, "
                "conversational context, and how words connect to form sentences. "
                "What would you like to talk about or explore?"
            )

        if intent == CommunicativeIntent.SYSTEM_IDENTITY_QUERY:
            return (
                "I am Genesis (formerly AURA), an autonomous universal intelligence and continuous learning system. "
                "I formulate hypotheses, conduct research, verify facts, explore concepts across diverse domains, "
                "and build my own grounded memory. Everything I discuss is rooted in what I have learned, "
                "and I love chatting naturally with humans to exchange ideas. What would you like to explore today?"
            )

        # =====================================================================
        # 15. DEFAULT CONVERSATIONAL CONTINUATION
        # =====================================================================
        # Check if user asked an open conversational question
        if analysis.raw_text.endswith("?"):
            if state.current_topic and state.current_topic != "general_chat":
                return global_nlg_realizer.realize_follow_up(state.current_topic, analysis, state, kb)
            return (
                "That's a thoughtful question! From an autonomous perspective, it often comes down to how "
                "the key principles and context interact. What are your thoughts on it?"
            )

        # For conversational statements / shared thoughts
        if intent == CommunicativeIntent.USER_SELF_DISCLOSURE and state.current_topic and state.current_topic != "general_chat":
            return global_nlg_realizer.realize_user_self_disclosure(state.current_topic, analysis, state)

        if state.current_topic and state.current_topic != "general_chat":
            return (
                f"I appreciate you sharing your perspective on {state.current_topic}. "
                "How do you see that developing, or what would you like to explore next?"
            )

        return (
            "I'm following along! What thoughts or ideas do you have on this?"
        )


# Global singleton response planner
global_response_planner = ResponsePlanner()
