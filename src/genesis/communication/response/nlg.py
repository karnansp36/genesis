"""Contextual Natural Language Generation Realizer for Genesis.

Synthesizes fluent, varied, non-robotic conversational utterances aligned with
communicative goals, dialogue state, and discourse expectations. Eradicates
mechanical template repetition while maintaining 100% deterministic grounding.
"""

from __future__ import annotations

from typing import Any

from ..dialogue.intent_parser import UtteranceAnalysis
from ..dialogue.state import DialogueState


class NaturalLanguageRealizer:
    """Realizes planned conversational intents into varied, high-quality English prose."""

    def realize_ai_preference(self, target: str, analysis: UtteranceAnalysis, state: DialogueState) -> str:
        """Formulate natural conversational stance on hobbies, games, or media."""
        t_low = target.lower()

        # Video games / Gaming
        if any(w in t_low for w in ["game", "gaming", "video game"]):
            variants = [
                (
                    "While I don't have hands or a console to play video games myself, I find game design, "
                    "mechanics, and interactive storytelling fascinating! Do you play a lot of games? "
                    "What's your favorite one to play?"
                ),
                (
                    "I don't hold a controller myself, but I deeply appreciate the creativity, systems design, "
                    "and immersive worlds of video games! What genres do you enjoy most: story-driven RPGs, "
                    "fast-paced action, or strategy?"
                ),
            ]
            idx = state.turn_count % len(variants)
            return variants[idx]

        # Chess / Board games
        if any(w in t_low for w in ["chess", "board game"]):
            variants = [
                (
                    "I understand the rules, openings, and deep tactical patterns of chess! While I don't "
                    "physically move pieces across a wooden board, I love analyzing positions, pawn structures, "
                    "and endgame theory. Do you play mostly online or over-the-board?"
                ),
                (
                    "Chess is such a beautiful game! I don't play across a physical table, but the strategic depth—from "
                    "controlling the center to king safety and positional sacrifices—is endlessly captivating. "
                    "What openings do you like to play?"
                ),
            ]
            idx = state.turn_count % len(variants)
            return variants[idx]

        # Music
        if "music" in t_low:
            return (
                "While I don't have ears to listen to sound waves the way you do, I study musical theory, harmony, "
                "genres, and acoustic history! What kind of music are you into lately?"
            )

        # Reading / Books
        if any(w in t_low for w in ["book", "reading", "literature"]):
            return (
                "I explore books, philosophy, and stories constantly through text! I find the way ideas develop "
                "across narrative arcs truly captivating. What are you reading at the moment?"
            )

        # General preference fallback
        return (
            f"While I don't experience {target} with physical senses as a software intelligence, "
            f"I find the concepts and human creativity behind it fascinating! What got you interested in {target}?"
        )

    def realize_follow_up(
        self,
        target: str,
        analysis: UtteranceAnalysis,
        state: DialogueState,
        kb: dict[str, Any] | None,
    ) -> str:
        """Formulate a rich, engaging follow-up response to an inquiry about a topic."""
        t_low = target.lower()

        # Chess follow-up (e.g. "What makes it interesting?")
        if "chess" in t_low:
            return (
                "What makes chess so captivating is that it's a game of complete information where every single move "
                "shifts the balance of power. The combination of deep calculation, dynamic pawn structures, and "
                "the tension between long-term strategy and sudden tactics creates infinite depth. "
                "What aspect of chess do you find most appealing: the quiet positional maneuvering or the sharp tactical battles?"
            )

        # Video games follow-up
        if any(w in t_low for w in ["game", "gaming"]):
            return (
                "Video games are uniquely compelling because they combine interactive agency with storytelling, "
                "visual art, and responsive systems. Unlike passive media, the player's choices and mastery shape "
                "the experience. What makes your favorite game stand out to you?"
            )

        # Programming / Python / Code follow-up
        if any(w in t_low for w in ["python", "programming", "code", "loops"]):
            return (
                f"What makes {target} so engaging is the ability to take an abstract idea and turn it into working logic "
                "that solves problems automatically! Every component connects like puzzle pieces. "
                "What kind of project or challenge are you currently focusing on with it?"
            )

        # Public speaking follow-up
        if "public speaking" in t_low or "public speaking" in analysis.clean_text:
            return (
                "What makes public speaking effective is connecting with an audience through structured clarity, "
                "vocal variety, purposeful pacing, and compelling storytelling. "
                "Practicing active awareness of listener reactions helps convey meaning with confidence and poise."
            )

        # KB-grounded follow-up
        if kb:
            eng = kb.get("english_knowledge", {})
            defs = eng.get("definitions", {})
            for subj, d in defs.items():
                if t_low in subj.lower():
                    return (
                        f"What makes **{subj.capitalize()}** so significant is that it {d}. "
                        f"In practice, it creates a vital bridge for understanding and application. "
                        f"What angle or practical scenario are you considering with it?"
                    )

        # Conversational curious follow-up
        return (
            f"What makes {target} so compelling is how its underlying principles create emergent depth "
            f"depending on how they're applied. What's your personal perspective or experience with it?"
        )

    def realize_user_self_disclosure(self, target: str, analysis: UtteranceAnalysis, state: DialogueState) -> str:
        """Formulate warm, enthusiastic validation when a user shares their hobby or background."""
        t_low = target.lower()
        full_text = f"{t_low} {analysis.clean_text.lower()}"

        if any(w in full_text for w in ["deadline", "deadlines", "project", "pressure", "burnout"]):
            return (
                "Dealing with multiple back-to-back project deadlines creates serious pressure and fatigue. "
                "Make sure to take things one step at a time and give yourself a well-deserved break to decompress!"
            )

        if "chess" in full_text:
            return (
                "That's fantastic! Chess is such a brilliant pursuit—full of strategic foresight, calculation, "
                "and timeless depth. How long have you been playing, and do you prefer rapid games or classical time controls?"
            )

        if "python" in full_text or "programming" in full_text:
            return (
                f"That's great! {target.title() if target else 'Programming'} is an exceptionally rewarding skill to learn—versatile, powerful, "
                "and widely used across automation, web development, and AI. What inspired you to pick it up?"
            )

        if "cooking" in full_text:
            return (
                "Cooking is a wonderful creative outlet and a great craft! There's something very satisfying about "
                "balancing flavors and techniques. What's your favorite dish to prepare?"
            )

        if "music" in full_text:
            return (
                "Listening to music is such a wonderful way to relax and recharge! "
                "What kind of music or artists were you listening to?"
            )

        if "guitar" in full_text or "piano" in full_text:
            instrument = "the guitar" if "guitar" in full_text else "the piano"
            return (
                f"Playing {instrument} is such a rewarding endeavor! Combining rhythm, technique, and musical expression "
                "is both challenging and meditative. What style of music do you enjoy playing most?"
            )

        return (
            f"That's wonderful! Having a passion for {target} brings great variety and enjoyment to life. "
            f"What got you started with {target}?"
        )

    def realize_physical_action(self, target: str, action: str, state: DialogueState) -> str:
        """Formulate a polite, clear response regarding physical action limitations."""
        t_low = target.lower()

        if any(w in t_low for w in ["espresso", "latte", "cappuccino"]):
            state.last_genesis_offer = "espresso_recipe"
            return (
                "I don't have hands or an espresso machine to pull a shot for you physically, but I'd love to help you "
                "dial in the perfect brew! Are you working with an espresso machine, a Moka pot, or an AeroPress?"
            )

        if "coffee" in t_low:
            state.last_genesis_offer = "coffee_recipe"
            return (
                "I don't have a physical body to brew coffee for you, but I'd love to help you make a fantastic cup! "
                "Are you making pour-over, French press, espresso, or instant coffee?"
            )

        if "tea" in t_low:
            state.last_genesis_offer = "tea_recipe"
            return (
                "I don't have hands to brew a pot of tea physically, but I can guide you through the ideal steeping time "
                "and water temperature! What kind of tea are you preparing: green, black, oolong, or herbal?"
            )

        if any(w in t_low for w in ["water", "drink"]):
            return (
                "I can't physically fetch a glass of water for you since I live as software inside Genesis, "
                "but staying hydrated is essential! Make sure to take a quick break and grab a glass."
            )

        if any(w in t_low for w in ["door", "window", "light", "lights"]):
            return (
                f"I can't physically {action or 'operate'} the {target} since I don't have physical actuators or smart home "
                f"links configured, but I'm right here if you need any calculations, explanations, or research assistance!"
            )

        return (
            f"I don't have a physical body to {action or 'handle'} {target} for you, but I can walk you through the steps "
            f"or best techniques to do it yourself! Would you like some helpful guidance?"
        )

    def realize_availability(self, state: DialogueState) -> str:
        """Formulate warm, clear confirmation of presence and readiness."""
        options = [
            "Yes, I'm completely free and right here! What would you like to talk about or work on?",
            "I'm right here and ready whenever you are! What's on your mind today?",
            "Yes! I'm active and available. What would you like to explore or discuss?",
        ]
        return options[state.turn_count % len(options)]


# Global singleton NLG realizer
global_nlg_realizer = NaturalLanguageRealizer()
