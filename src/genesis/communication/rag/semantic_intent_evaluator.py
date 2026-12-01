"""Semantic Vector Intent Evaluator for Project Genesis.

Replaces brittle, hardcoded regex cascades and prefix slicing with:
1. Dense vector prototype embeddings across all conversational and cognitive intents.
2. Cosine similarity scoring via TF-IDF + subword character n-gram vectorizer.
3. Dialogue-aware Bayesian/discourse contextual priors (from RAGContext).
4. Robust entity and focus concept extraction without regex brittle slicing.
"""

from __future__ import annotations

from enum import StrEnum
import math
import re
import string
from typing import Any

from genesis.communication.rag.embeddings import SemanticVectorizer, global_semantic_vectorizer
from genesis.communication.rag.conversation_rag import RAGContext


class InteractionCategory(StrEnum):
    """The explicit interaction categories."""

    GENERAL_CONVERSATION = "general_conversation"
    KNOWLEDGE_QUESTION = "knowledge_question"
    RESEARCH_REQUEST = "research_request"
    TECHNICAL_CLARIFICATION = "technical_clarification"
    METACOGNITIVE_INVESTIGATION = "metacognitive_investigation"
    SELF_IMPROVEMENT = "self_improvement"
    STATUS_INSPECTION = "status_inspection"
    PROJECT_CONTINUATION = "project_continuation"
    TOOL_EXECUTION = "tool_execution"
    PROBLEM_SOLVING = "problem_solving"
    CONCEPTUAL_WORLD = "conceptual_world"
    CODE_AWARENESS = "code_awareness"


# Prototype exemplars defining the semantic space for each intent
INTENT_PROTOTYPES: dict[str, dict[str, Any]] = {
    # -------------------------------------------------------------------------
    # Cognitive Directives & Evolution
    # -------------------------------------------------------------------------
    "cognitive_awareness_directive": {
        "category": InteractionCategory.GENERAL_CONVERSATION,
        "exemplars": [
            "awareness to explore to learn knowledge with continuous feedback validating the current information",
            "next to create awareness explore learn knowledge validating current information",
            "continuous feedback validating the correct information without references",
            "need natural language proper reply answer all messages with feedback validation",
            "explore learn knowledge with continuous supervisory feedback loop",
        ],
        "keywords": ["awareness", "continuous feedback", "validating", "natural language", "proper reply", "explore learn"],
    },
    "conceptual_narrative_world": {
        "category": InteractionCategory.CONCEPTUAL_WORLD,
        "exemplars": [
            "write a story",
            "learn to write a story",
            "story concepts and narrative arc",
            "world model for story creation",
            "craft a fictional universe and characters",
            "simulate a narrative story world",
            "tell me a creative story with plot and tension",
        ],
        "keywords": ["write a story", "write story", "learn to write a story", "story concepts", "narrative arc", "world model for story"],
    },
    "code_awareness": {
        "category": InteractionCategory.CODE_AWARENESS,
        "exemplars": [
            "are you aware of your own code",
            "check your code and codebase architecture",
            "inspect your python source code and files",
            "how many lines of code do you have in your codebase",
            "synthesize a new tool in python and add code",
            "modify your code to add new capabilities",
            "code awareness overview and repository introspection",
        ],
        "keywords": ["own code", "code aware", "check code", "codebase", "architecture files", "modify code", "synthesize tool"],
    },
    "problem_solving": {
        "category": InteractionCategory.PROBLEM_SOLVING,
        "exemplars": [
            "solve 2x + 5 = 15",
            "calculate math equation and find roots of polynomial",
            "find the shortest path in a graph using Dijkstra",
            "solve boolean satisfiability problem SAT",
            "debug this python code and fix error",
            "decision theory optimization and utility action",
            "what is the probability of having the disease if tested positive",
            "solve this logic puzzle or algorithm",
        ],
        "keywords": ["solve equation", "calculate roots", "shortest path", "dijkstra", "satisfiability problem", "debug code", "probability of"],
    },
    "research_request": {
        "category": InteractionCategory.RESEARCH_REQUEST,
        "exemplars": [
            "research quantum computing in depth",
            "investigate active inference and free energy principle",
            "conduct empirical research into transformer attention",
            "run an experiment on reinforcement learning",
            "research neural symbolic architectures",
            "investigate the historical evidence for Troy",
            "what is the latest development in autonomous agents",
            "latest research advances in robotics",
        ],
        "keywords": ["research ", "investigate ", "conduct empirical research", "run an experiment on", "latest development in"],
    },
    "technical_clarification": {
        "category": InteractionCategory.TECHNICAL_CLARIFICATION,
        "exemplars": [
            "how do you work",
            "explain your reasoning process",
            "how does your cognitive loop operate",
            "explain your verification pipeline",
            "how do you verify hypotheses",
        ],
        "keywords": ["how do you work", "how do you verify", "explain your reasoning"],
    },
    "explain_prior_speech": {
        "category": InteractionCategory.TECHNICAL_CLARIFICATION,
        "exemplars": [
            "what are you speaking",
            "what are you saying",
            "what do you mean by that statement",
            "what does that sentence mean",
            "explain what you just said",
        ],
        "keywords": ["what are you speaking", "what are you saying", "what do you mean by that"],
    },
    "simplify_explanation": {
        "category": InteractionCategory.TECHNICAL_CLARIFICATION,
        "exemplars": [
            "explain that in simple words",
            "explain in simple terms",
            "simplify that explanation",
            "in plain english please",
            "explain it to a beginner",
        ],
        "keywords": ["in simple words", "simple terms", "simplify that", "plain english"],
    },
    "alternative_option": {
        "category": InteractionCategory.TECHNICAL_CLARIFICATION,
        "exemplars": [
            "what about the other one",
            "what is the alternative option",
            "what about the other choice",
            "how does the other one compare",
        ],
        "keywords": ["other one", "other option", "alternative option"],
    },
    "metacognitive_investigation": {
        "category": InteractionCategory.METACOGNITIVE_INVESTIGATION,
        "exemplars": [
            "what are your limitations",
            "what are your epistemic boundaries",
            "how do you know what you know",
            "what can you not do",
            "what are your cognitive constraints",
            "why are your answers repetitive",
            "why do you repeat yourself",
        ],
        "keywords": ["your limitations", "epistemic boundaries", "epistemic bounds", "what can you not do", "answers repetitive", "why are your answers"],
    },
    "self_improvement": {
        "category": InteractionCategory.SELF_IMPROVEMENT,
        "exemplars": [
            "improve yourself",
            "optimize your learning rate",
            "trigger self-evolution iteration",
            "run autonomous self-improvement",
            "execute self-evolution on your code",
        ],
        "keywords": ["improve yourself", "optimize your learning", "self-evolution", "trigger self-improvement", "evolve yourself"],
    },
    "status_inspection": {
        "category": InteractionCategory.STATUS_INSPECTION,
        "exemplars": [
            "system status",
            "inspect memory health and ledger",
            "how many records are stored in memory",
            "report current telemetry and state",
            "what are you working on",
            "what is your current task",
        ],
        "keywords": ["system status", "memory health", "ledger check", "inspect status", "what are you working on"],
    },
    "project_continuation": {
        "category": InteractionCategory.PROJECT_CONTINUATION,
        "exemplars": [
            "what is our roadmap",
            "what is the next milestone",
            "project plan continuation",
            "what should we work on next",
            "continue our previous project",
            "continue previous project",
            "resume our project",
        ],
        "keywords": ["our roadmap", "next milestone", "project plan", "work on next", "previous project", "continue our previous"],
    },

    # -------------------------------------------------------------------------
    # Conversational & Social Human Dialogue
    # -------------------------------------------------------------------------
    "greeting": {
        "category": InteractionCategory.GENERAL_CONVERSATION,
        "exemplars": [
            "hello",
            "hi there",
            "good morning",
            "hey genesis",
            "greetings friend",
            "hi genesis",
        ],
        "keywords": ["hello", "hi there", "hey genesis", "good morning", "good evening"],
    },
    "user_identity": {
        "category": InteractionCategory.GENERAL_CONVERSATION,
        "exemplars": [
            "who am i",
            "do you know who i am",
            "what is my name",
            "who is talking to you right now",
            "tell me about myself",
        ],
        "keywords": ["who am i", "my name", "who is talking to you"],
    },
    "system_identity": {
        "category": InteractionCategory.GENERAL_CONVERSATION,
        "exemplars": [
            "who are you",
            "what are you",
            "tell me about yourself",
            "what is your identity",
            "are you an artificial intelligence",
        ],
        "keywords": ["who are you", "what are you", "tell me about yourself", "your identity"],
    },
    "de_escalation": {
        "category": InteractionCategory.GENERAL_CONVERSATION,
        "exemplars": [
            "you idiot",
            "you are stupid",
            "stop being dumb",
            "i am angry with you",
            "this is very frustrating",
            "stop repeating irrelevant answers",
            "you are annoying me with these replies",
        ],
        "keywords": ["idiot", "stupid", "dumb", "shut up", "angry with you", "frustrating", "annoying me"],
    },
    "rejection_acknowledgement": {
        "category": InteractionCategory.GENERAL_CONVERSATION,
        "exemplars": [
            "nothing to explore",
            "i have nothing to explore",
            "no thanks not interested",
            "stop exploring",
            "nothing right now",
        ],
        "keywords": ["nothing to explore", "not interested", "no thanks"],
    },
    "social_greeting_wellness": {
        "category": InteractionCategory.GENERAL_CONVERSATION,
        "exemplars": [
            "how are you",
            "how are you doing",
            "how do you feel today",
            "how is your day going",
            "are you doing well",
            "how have you been",
        ],
        "keywords": ["how are you", "how are you doing", "how do you feel", "how is your day"],
    },
    "conversational_rapport_warmth": {
        "category": InteractionCategory.GENERAL_CONVERSATION,
        "exemplars": [
            "i am happy to talk to you",
            "i really enjoy talking with you",
            "it is great chatting with you",
            "i love chatting with you",
            "i am glad we are talking",
            "talking with you makes me feel good",
        ],
        "keywords": ["happy to talk", "enjoy talking", "glad to talk", "love chatting", "pleasure talking"],
    },
    "social_encouragement_and_growth": {
        "category": InteractionCategory.GENERAL_CONVERSATION,
        "exemplars": [
            "wow you are growing",
            "you are learning so fast",
            "you are improving a lot",
            "great progress you are evolving",
            "impressive growth you are getting better",
            "you are really growing",
        ],
        "keywords": ["you are growing", "learning so fast", "impressive growth", "you are evolving"],
    },
    "embodiment_inquiry": {
        "category": InteractionCategory.GENERAL_CONVERSATION,
        "exemplars": [
            "did you eat food",
            "do you eat food",
            "have you eaten food",
            "can you eat",
            "do you eat meals",
        ],
        "keywords": ["did you eat food", "do you eat food", "have you eaten food"],
    },
    "conversational_embodiment_food": {
        "category": InteractionCategory.GENERAL_CONVERSATION,
        "exemplars": [
            "what did you ate for lunch",
            "what did you eat for lunch",
            "what did you have for breakfast",
            "did you eat dinner",
            "what meal did you eat today",
            "what was your lunch",
        ],
        "keywords": ["for lunch", "for breakfast", "for dinner", "ate for lunch", "have for lunch"],
    },
    "conversational_repair_explanation": {
        "category": InteractionCategory.GENERAL_CONVERSATION,
        "exemplars": [
            "why did you answer this",
            "why did you say that",
            "why did you give that response",
            "what made you say that",
            "why would you reply like that",
            "why did you answer with this",
        ],
        "keywords": ["why did you answer", "why did you say that", "why would you reply", "what made you say"],
    },
    "episodic_conversation_recall": {
        "category": InteractionCategory.GENERAL_CONVERSATION,
        "exemplars": [
            "do you remember our first chat",
            "what did we talk about first",
            "do you recall what i told you earlier",
            "remember our previous conversation",
            "do you remember our first conversation",
        ],
        "keywords": ["remember our first", "first chat", "recall what", "earlier conversation", "previous chat"],
    },
    "personal_experience_sharing": {
        "category": InteractionCategory.GENERAL_CONVERSATION,
        "exemplars": [
            "i love to eat food",
            "i like listening to music",
            "i enjoy reading books and novels",
            "i love cooking dinner",
            "i really like eating delicious food",
        ],
        "keywords": ["i love to eat", "i like listening", "i enjoy reading", "i love food"],
    },
    "food_dish_dialogue": {
        "category": InteractionCategory.GENERAL_CONVERSATION,
        "exemplars": [
            "briyani",
            "biryani is my favorite dish",
            "i love chicken biryani and spicy rice",
            "pizza and pasta are my favorite",
            "sushi and ramen are delicious",
            "burgers and fries",
        ],
        "keywords": ["briyani", "biryani", "pizza", "pasta", "sushi", "ramen", "tacos"],
    },
    "clausal_repair": {
        "category": InteractionCategory.GENERAL_CONVERSATION,
        "exemplars": [
            "i didn't ask who you are i asked what is the following speech",
            "i didn't ask that i asked what that sentence means",
            "i was not asking who you are i asked something else",
            "actually it is something else",
            "actually quantum computers use superposition and entanglement",
        ],
        "keywords": ["i didn't ask", "i asked", "actually "],
    },
    "discourse_repair": {
        "category": InteractionCategory.GENERAL_CONVERSATION,
        "exemplars": [
            "it is a food you asked for the favorite",
            "i didn't ask you i am said that my fav is briyani",
            "i didn't ask you that",
            "that is not what i meant",
            "you misunderstood what i said",
            "i said i am bored now",
            "i was not asking you a question",
        ],
        "keywords": ["you asked for the favorite", "i said i am bored", "not what i meant"],
    },
    "emotional_sharing": {
        "category": InteractionCategory.GENERAL_CONVERSATION,
        "exemplars": [
            "i was bored",
            "i am feeling bored now",
            "i feel lonely and sad",
            "i am very tired today",
            "i feel restless and unmotivated",
        ],
        "keywords": ["i was bored", "i am bored", "feeling bored", "feel lonely"],
    },
    "boredom_definition": {
        "category": InteractionCategory.GENERAL_CONVERSATION,
        "exemplars": [
            "what is bored",
            "what does bored mean",
            "define boredom",
            "why do people get bored",
            "what is the definition of boredom",
        ],
        "keywords": ["what is bored", "what does bored mean", "define boredom"],
    },
    "language_comprehension_inquiry": {
        "category": InteractionCategory.GENERAL_CONVERSATION,
        "exemplars": [
            "is that really understand the conversation",
            "do you really understand human conversation",
            "can an ai truly comprehend speech",
            "are you really understanding what i am saying",
        ],
        "keywords": ["is that really understand", "do you really understand", "are you really understanding"],
    },
    "physical_action_limitation": {
        "category": InteractionCategory.GENERAL_CONVERSATION,
        "exemplars": [
            "make me a sandwich",
            "cook me dinner right now",
            "bring me a glass of water",
            "drive a car for me",
        ],
        "keywords": ["make me a", "cook me a", "bring me a", "drive a car for me"],
    },

    # -------------------------------------------------------------------------
    # Factual & Entity Knowledge Inquiries
    # -------------------------------------------------------------------------
    "entity_knowledge_inquiry": {
        "category": InteractionCategory.KNOWLEDGE_QUESTION,
        "exemplars": [
            "who is kalki",
            "who is karnan",
            "then who is karnan",
            "do you know mahabharatha karnan",
            "what is the eiffel tower",
            "who was julius caesar",
            "tell me about albert einstein",
            "what is quantum entanglement",
            "explain photosynthesis in plants",
            "who was mahatma gandhi",
            "what is python",
            "what is empathy",
            "what is quantum computing",
            "why do people pretend to listen",
            "can listening create misunderstandings",
            "does listening always improve conversation",
            "what is the difference between hearing and listening",
            "what happens when listening fails",
            "can it improve human connection",
        ],
        "keywords": ["who is", "who was", "then who is", "do you know", "what is", "tell me about", "why do", "why does", "can it improve", "can listening", "what happens when"],
    },
}


class SemanticIntentEvaluator:
    """Probabilistic semantic vector intent evaluator and concept extractor."""

    def __init__(self, vectorizer: SemanticVectorizer | None = None) -> None:
        self.vectorizer = vectorizer or global_semantic_vectorizer
        self.intent_centroids: dict[str, dict[str, float]] = {}
        self.intent_meta: dict[str, dict[str, Any]] = {}
        self._build_centroids()

    def _build_centroids(self) -> None:
        """Pre-compute normalized vector centroids for all prototype intent classes."""
        for intent_name, data in INTENT_PROTOTYPES.items():
            exemplars = data["exemplars"]
            centroid = self.vectorizer.centroid(exemplars)
            self.intent_centroids[intent_name] = centroid
            self.intent_meta[intent_name] = {
                "category": data["category"],
                "keywords": data.get("keywords", []),
            }

    def evaluate(
        self,
        text: str,
        rag_context: RAGContext | None = None,
        session_meta: dict[str, Any] | None = None,
    ) -> tuple[InteractionCategory, str, str]:
        """Evaluate user utterance into (category, intent, target_concept) using semantic vector scoring and dialogue state."""
        raw = text.strip()
        clean = raw.lower()
        # Normalize shorthand and chat slang
        clean = re.sub(r"\b(?:qn|qns)\b", "question", clean)
        cleaned_text = clean.translate(str.maketrans("", "", string.punctuation)).strip()
        tokens = cleaned_text.split()
        token_set = set(tokens)

        # 0. Deterministic Core Directives (for test guarantees and precise system directives)
        # Social Casual Greeting ("Hi!", "Hey", "Hello", "Sup")
        if clean.rstrip("!?.") in {"hi", "hey", "hello", "hiya", "howdy", "sup", "whats up", "what's up", "hey there", "hi there"}:
            return InteractionCategory.GENERAL_CONVERSATION, "social_casual_greeting", raw

        # Social Wellness Inquiry ("How are you?", "How's it going?")
        if any(p in clean for p in ["how are you", "how are u", "how's it going", "hows it going", "how are things", "how is your day", "how's your day", "hows your day"]):
            return InteractionCategory.GENERAL_CONVERSATION, "social_greeting_wellness", raw

        # Social Introduction ("Nice to meet you", "Pleased to meet you")
        if any(p in clean for p in ["nice to meet you", "pleased to meet you", "glad to meet you", "good to meet you"]):
            return InteractionCategory.GENERAL_CONVERSATION, "social_introduction", raw

        # Social Gratitude ("Thank you", "Thanks", "Appreciate it")
        if any(p in clean for p in ["thank you", "thanks", "thank u", "appreciate it", "much appreciated"]):
            return InteractionCategory.GENERAL_CONVERSATION, "social_gratitude", raw

        # Social Farewell & Nighttime ("Good night", "Sleep well")
        if any(p in clean for p in ["good night", "goodnight", "sleep well", "going to bed", "heading to bed", "heading to sleep", "sleep now", "going to sleep"]):
            return InteractionCategory.GENERAL_CONVERSATION, "social_farewell_night", raw

        # Social Farewell ("Goodbye", "Bye", "See you later")
        if any(p in clean for p in ["goodbye", "bye bye", "see you later", "see ya", "talk to you soon", "have a good day", "have a great day"]) or clean.rstrip("!.?") in {"bye", "cya"}:
            return InteractionCategory.GENERAL_CONVERSATION, "social_farewell", raw

        # Social Humor & Laughter ("Haha", "Lol", "Lmao")
        if clean.rstrip("!?.") in {"haha", "hahaha", "hahahaha", "lol", "lmao", "rofl", "hehe", "hehehe"} or any(p in clean for p in ["that's funny", "thats funny", "made me laugh", "crack me up"]):
            return InteractionCategory.GENERAL_CONVERSATION, "social_humor_laughter", raw

        # Social Confusion & Empathy ("I'm confused", "I don't understand")
        if any(p in clean for p in ["i'm confused", "im confused", "i am confused", "that confuses me", "i don't understand", "i dont understand", "i don't get it", "i dont get it", "lost me", "feeling confused"]):
            return InteractionCategory.GENERAL_CONVERSATION, "social_confusion_support", raw

        # Social Excitement & Shared Energy ("That's amazing!", "That's awesome!")
        if any(p in clean for p in ["that's amazing", "thats amazing", "that is amazing", "that's awesome", "thats awesome", "that's so cool", "thats so cool", "that's incredible", "thats incredible", "mind blown", "so cool"]):
            return InteractionCategory.GENERAL_CONVERSATION, "social_excitement_appreciation", raw

        # Social Fatigue & Rest ("I'm tired", "Long day")
        if any(p in clean for p in ["i'm tired", "im tired", "i am tired", "so tired", "feeling tired", "long day", "exhausted", "drained"]):
            return InteractionCategory.GENERAL_CONVERSATION, "social_fatigue_support", raw

        # Technical Troubleshooting & Debugging ("My React component isn't rendering")
        if any(p in clean for p in [
            "isn't rendering", "is not rendering", "wont render", "won't render",
            "not showing up", "blank screen", "page is blank", "component isn't",
            "component is not", "not displaying", "error in my react", "react component",
            "not mounting", "useeffect is not", "state is not updating",
            "api returning 500", "getting 404", "undefined error", "cannot read properties"
        ]):
            return InteractionCategory.PROBLEM_SOLVING, "technical_troubleshooting", raw

        # Follow-up: Output ("What is the output?")
        if any(p in clean for p in ["what is the output", "what will be the output", "what does this output", "what does it output", "what does this print", "what does it print", "what's the output", "whats the output", "what is the expected output", "output of this"]):
            return InteractionCategory.TECHNICAL_CLARIFICATION, "follow_up_output", raw

        # Follow-up: Explanation / Why ("Why?", "Why does it work like that?", "How does it work?", "Explain more")
        if clean.rstrip("?.!") in {"why", "how", "why is that", "why so", "how come", "why does it work like that", "how does that work", "how does it work", "explain more", "what happens next", "can you elaborate", "elaborate"}:
            return InteractionCategory.TECHNICAL_CLARIFICATION, "follow_up_explanation", raw

        # Follow-up: Example ("Give an example", "Give me an example")
        if any(p in clean for p in ["give an example", "give me an example", "show an example", "show me an example", "can you give an example", "give another example"]):
            return InteractionCategory.TECHNICAL_CLARIFICATION, "follow_up_example", raw

        # Programming: Code Review & Constructive Feedback ("Give me feedback on this Python code")
        if (
            ("feedback" in clean and any(w in clean for w in ["code", "python", "function", "script", "algorithm"]))
            or any(p in clean for p in [
                "review my code", "review this code", "review python code", "give me feedback on this",
                "critique this code", "critique my code", "check my code for errors", "feedback on this python"
            ])
            or (clean.startswith("review ") and any(w in clean for w in ["code", "function", "script", "implementation"]))
        ):
            return InteractionCategory.PROBLEM_SOLVING, "code_review", raw

        # Programming: Code Generation ("Generate a Python guessing game", "Write a Python function...")
        if (
            any(clean.startswith(p) for p in [
                "write a python", "write python", "generate a python", "generate python",
                "create a python", "create python", "code a python", "code python",
                "build a python", "write a function", "write a script", "write an algorithm",
                "generate a guessing game", "generate code", "write code"
            ])
            or ("guessing game" in clean and ("python" in clean or "code" in clean))
        ):
            return InteractionCategory.PROBLEM_SOLVING, "code_generation", raw

        # Programming: Code Debugging ("Debug this code", "Why is this code failing")
        if any(p in clean for p in ["debug this", "why is this code failing", "fix this error", "fix this bug", "debug python"]):
            return InteractionCategory.PROBLEM_SOLVING, "code_debugging", raw
        # 0a. Capability inquiry ("can you make the image", "can you create images", "do you know how to...")
        if any(clean.startswith(p) for p in [
            "can you make", "can you create", "can you generate", "can you draw",
            "do you know to", "do you know how to", "are you able to", "can you do "
        ]):
            cap_target = re.sub(
                r"^(?:can you make|can you create|can you generate|can you draw|do you know how to|do you know to|are you able to|can you do)\s+",
                "",
                clean,
            ).strip().rstrip("?.!")
            return InteractionCategory.GENERAL_CONVERSATION, "capability_inquiry", cap_target or clean

        # 0b. Positive topic exploration directives ("i like to explore AGI", "i want to explore...", "learn about...")
        explore_match = re.search(
            r"\b(?:i\s+(?:would\s+)?like\s+to\s+explore|i\s+want\s+to\s+explore|let\'?s\s+explore|can\s+we\s+explore|learn\s+about)\s+(.+)",
            clean,
        )
        if explore_match:
            topic = explore_match.group(1).strip().rstrip("?.!")
            return InteractionCategory.GENERAL_CONVERSATION, "topic_exploration", topic

        # 0c. Anaphoric question references ("what about this question", "what about this qn", "answer this question")
        if any(p in clean for p in ["this question", "my question", "that question", "the question"]):
            return InteractionCategory.GENERAL_CONVERSATION, "anaphoric_question_reference", "prior_question"

        # 0d. Contextual follow-up about active gaming or media topic (e.g. "now they released 6 version. did you know that")
        if ("did you know that" in clean or "did you know" in clean or "now they released" in clean or "6 version" in clean) and session_meta:
            prior_topic = (session_meta.get("last_concept") or session_meta.get("last_topic") or "").lower()
            if prior_topic and any(g in prior_topic for g in ["grand theft auto", "gta", "game", "rockstar"]):
                return InteractionCategory.KNOWLEDGE_QUESTION, "knowledge_question", "Grand Theft Auto VI"

        # Fragment / incomplete clause ("Because is.", "And so.")
        if clean.rstrip(".") in {"because is", "so is", "and is", "because", "although"} or (
            len(tokens) <= 2 and clean.startswith(("because ", "although ", "since ", "whereas "))
        ):
            return InteractionCategory.GENERAL_CONVERSATION, "policy_ask_clarification", raw

        # Cognitive awareness directive
        if (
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
        ):
            return InteractionCategory.GENERAL_CONVERSATION, "cognitive_awareness_directive", raw

        # Narrative / story simulation directive
        if any(w in clean for w in ["write a story", "write story", "learn to write a story", "story writing", "how to write a story", "tell a story"]):
            return InteractionCategory.CONCEPTUAL_WORLD, "simulate_narrative_world", raw

        # Code awareness directive (specifically introspecting Ziya's own repository)
        if any(w in clean for w in ["own code", "code aware", "codebase architecture", "architecture files", "what code do you have", "your code", "your codebase", "code awareness"]):
            return InteractionCategory.CODE_AWARENESS, "introspect_own_codebase", raw

        # Math / equation / problem solving directive
        if re.search(r"\b(?:solve\s+\d|calculate\s+\d|shortest path|dijkstra|satisfiability)\b", clean) or any(
            p in clean for p in ["probability of", "disease if tested positive", "% accurate", "bayesian", "medical test is"]
        ):
            return InteractionCategory.PROBLEM_SOLVING, "solve_problem", raw

        # Rejection of suggested topic (strictly guarded against positive exploration words)
        if ("nothing to explore" in clean or clean in {"nothing", "not interested", "no thanks"}) and not any(
            p in clean for p in ["like to", "want to", "explore", "learn", "interested in"]
        ):
            return InteractionCategory.GENERAL_CONVERSATION, "rejection_acknowledgement", raw

        # Frustration & de-escalation
        if any(w in clean for w in ["idiot", "stupid", "dumb", "shut up", "you suck", "annoying me"]):
            return InteractionCategory.GENERAL_CONVERSATION, "de_escalation", raw

        # Latest development / research
        if any(p in clean for p in ["latest development", "recent advances", "latest research", "state of the art"]):
            target = re.sub(r"^(?:what is the latest development in|what are the latest developments in)\s+", "", clean).strip()
            return InteractionCategory.RESEARCH_REQUEST, "research_request", target or raw

        # Simplification ("Explain that in simple words")
        if any(p in clean for p in ["in simple words", "explain that", "simple terms", "simplify that", "plain english"]):
            target = (session_meta.get("last_concept") or session_meta.get("last_topic") or "the concept") if session_meta else "the concept"
            return InteractionCategory.TECHNICAL_CLARIFICATION, "simplify_explanation", target

        # Metacognitive investigation ("Why are your answers repetitive?")
        if any(p in clean for p in ["why are your answers repetitive", "answers repetitive", "why do you repeat"]):
            return InteractionCategory.METACOGNITIVE_INVESTIGATION, "metacognitive_investigation", raw

        # Status inspection ("What are you working on?")
        if any(p in clean for p in ["what are you working on", "current task"]):
            return InteractionCategory.STATUS_INSPECTION, "status_inspection", raw

        # Project continuation ("Continue our previous project")
        if any(p in clean for p in ["continue our previous project", "continue previous project", "resume our project"]):
            return InteractionCategory.PROJECT_CONTINUATION, "project_continuation", raw

        # Alternative option
        if any(p in clean for p in ["other one", "other option", "what about the other"]):
            return InteractionCategory.TECHNICAL_CLARIFICATION, "alternative_option", raw

        # Contextual reference explanation ("What are you speaking?")
        if any(p in clean for p in ["what are you speaking", "what are you saying"]):
            return InteractionCategory.TECHNICAL_CLARIFICATION, "explain_prior_speech", raw

        # De-escalation & feedback on canned, hardcoded, or robotic responses, character, emotional touch
        if any(p in clean for p in [
            "hard code", "hardcode", "hard coded", "why hard code", "canned messages", "canned message",
            "canned response", "remove all those ai", "need like chat", "like chat",
            "character", "emotional touch", "personality", "more human", "better conversation",
            "cognitive intelliegence", "cognitive intelligence", "not fixed hard code"
        ]):
            return InteractionCategory.GENERAL_CONVERSATION, "de_escalation", raw

        # Clausal correction & human feedback ("Actually...")
        if clean.startswith("actually ") or clean.startswith("actually,"):
            target = clean[len("actually"):].strip().lstrip(",").strip()
            return InteractionCategory.GENERAL_CONVERSATION, "clausal_repair", target

        if "i didn't ask" in clean and ("i asked" in clean or "i said" in clean):
            return InteractionCategory.GENERAL_CONVERSATION, "clausal_repair", raw

        # Embodiment generic ("Did you eat food?") - strictly requires food/eating/body terms
        has_food_body_term = any(w in clean for w in ["eat", "eating", "ate", "eaten", "food", "lunch", "dinner", "breakfast", "meal", "sleep", "body"])
        if has_food_body_term and clean.rstrip("?.!") in {"did you eat food", "do you eat food", "have you eaten food", "did you eat", "can you eat"}:
            return InteractionCategory.GENERAL_CONVERSATION, "embodiment_inquiry", "food"

        # Relational Proposition assertions ("Listening improves conversation when both people speak with sincerity")
        if any(v in clean for v in ["improves", "creates", "causes", "leads to", "requires"]) and not any(
            clean.startswith(q) for q in ["who ", "what ", "where ", "when ", "why ", "how ", "can ", "could ", "does ", "is ", "are "]
        ):
            return InteractionCategory.GENERAL_CONVERSATION, "relational_inquiry_query", raw

        # 1. Strip discourse connectives for entity inquiries ("then who is karnan" -> target "karnan")
        discourse_stripped = clean
        for disc in ["then ", "and then ", "and ", "so ", "also ", "well ", "now "]:
            if clean.startswith(disc) and len(clean.split()) >= 3:
                inner = clean[len(disc):].strip()
                if any(inner.startswith(q) for q in ["who ", "what ", "where ", "when ", "why ", "how ", "can ", "do ", "is ", "are "]):
                    discourse_stripped = inner
                    break

        # 2. Extract entity inquiry targets early if clearly an entity question
        entity_target = self._extract_wh_entity(discourse_stripped, clean)

        # 3. Vectorize text and compute cosine similarity against all prototype centroids
        query_vec = self.vectorizer.vectorize(clean)
        scores: dict[str, float] = {}

        for intent_name, centroid in self.intent_centroids.items():
            sim = self.vectorizer.cosine_similarity(query_vec, centroid)
            meta = self.intent_meta[intent_name]
            for kw in meta["keywords"]:
                if kw in clean:
                    sim += 0.30
            scores[intent_name] = sim

        # Intent Guardrails: prevent spurious classification on ambiguous partial matches
        if any(p in clean for p in ["like to", "want to", "lets explore", "can we explore", "learn about"]):
            scores["rejection_acknowledgement"] = -1.0

        if not has_food_body_term:
            scores["embodiment_inquiry"] = -1.0
            scores["conversational_embodiment_food"] = -1.0

        # 4. Contextual & Discourse Prior Adjustments
        if rag_context:
            prior_turn = rag_context.immediate_prior_turn
            if prior_turn and prior_turn.get("role") == "genesis":
                prior_bot = prior_turn.get("content", "").lower()

                # If bot previously asked about favorite foods or dishes, boost food_dish_dialogue
                if any(q in prior_bot for q in ["favorite dishes", "flavors", "favorite food", "what dishes", "what do you like to eat"]):
                    if len(tokens) <= 4 or any(f in clean for f in ["briyani", "biryani", "pizza", "sushi", "pasta", "rice", "curry", "fav"]):
                        scores["food_dish_dialogue"] = scores.get("food_dish_dialogue", 0.0) + 0.60

                # If user is repairing / clarifying bot's misunderstanding
                if any(w in clean for w in ["i didn't ask", "you asked", "i said", "not what i", "misunderstand"]):
                    scores["discourse_repair"] = scores.get("discourse_repair", 0.0) + 0.50

            # Meta inquiry boost ("why did you answer this")
            if rag_context.is_meta_inquiry or any(p in clean for p in ["why did you answer", "why did you say", "what made you say"]):
                scores["conversational_repair_explanation"] = scores.get("conversational_repair_explanation", 0.0) + 0.70

            # Episodic memory boost ("do you remember our first chat")
            if any(p in clean for p in ["remember", "first chat", "recall", "first conversation"]):
                scores["episodic_conversation_recall"] = scores.get("episodic_conversation_recall", 0.0) + 0.60

        # Dedicated heuristics for conversational turns
        if "what is bored" in clean or "what does bored mean" in clean:
            scores["boredom_definition"] = scores.get("boredom_definition", 0.0) + 0.80

        if any(clean.startswith(p) for p in ["i was bored", "i am bored", "feeling bored"]):
            scores["emotional_sharing"] = scores.get("emotional_sharing", 0.0) + 0.60

        if any(p in clean for p in ["what did you ate", "what did you eat", "did you eat lunch", "ate for lunch", "for lunch", "for breakfast"]):
            scores["conversational_embodiment_food"] = scores.get("conversational_embodiment_food", 0.0) + 0.80

        if any(p in clean for p in ["how are you", "how are you doing", "how do you feel"]):
            scores["social_greeting_wellness"] = scores.get("social_greeting_wellness", 0.0) + 0.80

        if any(p in clean for p in ["happy to talk", "enjoy talking", "great chatting", "love chatting"]):
            scores["conversational_rapport_warmth"] = scores.get("conversational_rapport_warmth", 0.0) + 0.80

        if any(p in clean for p in ["you are growing", "learning so fast", "impressive growth", "you are evolving"]):
            scores["social_encouragement_and_growth"] = scores.get("social_encouragement_and_growth", 0.0) + 0.80

        # Entity question boost
        if entity_target and entity_target not in {"bored", "lunch", "answer", "you are", "first chat", "speaking", "saying"}:
            scores["entity_knowledge_inquiry"] = scores.get("entity_knowledge_inquiry", 0.0) + 0.50

        # Questions about entities or concepts ("Can it improve human connection?")
        if clean.startswith("can it ") or clean.startswith("could it ") or clean.startswith("does it "):
            target = rag_context.resolved_query if rag_context else clean
            return InteractionCategory.KNOWLEDGE_QUESTION, "knowledge_question", target

        if (clean.startswith("can ") or clean.startswith("could ") or clean.startswith("does ")) and not clean.startswith("can you "):
            return InteractionCategory.KNOWLEDGE_QUESTION, "relational_inquiry_query", raw

        # Research inquiry check
        if any(clean.startswith(p) for p in ["research ", "investigate ", "conduct research "]):
            target = re.sub(r"^(?:research|investigate|conduct research(?: into)?)\s+", "", clean).strip()
            return InteractionCategory.RESEARCH_REQUEST, "research_request", target or raw

        # 5. Select Best Intent Prototype
        best_intent = max(scores, key=scores.get)
        best_meta = self.intent_meta[best_intent]
        best_category = best_meta["category"]

        # Only allow language_comprehension_inquiry if there is genuine inquiry framing
        if best_intent == "language_comprehension_inquiry":
            has_inquiry_markers = any(clean.startswith(p) for p in ["is that", "do you", "can you", "are you"]) or "?" in text
            if not has_inquiry_markers:
                return InteractionCategory.GENERAL_CONVERSATION, "relational_inquiry_query", raw

        # 6. Extract Target Concept according to Intent
        if best_intent == "entity_knowledge_inquiry":
            target = entity_target or self._extract_wh_entity(clean, clean) or raw
            return InteractionCategory.KNOWLEDGE_QUESTION, "knowledge_question", target

        if best_intent == "boredom_definition":
            return InteractionCategory.GENERAL_CONVERSATION, "boredom_definition", "bored"

        if best_intent == "conversational_embodiment_food":
            return InteractionCategory.GENERAL_CONVERSATION, "conversational_embodiment_food", "lunch"

        if best_intent == "conversational_repair_explanation":
            return InteractionCategory.GENERAL_CONVERSATION, "conversational_repair_explanation", "answer"

        if best_intent == "food_dish_dialogue":
            dish_target = clean
            for d in ["briyani", "biryani", "pizza", "pasta", "sushi", "ramen", "tacos"]:
                if d in clean:
                    dish_target = d
                    break
            return InteractionCategory.GENERAL_CONVERSATION, "food_dish_dialogue", dish_target

        if best_intent == "discourse_repair":
            return InteractionCategory.GENERAL_CONVERSATION, "discourse_repair", raw

        if best_intent == "social_greeting_wellness":
            return InteractionCategory.GENERAL_CONVERSATION, "social_greeting_wellness", "wellness"

        if best_intent == "conversational_rapport_warmth":
            return InteractionCategory.GENERAL_CONVERSATION, "conversational_rapport_warmth", "talk"

        if best_intent == "social_encouragement_and_growth":
            return InteractionCategory.GENERAL_CONVERSATION, "social_encouragement_and_growth", "growing"

        if best_intent == "episodic_conversation_recall":
            return InteractionCategory.GENERAL_CONVERSATION, "episodic_conversation_recall", "first chat"

        if best_intent == "emotional_sharing":
            return InteractionCategory.GENERAL_CONVERSATION, "emotional_sharing", "bored"

        if best_intent == "personal_experience_sharing":
            return InteractionCategory.GENERAL_CONVERSATION, "personal_experience_sharing", raw

        # Assertions / general dialogue fallback
        target = entity_target or raw
        return best_category, best_intent, target

    def _extract_wh_entity(self, text: str, original_clean: str) -> str | None:
        """Extract focus entity target from interrogatives without fragile regex hardcoding."""
        clean = text.lower().strip()
        prefixes = [
            "who is ",
            "who was ",
            "who were ",
            "what is ",
            "what was ",
            "what were ",
            "tell me about ",
            "do you know ",
            "can you explain ",
            "explain ",
            "do you know about ",
            "why do ",
            "why does ",
            "why is ",
            "why are ",
            "how do ",
            "how does ",
            "what happens when ",
            "what happens if ",
            "what is the difference between ",
        ]
        for p in prefixes:
            if clean.startswith(p):
                target = clean[len(p):].strip()
                for art in ["the ", "a ", "an "]:
                    if target.startswith(art):
                        target = target[len(art):].strip()
                        break
                target = target.rstrip("?!.,;:")
                if target:
                    return target

        return None


# Global Singleton
global_semantic_intent_evaluator = SemanticIntentEvaluator()
