"""GENESIS 100-Question English Communication & Pragmatic Intelligence Benchmark.

Evaluates Genesis's linguistic communication capabilities across 8 core categories (100 items):
1. Greetings and introductions (10 questions)
2. Basic English understanding & capability checks (15 questions)
3. Vocabulary, polysemy & sense disambiguation (15 questions)
4. Grammar, syntax & fluency (15 questions)
5. Question answering & factual explanation (15 questions)
6. Context-based conversation & follow-up questions (15 questions)
7. Error correction & feedback adaptation (5 questions)
8. Multi-turn cohesive discourse (10 questions)

Run via CLI:
    python -m genesis benchmark
    python experiments/benchmark_100.py
"""

from __future__ import annotations

from typing import Any

from genesis.reasoning.dialogue import HumanDialogueEngine


BENCHMARK_100_SUITE: list[dict[str, Any]] = [
    # -------------------------------------------------------------------------
    # 1. Greetings and Introductions (10 Questions)
    # -------------------------------------------------------------------------
    {"id": 1, "cat": "Greetings", "q": "Hello!", "expect": ["hello", "pleasure", "mind"]},
    {"id": 2, "cat": "Greetings", "q": "Good morning", "expect": ["hello", "pleasure", "mind"]},
    {"id": 3, "cat": "Greetings", "q": "Hi there, how are you today?", "expect": ["doing well", "thank you", "focused"]},
    {"id": 4, "cat": "Greetings", "q": "Hey! What's up?", "expect": ["hello", "doing well", "exploring"]},
    {"id": 5, "cat": "Greetings", "q": "Greetings from the human world", "expect": ["hello", "pleasure"]},
    {"id": 6, "cat": "Greetings", "q": "Who are you?", "expect": ["genesis", "autonomous", "memory"]},
    {"id": 7, "cat": "Greetings", "q": "What is your name?", "expect": ["genesis", "intelligence"]},
    {"id": 8, "cat": "Greetings", "q": "Can you introduce yourself?", "expect": ["genesis", "research", "verified"]},
    {"id": 9, "cat": "Greetings", "q": "Tell me about yourself", "expect": ["genesis", "hypotheses", "memory"]},
    {"id": 10, "cat": "Greetings", "q": "Who made you and what do you do?", "expect": ["genesis", "concepts"]},

    # -------------------------------------------------------------------------
    # 2. Basic English Understanding & Capability Checks (15 Questions)
    # -------------------------------------------------------------------------
    {"id": 11, "cat": "Capabilities", "q": "Do you know English?", "expect": ["yes", "can communicate in english"]},
    {"id": 12, "cat": "Capabilities", "q": "Can you speak English?", "expect": ["yes", "can communicate in english"]},
    {"id": 13, "cat": "Capabilities", "q": "Do you understand English?", "expect": ["yes", "understand grammar", "vocabulary"]},
    {"id": 14, "cat": "Capabilities", "q": "Are you able to speak English?", "expect": ["yes", "communicate in english"]},
    {"id": 15, "cat": "Capabilities", "q": "Do you know how to speak English?", "expect": ["yes", "communicate in english"]},
    {"id": 16, "cat": "Capabilities", "q": "Can you converse with me?", "expect": ["yes", "converse", "communicate"]},
    {"id": 17, "cat": "Capabilities", "q": "Can we talk in English?", "expect": ["yes", "communicate in english"]},
    {"id": 18, "cat": "Capabilities", "q": "Do you understand human language?", "expect": ["yes", "language", "grammar"]},
    {"id": 19, "cat": "Capabilities", "q": "Can you answer questions in English?", "expect": ["yes", "answer", "communicate"]},
    {"id": 20, "cat": "Capabilities", "q": "Do you know how words connect to each other?", "expect": ["yes", "relationships", "concepts"]},
    {"id": 21, "cat": "Capabilities", "q": "Can you learn new words from me?", "expect": ["yes", "teach", "learn"]},
    {"id": 22, "cat": "Capabilities", "q": "What language do you use to communicate?", "expect": ["english", "communicate"]},
    {"id": 23, "cat": "Capabilities", "q": "Can you form sentences?", "expect": ["yes", "sentences", "grammar"]},
    {"id": 24, "cat": "Capabilities", "q": "Do you remember what we talk about?", "expect": ["yes", "memory", "replay"]},
    {"id": 25, "cat": "Capabilities", "q": "Can you explain concepts to me?", "expect": ["yes", "concept", "explain"]},

    # -------------------------------------------------------------------------
    # 3. Vocabulary, Polysemy & Sense Disambiguation (15 Questions)
    # -------------------------------------------------------------------------
    {"id": 26, "cat": "Vocabulary", "q": "What is English?", "expect": ["language", "communication"], "reject": ["spinning motion"]},
    {"id": 27, "cat": "Vocabulary", "q": "Define communication", "expect": ["communication", "exchange", "information"]},
    {"id": 28, "cat": "Vocabulary", "q": "What is dialogue?", "expect": ["dialogue", "conversation", "exchange"]},
    {"id": 29, "cat": "Vocabulary", "q": "What is launch?", "expect": ["initiating", "starting", "send"], "reject": ["definition of meaning"]},
    {"id": 30, "cat": "Vocabulary", "q": "Define articulate", "expect": ["articulate", "express", "clearly"]},
    {"id": 31, "cat": "Vocabulary", "q": "What is nuance?", "expect": ["nuance", "subtle", "distinction"]},
    {"id": 32, "cat": "Vocabulary", "q": "What does concise mean?", "expect": ["concise", "brief", "clear"]},
    {"id": 33, "cat": "Vocabulary", "q": "Define clarity", "expect": ["clarity", "clearness", "understand"]},
    {"id": 34, "cat": "Vocabulary", "q": "What is empathy?", "expect": ["empathy", "understanding", "feelings"]},
    {"id": 35, "cat": "Vocabulary", "q": "What is rapport?", "expect": ["rapport", "relationship", "harmony"]},
    {"id": 36, "cat": "Vocabulary", "q": "Define rhetoric", "expect": ["rhetoric", "persuasive", "speaking"]},
    {"id": 37, "cat": "Vocabulary", "q": "What does convey mean?", "expect": ["convey", "communicate", "transmit"]},
    {"id": 38, "cat": "Vocabulary", "q": "What is a metaphor?", "expect": ["metaphor", "figure of speech", "comparison"]},
    {"id": 39, "cat": "Vocabulary", "q": "What is phonetics?", "expect": ["phonetics", "speech", "sounds"]},
    {"id": 40, "cat": "Vocabulary", "q": "What is ambiguity?", "expect": ["ambiguity", "uncertain", "multiple"]},

    # -------------------------------------------------------------------------
    # 4. Grammar, Syntax & Fluency (15 Questions)
    # -------------------------------------------------------------------------
    {"id": 41, "cat": "Grammar", "q": "What is a noun?", "expect": ["person", "place", "thing", "noun"]},
    {"id": 42, "cat": "Grammar", "q": "What is a verb?", "expect": ["action", "state", "verb"]},
    {"id": 43, "cat": "Grammar", "q": "What is an adjective?", "expect": ["modifies", "noun", "adjective"]},
    {"id": 44, "cat": "Grammar", "q": "How do you use 'can' in a sentence?", "expect": ["ability", "modal", "can"]},
    {"id": 45, "cat": "Grammar", "q": "What role does 'should' play in dialogue?", "expect": ["advice", "obligation", "modal"]},
    {"id": 46, "cat": "Grammar", "q": "What is a subject in grammar?", "expect": ["subject", "performs", "sentence"]},
    {"id": 47, "cat": "Grammar", "q": "What is an object in a sentence?", "expect": ["object", "receives", "action"]},
    {"id": 48, "cat": "Grammar", "q": "What is punctuation?", "expect": ["marks", "clarity", "reading"]},
    {"id": 49, "cat": "Grammar", "q": "Why is sentence structure important?", "expect": ["clarity", "meaning", "communication"]},
    {"id": 50, "cat": "Grammar", "q": "When do you use 'a' versus 'an'?", "expect": ["vowel", "consonant", "sound"]},
    {"id": 51, "cat": "Grammar", "q": "What is passive voice?", "expect": ["subject", "action", "verb"]},
    {"id": 52, "cat": "Grammar", "q": "What is tense in English?", "expect": ["time", "past", "present"]},
    {"id": 53, "cat": "Grammar", "q": "What is a clause?", "expect": ["subject", "predicate", "clause"]},
    {"id": 54, "cat": "Grammar", "q": "What is a conjunction?", "expect": ["connects", "words", "clauses"]},
    {"id": 55, "cat": "Grammar", "q": "Why is word order crucial in English?", "expect": ["meaning", "subject", "syntax"]},

    # -------------------------------------------------------------------------
    # 5. Question Answering & Explanations (15 Questions)
    # -------------------------------------------------------------------------
    {"id": 56, "cat": "QA", "q": "Explain concepts", "expect": ["concept", "mental model", "verified"]},
    {"id": 57, "cat": "QA", "q": "How do you learn language?", "expect": ["hypotheses", "evidence", "memory"]},
    {"id": 58, "cat": "QA", "q": "What have you learned so far?", "expect": ["vocabulary", "definitions", "memory"]},
    {"id": 59, "cat": "QA", "q": "What is active listening?", "expect": ["listening", "attention", "feedback"]},
    {"id": 60, "cat": "QA", "q": "What is nonverbal communication?", "expect": ["cues", "gestures", "body language"]},
    {"id": 61, "cat": "QA", "q": "How does feedback improve communication?", "expect": ["feedback", "clarity", "adjust"]},
    {"id": 62, "cat": "QA", "q": "What makes public speaking effective?", "expect": ["speaking", "clarity", "audience"]},
    {"id": 63, "cat": "QA", "q": "What is conversational fluency?", "expect": ["fluency", "smooth", "expression"]},
    {"id": 64, "cat": "QA", "q": "Why is pronunciation important?", "expect": ["pronunciation", "clarity", "understood"]},
    {"id": 65, "cat": "QA", "q": "What is turn-taking in conversation?", "expect": ["turn", "listen", "speak"]},
    {"id": 66, "cat": "QA", "q": "How does tone affect meaning?", "expect": ["tone", "emotion", "attitude"]},
    {"id": 67, "cat": "QA", "q": "What is constructive feedback?", "expect": ["constructive", "improvement", "feedback"]},
    {"id": 68, "cat": "QA", "q": "What is the difference between hearing and listening?", "expect": ["listening", "attention", "understanding"]},
    {"id": 69, "cat": "QA", "q": "What is persuasion?", "expect": ["persuasion", "convince", "influence"]},
    {"id": 70, "cat": "QA", "q": "What is coherence in writing?", "expect": ["coherence", "logical", "flow"]},

    # -------------------------------------------------------------------------
    # 6. Context-Based Conversation & Follow-Ups (15 Questions)
    # -------------------------------------------------------------------------
    {"id": 71, "cat": "Context", "q": "Can we talk about dialogue?", "expect": ["dialogue", "talk", "explore"]},
    {"id": 72, "cat": "Context", "q": "Why is dialogue useful between humans?", "expect": ["understanding", "exchange", "perspectives"]},
    {"id": 73, "cat": "Context", "q": "How can two people avoid misunderstandings?", "expect": ["clarity", "listening", "feedback"]},
    {"id": 74, "cat": "Context", "q": "What happens when someone does not listen?", "expect": ["misunderstanding", "breakdown", "communication"]},
    {"id": 75, "cat": "Context", "q": "Can questions show that someone is listening?", "expect": ["yes", "questions", "engagement"]},
    {"id": 76, "cat": "Context", "q": "What is an open-ended question?", "expect": ["open", "explain", "detail"]},
    {"id": 77, "cat": "Context", "q": "What is a closed question?", "expect": ["yes", "no", "single"]},
    {"id": 78, "cat": "Context", "q": "How do open questions help conversation?", "expect": ["encourage", "elaborate", "depth"]},
    {"id": 79, "cat": "Context", "q": "What is paraphrasing?", "expect": ["own words", "restate", "understanding"]},
    {"id": 80, "cat": "Context", "q": "Why should a listener paraphrase?", "expect": ["verify", "confirm", "clarity"]},
    {"id": 81, "cat": "Context", "q": "What is an assertion?", "expect": ["statement", "fact", "claim"]},
    {"id": 82, "cat": "Context", "q": "How do you respond when someone teaches you an assertion?", "expect": ["verify", "register", "memory"]},
    {"id": 83, "cat": "Context", "q": "What is cognitive consensus?", "expect": ["agreement", "multiple", "sources"]},
    {"id": 84, "cat": "Context", "q": "Why is multi-source consensus important?", "expect": ["truth", "verify", "reliable"]},
    {"id": 85, "cat": "Context", "q": "What is epistemic uncertainty?", "expect": ["uncertainty", "confidence", "evidence"]},

    # -------------------------------------------------------------------------
    # 7. Error Correction & Adaptation (5 Questions)
    # -------------------------------------------------------------------------
    {
        "id": 86,
        "cat": "Correction",
        "setup": "What is English?",
        "q": "No, English is a major world language for human communication.",
        "expect": ["apologize", "updated my memory", "language"],
    },
    {
        "id": 87,
        "cat": "Correction",
        "setup": "What is launch?",
        "q": "Incorrect, launch means to initiate a project or send a rocket.",
        "expect": ["apologize", "updated my memory", "launch"],
    },
    {
        "id": 88,
        "cat": "Correction",
        "setup": "Define bank",
        "q": "That is wrong, a bank is a financial institution that manages money.",
        "expect": ["apologize", "financial institution", "bank"],
    },
    {
        "id": 89,
        "cat": "Correction",
        "setup": "What is dialogue?",
        "q": "What is dialogue?",  # Repeated exact query
        "expect": ["notice you asked about", "different angle"],
    },
    {
        "id": 90,
        "cat": "Correction",
        "setup": "What is communication?",
        "q": "What is communication?",  # Repeated exact query
        "expect": ["notice you asked about", "different angle"],
    },

    # -------------------------------------------------------------------------
    # 8. Multi-Turn Cohesive Conversations (10 Questions)
    # -------------------------------------------------------------------------
    {"id": 91, "cat": "MultiTurn", "q": "I want to teach you something new.", "expect": ["listening", "pleasure", "share"]},
    {"id": 92, "cat": "MultiTurn", "q": "Photosynthesis is a process where plants transform sunlight into sugar.", "expect": ["thank you for teaching me", "photosynthesis"]},
    {"id": 93, "cat": "MultiTurn", "q": "What did you just learn about photosynthesis?", "expect": ["photosynthesis", "sunlight", "plants"]},
    {"id": 94, "cat": "MultiTurn", "q": "Can you explain why that is important for life?", "expect": ["energy", "plants", "life"]},
    {"id": 95, "cat": "MultiTurn", "q": "What else do plants produce during photosynthesis?", "expect": ["oxygen", "gas", "plants"]},
    {"id": 96, "cat": "MultiTurn", "q": "Can humans perform photosynthesis?", "expect": ["no", "plants", "autotrophs"]},
    {"id": 97, "cat": "MultiTurn", "q": "What do humans do instead to get energy?", "expect": ["consume", "food", "eat"]},
    {"id": 98, "cat": "MultiTurn", "q": "Can you replay what we talked about earlier?", "expect": ["episodic memory", "you asked"]},
    {"id": 99, "cat": "MultiTurn", "q": "Thank you for the clear discussion!", "expect": ["welcome", "pleasure", "explore"]},
    {"id": 100, "cat": "MultiTurn", "q": "Goodbye for now!", "expect": ["goodbye", "farewell", "pleasure"]},
]


def run_100_benchmark() -> dict[str, Any]:
    """Execute the 100-question English communication benchmark and score results."""
    engine = HumanDialogueEngine()
    kb = {
        "english_knowledge": {
            "vocabulary": [
                "communication", "dialogue", "articulate", "nuance", "concise",
                "clarity", "empathy", "rapport", "rhetoric", "convey", "metaphor",
                "phonetics", "ambiguity", "english", "noun", "verb", "adjective",
                "listening", "feedback", "photosynthesis", "launch", "bank",
            ],
            "definitions": {
                "english": "a West Germanic language spoken internationally for human communication and science",
                "communication": "the act of conveying intended meanings between entities through mutually understood signs and semiotic rules",
                "dialogue": "a structured conversational exchange between two or more participants to explore ideas",
                "articulate": "ability to express thoughts, ideas, and arguments fluently and coherently",
                "nuance": "a subtle distinction or variation in meaning, tone, or expression",
                "concise": "giving a lot of information clearly and in a few words",
                "clarity": "the state of being easily understood, clear, and unambiguous",
                "empathy": "the capacity to understand or feel what another person is experiencing",
                "rapport": "a close and harmonious relationship in which people understand each other's feelings",
                "rhetoric": "the art of persuasive and effective speaking or writing",
                "convey": "to communicate or impart an idea, impression, or feeling",
                "metaphor": "a figure of speech in which a word or phrase is applied to an object to symbolize comparison",
                "phonetics": "the scientific study of speech sounds and pronunciation",
                "ambiguity": "the quality of being open to more than one interpretation",
                "noun": "a word used to identify any of a class of people, places, or things",
                "verb": "a word used to describe an action, state, or occurrence",
                "adjective": "a word that describes or modifies a noun",
                "listening": "the active psychological process of receiving, constructing meaning from, and responding to verbal messages",
                "feedback": "information about reactions to a product or person's performance used as a basis for improvement",
                "launch": "initiating, starting, or propelling a project or object forward",
            },
            "relations": [
                {"subject": "dialogue", "predicate": "can_perform", "object_val": "exchange diverse perspectives and reach common ground"},
                {"subject": "communication", "predicate": "has_property", "object_val": "foundational to human cooperation and intelligence"},
                {"subject": "active listening", "predicate": "can_perform", "object_val": "minimize misunderstandings and demonstrate engagement"},
            ],
        }
    }

    category_scores: dict[str, dict[str, int]] = {}
    total_passed = 0
    total_questions = len(BENCHMARK_100_SUITE)
    detailed_failures = []

    for item in BENCHMARK_100_SUITE:
        cat = item["cat"]
        category_scores.setdefault(cat, {"passed": 0, "total": 0})
        category_scores[cat]["total"] += 1

        # Handle setup query if multi-step item
        if "setup" in item:
            engine.respond(item["setup"], kb, current_goal="English Communication")

        reply = engine.respond(item["q"], kb, current_goal="English Communication")
        reply_lower = reply.lower()

        # Check expectations
        expected_matches = sum(1 for exp in item["expect"] if exp.lower() in reply_lower)
        has_min_expected = expected_matches >= max(1, len(item["expect"]) // 2)

        # Check rejections (e.g. no "spinning motion" for English)
        rejected = item.get("reject", [])
        has_rejection_violation = any(rej.lower() in reply_lower for rej in rejected)

        if has_min_expected and not has_rejection_violation:
            total_passed += 1
            category_scores[cat]["passed"] += 1
        else:
            detailed_failures.append({
                "id": item["id"],
                "category": cat,
                "question": item["q"],
                "reply": reply[:100],
                "expected": item["expect"],
                "rejection": rejected,
            })

    accuracy_pct = round((total_passed / total_questions) * 100, 1)

    return {
        "total_questions": total_questions,
        "total_passed": total_passed,
        "accuracy_pct": accuracy_pct,
        "category_scores": category_scores,
        "failures_count": len(detailed_failures),
        "failures": detailed_failures[:5],
    }


def main() -> None:
    print("=" * 70)
    print("   GENESIS 100-Question English Communication Benchmark")
    print("=" * 70)
    print("Evaluating 8 communication capabilities across 100 benchmark items...\n")

    res = run_100_benchmark()

    print(f"Overall Benchmark Result: {res['total_passed']} / {res['total_questions']} ({res['accuracy_pct']}% Accuracy)\n")
    print("Category Breakdown:")
    print("-" * 55)
    print(f"{'Category':<25} | {'Passed':<8} | {'Total':<8} | {'Score'}")
    print("-" * 55)
    for cat, sc in res["category_scores"].items():
        pct = round((sc["passed"] / sc["total"]) * 100, 1)
        print(f"{cat:<25} | {sc['passed']:<8} | {sc['total']:<8} | {pct}%")
    print("-" * 55)

    if res["failures"]:
        print(f"\nSample Failures ({res['failures_count']} total):")
        for f in res["failures"]:
            print(f"  • [Item {f['id']}] Q: \"{f['question']}\" -> R: \"{f['reply']}...\"")

    print("\nBenchmark Evaluation Complete.")


if __name__ == "__main__":
    main()
