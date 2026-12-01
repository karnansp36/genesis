"""Socratic Tutoring & Pedagogical Scaffolding Engine for Genesis.

Rather than returning isolated definitions, this engine generates multi-step pedagogical scaffolding:
1. Intuitive analogy or relatable mental model.
2. Core mechanism breakdown.
3. Check-for-understanding question to invite active learning.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class SocraticLesson:
    """Structured pedagogical explanation."""

    concept: str
    analogy: str
    core_mechanism: str
    guiding_question: str


CONCEPT_ANALOGIES: dict[str, tuple[str, str, str]] = {
    # concept: (analogy, core_mechanism, guiding_question)
    "base case": (
        "Think of the ground floor when taking an elevator down, or the solid wooden doll at the center of a nesting doll set.",
        "Without a base case, a function calls itself infinitely until running out of stack memory and crashing with a stack overflow! The base case provides the critical condition to stop.",
        "What base case would you set if you were searching a list item by item until you either found it or reached the end?",
    ),
    "recursion": (
        "Think of Russian nesting dolls (matryoshka) or looking into two parallel mirrors.",
        "A function solves a big problem by calling a smaller copy of itself until it reaches a simple base case.",
        "If you were writing a function to count down from 10 to 1, what would your base case be?",
    ),
    "gravity": (
        "Imagine placing a heavy bowling ball on a stretched trampoline mattress, creating a dip that smaller marbles roll into.",
        "Mass warps spacetime around itself, causing other objects to follow curved paths toward it.",
        "What do you think happens to the gravitational pull as two masses get further apart?",
    ),
    "entropy": (
        "Think of a neatly organized deck of cards dropped on the floor—there are millions of messy arrangements, but only one sorted order.",
        "Entropy measures the number of microscopic arrangements that correspond to a macroscopic state; natural systems evolve toward higher probability states.",
        "Why do you think an ice cube naturally melts at room temperature rather than spontaneously freezing further?",
    ),
    "photosynthesis": (
        "Think of a microscopic solar-powered factory inside plant leaves.",
        "Chloroplasts capture photons from sunlight and use that energy to convert water and carbon dioxide into glucose and oxygen.",
        "Where do you think plants get the carbon needed to build their physical trunks and leaves?",
    ),
    "quantum computing": (
        "Imagine a regular coin lying on a table showing either heads or tails, compared to a spinning coin that has a blend of both until caught.",
        "Quantum bits (qubits) exploit superposition and entanglement to explore multiple computational trajectories simultaneously.",
        "What kind of complex calculations do you imagine might benefit most from evaluating many possibilities at once?",
    ),
    "communication": (
        "Think of two people building a shared bridge brick by brick using words, gestures, and feedback.",
        "Communication is the collaborative exchange of information where both participants continuously calibrate mutual understanding.",
        "What do you think is the biggest cause of misunderstanding when people communicate?",
    ),
    "neural network": (
        "Think of a large panel of switches and dials that slowly adjust their sensitivity based on whether a guess was right or wrong.",
        "Interconnected layers of weighted nodes transform input features step-by-step to approximate complex nonlinear patterns.",
        "How do you think a network knows how much to adjust its internal weights when it makes an error?",
    ),
}


class SocraticTutorEngine:
    """Generates thoughtful, guided pedagogical explanations."""

    def generate_socratic_response(
        self,
        concept: str,
        user_level: str = "beginner",
        knowledge_triples: list[dict[str, Any]] | None = None,
    ) -> str:
        """Formulate a Socratic pedagogical explanation."""
        clean = concept.lower().strip()

        # Check for pre-built pedagogical models
        for k, (analogy, mechanism, question) in CONCEPT_ANALOGIES.items():
            if k in clean or clean in k:
                return (
                    f"Let's break down **{k.title()}** step by step.\n\n"
                    f"**Intuitive Picture:** {analogy}\n\n"
                    f"**The Mechanism:** {mechanism}\n\n"
                    f"**To test the intuition:** {question}"
                )

        # Dynamic synthesis using knowledge base triples if available
        if knowledge_triples:
            props = [
                f"- It {t.get('predicate', 'relates to').replace('_', ' ')} **{t.get('object_val', '')}**"
                for t in knowledge_triples[:3]
                if t.get("object_val")
            ]
            props_str = "\n".join(props)
            return (
                f"When we look at **{concept.title()}**, here are the foundational principles:\n"
                f"{props_str}\n\n"
                f"In essence, it acts as a core building block in its domain. "
                f"How do you picture this fitting into your current project or studies?"
            )

        # General conceptual guide
        return (
            f"**{concept.title()}** is an important concept. At its core, it describes a specific structure or process "
            f"that coordinates interactions in its system. What specific aspect of {concept} feels most tricky or interesting to you?"
        )


global_socratic_tutor = SocraticTutorEngine()
