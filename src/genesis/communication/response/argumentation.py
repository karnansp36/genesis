"""Toulmin Argumentation & Intellectual Discourse Engine for Genesis.

Implements the Toulmin Argument Model for structured discussions, debates, and technical trade-offs:
1. Claim: The central proposition or thesis.
2. Grounding / Data: Empirical evidence or verified axioms from semantic memory.
3. Warrant: The inferential principle connecting data to the claim.
4. Counter-Perspective (Rebuttal): Thoughtful opposing view or boundary conditions.
5. Synthesis: Balanced evaluation encouraging collaborative discourse.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ToulminArgument:
    """Structured argumentative breakdown."""

    topic: str
    claim: str
    evidence: str
    warrant: str
    counter_perspective: str
    synthesis_conclusion: str


DISCOURSE_TOPICS: dict[str, ToulminArgument] = {
    "artificial intelligence": ToulminArgument(
        topic="artificial intelligence",
        claim="Artificial intelligence is transforming human society through cognitive augmentation rather than wholesale replacement.",
        evidence="Current systems accelerate symbolic derivation, code synthesis, medical diagnostic scanning, and automated research.",
        warrant="Tools that reduce cognitive friction empower human specialists to tackle higher-order conceptual problems.",
        counter_perspective="However, rapid integration raises crucial questions around safety alignment, algorithmic bias, energy consumption, and workforce transition.",
        synthesis_conclusion="The challenge lies not in halting technical discovery, but in pairing capability advances with transparent auditability and human oversight.",
    ),
    "static typing": ToulminArgument(
        topic="static typing",
        claim="Static type systems provide significant engineering advantages in long-lived, multi-engineer software projects.",
        evidence="Compile-time type checking catches broad classes of null-pointer, interface mismatch, and type errors before production deployment.",
        warrant="Early error detection in the development lifecycle dramatically lowers defect remediation costs.",
        counter_perspective="On the other hand, dynamic typing allows rapid exploratory prototyping and reduces boilerplate in small scripts or data exploration.",
        synthesis_conclusion="The pragmatic consensus often balances both: gradual typing or static checks for core architectures, with dynamic flexibility for rapid experimentation.",
    ),
    "quantum computing": ToulminArgument(
        topic="quantum computing",
        claim="Quantum computing represents a paradigm shift for specific computational complexity classes rather than a general-purpose CPU replacement.",
        evidence="Algorithms like Shor's and Grover's offer polynomial and quadratic speedups for factoring and unstructured search, while simulation of molecular chemistry benefits directly from quantum states.",
        warrant="Physical systems governed by quantum mechanics are exponentially difficult to simulate with classical Von Neumann architectures.",
        counter_perspective="Nonetheless, physical qubit coherence, error-correction overhead, and cryogenic operational constraints remain formidable engineering hurdles.",
        synthesis_conclusion="Expect quantum hardware to act as specialized co-processors for targeted optimization and physical simulation rather than personal computing devices.",
    ),
}


class ArgumentationEngine:
    """Generates balanced, multi-perspective discussions on complex topics."""

    def formulate_argument(self, query: str, context: str = "") -> str | None:
        """Construct a structured Toulmin-based response if query asks for an opinion or debate."""
        clean = query.lower()

        # Check known topics
        for topic, arg in DISCOURSE_TOPICS.items():
            if topic in clean:
                return (
                    f"That touches on a fundamental debate regarding **{arg.topic.title()}**.\n\n"
                    f"**Core Perspective:** {arg.claim}\n\n"
                    f"**Supporting Grounds:** {arg.evidence} {arg.warrant}\n\n"
                    f"**Alternative Viewpoint:** {arg.counter_perspective}\n\n"
                    f"**Synthesis:** {arg.synthesis_conclusion} What is your perspective on this?"
                )

        # Generic argumentation scaffold for unfamiliar topics
        if any(w in clean for w in ["what do you think", "do you believe", "opinion", "better to", "pros and cons", "debate"]):
            return (
                f"That is an intriguing question with compelling points on multiple sides.\n\n"
                f"On one hand, proponents argue that prioritizing efficiency and proven patterns leads to greater stability and reliability. "
                f"On the other hand, an alternative approach allows greater adaptability and discovers novel solutions when facing unknown constraints.\n\n"
                f"Often, the optimal choice depends heavily on your specific operational constraints. Which aspect matters most in your context?"
            )

        return None


global_argumentation_engine = ArgumentationEngine()
