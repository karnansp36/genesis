"""Universal Concept & Dependency Discovery for CPLE.

Decomposes open-ended learning goals across diverse domains into
structured concepts, prerequisites, rules, and practical examples.
"""

from __future__ import annotations

import re

from .open_domain import AutonomousDomainDiscoverer, DomainProfile
from .strategies import AutonomousStrategyDiscoverer
from ..pipeline.task import LearningTask, TaskPriority


# Universal domain taxonomy templates (domain-agnostic scaffolding)
UNIVERSAL_TAXONOMY_DIMENSIONS: list[tuple[str, str, TaskPriority]] = [
    ("foundations and core definitions", "principle", TaskPriority.CRITICAL_PREREQUISITE),
    ("fundamental syntax and notation", "syntax", TaskPriority.CRITICAL_PREREQUISITE),
    ("governing mechanisms and operational rules", "rule", TaskPriority.HIGH_FOUNDATION),
    ("structural taxonomy and classification", "concept", TaskPriority.HIGH_FOUNDATION),
    ("practical techniques and standard patterns", "concept", TaskPriority.NORMAL_CONCEPT),
    ("problem solving strategies and execution", "concept", TaskPriority.NORMAL_CONCEPT),
    ("common edge cases, errors, and nuances", "concept", TaskPriority.NORMAL_CONCEPT),
    ("real-world examples and case studies", "example", TaskPriority.LOW_DETAIL),
    ("comparative analysis and boundary distinctions", "concept", TaskPriority.LOW_DETAIL),
    ("advanced synthesis and cross-disciplinary applications", "concept", TaskPriority.EXPLORATORY),
]

# Specialized domain knowledge trees for deep bootstrap
DOMAIN_KNOWLEDGE_TREES: dict[str, list[tuple[str, str, TaskPriority, list[str]]]] = {
    "english": [
        ("active listening and perception", "concept", TaskPriority.CRITICAL_PREREQUISITE, []),
        ("sentence structure and syntax", "syntax", TaskPriority.CRITICAL_PREREQUISITE, ["active listening and perception"]),
        ("subject verb agreement rules", "rule", TaskPriority.HIGH_FOUNDATION, ["sentence structure and syntax"]),
        ("dialogue turn-taking and conversational flow", "concept", TaskPriority.HIGH_FOUNDATION, ["sentence structure and syntax"]),
        ("clarity conciseness and rhetoric", "principle", TaskPriority.NORMAL_CONCEPT, ["dialogue turn-taking and conversational flow"]),
        ("empathy tone and pragmatic nuance", "concept", TaskPriority.NORMAL_CONCEPT, ["clarity conciseness and rhetoric"]),
        ("constructive feedback delivery", "example", TaskPriority.LOW_DETAIL, ["empathy tone and pragmatic nuance"]),
    ],
    "python": [
        ("python variables and primitive data types", "syntax", TaskPriority.CRITICAL_PREREQUISITE, []),
        ("control flow if statements and loops", "syntax", TaskPriority.CRITICAL_PREREQUISITE, ["python variables and primitive data types"]),
        ("function definitions and scope rules", "syntax", TaskPriority.HIGH_FOUNDATION, ["control flow if statements and loops"]),
        ("data structures lists dictionaries sets tuples", "concept", TaskPriority.HIGH_FOUNDATION, ["function definitions and scope rules"]),
        ("object oriented programming classes and inheritance", "concept", TaskPriority.NORMAL_CONCEPT, ["data structures lists dictionaries sets tuples"]),
        ("exception handling try except blocks", "rule", TaskPriority.NORMAL_CONCEPT, ["function definitions and scope rules"]),
        ("generators iterators and comprehensions", "principle", TaskPriority.NORMAL_CONCEPT, ["data structures lists dictionaries sets tuples"]),
        ("asynchronous programming asyncio coroutines", "principle", TaskPriority.EXPLORATORY, ["generators iterators and comprehensions"]),
    ],
    "physics": [
        ("classical mechanics newtons laws of motion", "principle", TaskPriority.CRITICAL_PREREQUISITE, []),
        ("conservation of energy and momentum", "rule", TaskPriority.CRITICAL_PREREQUISITE, ["classical mechanics newtons laws of motion"]),
        ("thermodynamics heat and entropy", "principle", TaskPriority.HIGH_FOUNDATION, ["conservation of energy and momentum"]),
        ("electromagnetism maxwells equations", "principle", TaskPriority.NORMAL_CONCEPT, ["conservation of energy and momentum"]),
        ("wave particle duality and quantum states", "concept", TaskPriority.NORMAL_CONCEPT, ["thermodynamics heat and entropy"]),
    ],
    "biology": [
        ("cell theory and cellular structures", "concept", TaskPriority.CRITICAL_PREREQUISITE, []),
        ("photosynthesis and cellular respiration", "principle", TaskPriority.CRITICAL_PREREQUISITE, ["cell theory and cellular structures"]),
        ("dna replication transcription and translation", "mechanism", TaskPriority.HIGH_FOUNDATION, ["cell theory and cellular structures"]),
        ("mendelian genetics and inheritance", "rule", TaskPriority.NORMAL_CONCEPT, ["dna replication transcription and translation"]),
        ("natural selection and evolutionary theory", "principle", TaskPriority.NORMAL_CONCEPT, ["mendelian genetics and inheritance"]),
    ],
    "mathematics": [
        ("axioms logic and set theory", "principle", TaskPriority.CRITICAL_PREREQUISITE, []),
        ("linear algebra vectors and matrices", "concept", TaskPriority.CRITICAL_PREREQUISITE, ["axioms logic and set theory"]),
        ("calculus limits derivatives and integrals", "syntax", TaskPriority.HIGH_FOUNDATION, ["linear algebra vectors and matrices"]),
        ("probability distributions and expectation", "rule", TaskPriority.NORMAL_CONCEPT, ["calculus limits derivatives and integrals"]),
        ("optimization gradient descent and extrema", "principle", TaskPriority.NORMAL_CONCEPT, ["probability distributions and expectation"]),
    ],
}


class UniversalTopicDiscoverer:
    """Discovers concept graphs and dependencies for any learning goal, combining
    open-ended epistemological domain profiling with universal taxonomic expansion.
    """

    def __init__(self, domain_discoverer: AutonomousDomainDiscoverer | None = None) -> None:
        self.strategy_discoverer = AutonomousStrategyDiscoverer()
        self.domain_discoverer = domain_discoverer or AutonomousDomainDiscoverer(self.strategy_discoverer)

    def discover_domain_profile(self, goal: str, existing_concepts: set[str] | None = None) -> DomainProfile:
        """Analyze open-ended domain characteristics, prerequisites, and strategy."""
        return self.domain_discoverer.discover_domain_profile(goal, list(existing_concepts or []))

    def discover_tasks(
        self, goal: str, existing_concepts: set[str] | None = None
    ) -> list[LearningTask]:
        """Generate a structured, prerequisite-aware tree of learning tasks for a goal."""
        tasks: list[LearningTask] = []
        known = existing_concepts or set()
        goal_lower = goal.lower()

        # 1. Open-ended domain discovery for unknown or arbitrary domains
        profile = self.domain_discoverer.discover_domain_profile(goal, list(known))
        open_tasks = self.domain_discoverer.generate_learning_tasks(profile)
        for t in open_tasks:
            if t.concept.lower() not in known:
                tasks.append(t)

        # 2. Match specialized domain knowledge trees if bootstrap available
        matched_domain = None
        for dom_key in DOMAIN_KNOWLEDGE_TREES:
            if dom_key in goal_lower:
                matched_domain = dom_key
                break

        if matched_domain:
            tree = DOMAIN_KNOWLEDGE_TREES[matched_domain]
            for concept_name, c_type, priority, prereqs in tree:
                if concept_name.lower() not in known and not any(t.concept.lower() == concept_name.lower() for t in tasks):
                    task = LearningTask(
                        domain=goal.title(),
                        concept=concept_name,
                        concept_type=c_type,
                        prerequisites=prereqs,
                        priority=priority,
                    )
                    tasks.append(task)

        # 3. Universal dimensional expansion for any domain
        clean_goal = re.sub(r"[^\w\s]", " ", goal).strip()
        for dimension, c_type, priority in UNIVERSAL_TAXONOMY_DIMENSIONS:
            concept_title = f"{dimension} in {clean_goal}"
            if concept_title.lower() not in known and not any(t.concept.lower() == concept_title.lower() for t in tasks):
                task = LearningTask(
                    domain=goal.title(),
                    concept=concept_title,
                    concept_type=c_type,
                    priority=priority,
                )
                tasks.append(task)

        return tasks

    def discover_subconcepts_from_text(
        self, domain: str, parent_concept: str, text: str, existing_concepts: set[str]
    ) -> list[LearningTask]:
        """Dynamically extract subconcepts mentioned in acquired text chunks."""
        new_tasks: list[LearningTask] = []
        # Pattern matching definitions: "X is a ...", "X refers to ...", "called X"
        patterns = [
            r"\b([A-Z][a-z]+(?:\s+[a-z]+){0,2})\s+is\s+(?:defined\s+as\s+)?(?:a|an|the)\s+([a-z]+)",
            r"(?:known as|called|termed)\s+([a-z]+(?:\s+[a-z]+){0,2})",
        ]
        candidates: set[str] = set()
        for pat in patterns:
            for match in re.finditer(pat, text):
                cand = match.group(1).strip().lower()
                if len(cand) > 3 and cand not in existing_concepts:
                    candidates.add(cand)

        for cand in sorted(candidates)[:5]:  # limit fan-out to top 5
            task = LearningTask(
                domain=domain,
                concept=cand,
                concept_type="concept",
                parent_concept=parent_concept,
                priority=TaskPriority.LOW_DETAIL,
            )
            new_tasks.append(task)

        return new_tasks
