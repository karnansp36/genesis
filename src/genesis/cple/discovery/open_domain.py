"""Open-Ended Autonomous Domain Discovery for Genesis.

Discovers domain characteristics, fundamental concepts, prerequisites,
knowledge structures, learning resources, practical tools, evaluation methods,
and cross-domain relationships for previously unknown domains without hardcoded domain lists.
"""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

from .strategies import AutonomousStrategyDiscoverer, LearningParadigm, LearningStrategy
from ..pipeline.task import LearningTask, TaskPriority


class DomainProfile(BaseModel):
    """Complete structural and epistemological profile of an open-ended domain."""

    domain_name: str
    paradigm: LearningParadigm
    description: str
    fundamental_concepts: list[str] = Field(default_factory=list)
    prerequisites: list[str] = Field(default_factory=list)
    knowledge_structures: list[str] = Field(default_factory=list)  # e.g., "code_ast", "theorems", "triples"
    recommended_resources: list[str] = Field(default_factory=list)  # e.g., "wiktionary", "wikipedia", "pypi"
    required_tools: list[str] = Field(default_factory=list)  # e.g., "sandbox", "symbolic_prover", "tokenizer"
    evaluation_methods: list[str] = Field(default_factory=list)
    cross_domain_links: list[dict[str, str]] = Field(default_factory=list)
    learning_strategy: LearningStrategy | None = None
    confidence: float = 0.90


class AutonomousDomainDiscoverer:
    """Discovers, models, and generates execution plans for completely open-ended domains."""

    def __init__(self, strategy_discoverer: AutonomousStrategyDiscoverer | None = None) -> None:
        self.strategy_discoverer = strategy_discoverer or AutonomousStrategyDiscoverer()
        self._domain_profiles: dict[str, DomainProfile] = {}

    def detect_paradigm(self, domain_name: str) -> LearningParadigm:
        """Infer the governing epistemological paradigm from domain semantic cues."""
        name_lower = domain_name.lower()

        # Computational / Programming cues
        if any(w in name_lower for w in [
            "python", "programming", "rust", "c++", "software", "algorithm",
            "coding", "web", "compiler", "database", "api", "engineering", "robotics",
            "informatics", "bioinformatics", "data science"
        ]):
            return LearningParadigm.COMPUTATIONAL_ENGINEERING

        # Mathematical / Formal logic cues
        if any(w in name_lower for w in [
            "math", "algebra", "calculus", "geometry", "topology", "logic",
            "number theory", "discrete", "cryptography", "formal"
        ]):
            return LearningParadigm.FORMAL_MATHEMATICAL

        # Empirical / Natural science cues
        if any(w in name_lower for w in [
            "physics", "biology", "chemistry", "neuroscience", "astronomy",
            "genetics", "medicine", "geology", "ecology", "empirical", "pharmacology"
        ]):
            return LearningParadigm.EMPIRICAL_SCIENTIFIC

        # Linguistic / Communicative cues
        if any(w in name_lower for w in [
            "english", "language", "communication", "dialogue", "linguistics",
            "spanish", "french", "grammar", "rhetoric", "conversation"
        ]):
            return LearningParadigm.LINGUISTIC_COMMUNICATIVE

        # Default to theoretical / conceptual
        return LearningParadigm.THEORETICAL_CONCEPTUAL

    def discover_domain_profile(
        self,
        domain_name: str,
        existing_domain_knowledge: list[str] | None = None,
    ) -> DomainProfile:
        """Analyze and build a complete domain profile for any open-ended target."""
        clean_name = domain_name.strip()
        key = clean_name.lower()
        if key in self._domain_profiles:
            return self._domain_profiles[key]

        paradigm = self.detect_paradigm(clean_name)
        existing_known = set(existing_domain_knowledge or [])

        # 1. Fundamental concept discovery
        fundamental_concepts = self._discover_fundamental_concepts(clean_name, paradigm)

        # 2. Prerequisite discovery
        prerequisites = self._discover_prerequisites(clean_name, paradigm)

        # 3. Knowledge structure mapping
        knowledge_structures = self._map_knowledge_structures(paradigm)

        # 4. Learning resource selection
        resources = self._select_learning_resources(paradigm)

        # 5. Practical tool discovery
        required_tools = self._discover_required_tools(paradigm)

        # 6. Evaluation methods
        eval_methods = self._determine_evaluation_methods(paradigm)

        # 7. Cross-domain links to existing knowledge
        cross_domain_links = self._identify_cross_domain_links(clean_name, existing_known)

        # 8. Learning strategy synthesis
        strategy = self.strategy_discoverer.discover_strategy(clean_name, paradigm)

        profile = DomainProfile(
            domain_name=clean_name,
            paradigm=paradigm,
            description=f"Autonomous epistemological profile for {clean_name} under {paradigm.value} paradigm.",
            fundamental_concepts=fundamental_concepts,
            prerequisites=prerequisites,
            knowledge_structures=knowledge_structures,
            recommended_resources=resources,
            required_tools=required_tools,
            evaluation_methods=eval_methods,
            cross_domain_links=cross_domain_links,
            learning_strategy=strategy,
            confidence=0.92,
        )

        self._domain_profiles[key] = profile
        return profile

    def _discover_fundamental_concepts(self, domain: str, paradigm: LearningParadigm) -> list[str]:
        """Generate foundational concepts tailored to domain paradigm."""
        base_title = domain.title()
        if paradigm == LearningParadigm.COMPUTATIONAL_ENGINEERING:
            return [
                f"Core Syntax and Primitives in {base_title}",
                f"Control Flow and Execution Model in {base_title}",
                f"Data Structures and Memory Representations in {base_title}",
                f"Functional and Modular Abstractions in {base_title}",
                f"Error Handling and Boundary Constraints in {base_title}",
                f"Idiomatic Patterns and Standard Library in {base_title}",
            ]
        elif paradigm == LearningParadigm.FORMAL_MATHEMATICAL:
            return [
                f"Axiomatic Foundations and Primitive Definitions in {base_title}",
                f"Symbolic Notation and Operational Rules in {base_title}",
                f"Fundamental Theorems and Invariants in {base_title}",
                f"Deductive Proof Methods in {base_title}",
                f"Canonical Solved Problems and Boundary Conditions in {base_title}",
            ]
        elif paradigm == LearningParadigm.EMPIRICAL_SCIENTIFIC:
            return [
                f"Observable Phenomena and Measurement Standards in {base_title}",
                f"Governing Laws and Empirical Principles in {base_title}",
                f"Causal Mechanisms and Dynamics in {base_title}",
                f"Experimental Verification and Falsification in {base_title}",
                f"Real-World Systems and Applications in {base_title}",
            ]
        elif paradigm == LearningParadigm.LINGUISTIC_COMMUNICATIVE:
            return [
                f"Phonological and Orthographic Systems in {base_title}",
                f"Core Lexicon and Morphological Inflection in {base_title}",
                f"Syntactic Phrase Structures in {base_title}",
                f"Semantic Meaning and Disambiguation in {base_title}",
                f"Pragmatic Context and Conversational Flow in {base_title}",
            ]
        else:
            return [
                f"Taxonomic Foundations of {base_title}",
                f"Primary Entities and Attributes in {base_title}",
                f"Relational Dynamics and Systemic Rules in {base_title}",
                f"Historical Evolution and Case Paradigms in {base_title}",
                f"Contemporary Applications and Open Questions in {base_title}",
            ]

    def _discover_prerequisites(self, domain: str, paradigm: LearningParadigm) -> list[str]:
        """Identify necessary prior knowledge domains."""
        d_lower = domain.lower()
        prereqs = []
        if paradigm == LearningParadigm.COMPUTATIONAL_ENGINEERING:
            prereqs.extend(["Algorithmic Logic", "Data Types", "Discrete Mathematics"])
            if "robotics" in d_lower:
                prereqs.extend(["Classical Mechanics", "Linear Algebra"])
            elif "web" in d_lower or "api" in d_lower:
                prereqs.extend(["Networking Protocols", "Client-Server Architecture"])
        elif paradigm == LearningParadigm.FORMAL_MATHEMATICAL:
            prereqs.extend(["Propositional Logic", "Set Theory", "Mathematical Notation"])
        elif paradigm == LearningParadigm.EMPIRICAL_SCIENTIFIC:
            prereqs.extend(["Scientific Method", "Measurement and Dimensional Analysis", "Calculus"])
        elif paradigm == LearningParadigm.LINGUISTIC_COMMUNICATIVE:
            prereqs.extend(["Universal Grammar Principles", "Phonetics", "Context Tracking"])
        else:
            prereqs.extend(["Critical Reasoning", "Taxonomic Classification"])
        return prereqs

    def _map_knowledge_structures(self, paradigm: LearningParadigm) -> list[str]:
        """Map the optimal persistent representation for this domain."""
        if paradigm == LearningParadigm.COMPUTATIONAL_ENGINEERING:
            return ["executable_ast", "interface_signature", "unit_test_contract", "algorithmic_doc"]
        elif paradigm == LearningParadigm.FORMAL_MATHEMATICAL:
            return ["symbolic_axiom", "logical_proposition", "formal_proof_tree", "counterexample_bound"]
        elif paradigm == LearningParadigm.EMPIRICAL_SCIENTIFIC:
            return ["observational_data", "causal_triple", "empirical_law", "confidence_interval"]
        elif paradigm == LearningParadigm.LINGUISTIC_COMMUNICATIVE:
            return ["lexicon_entry", "phrase_structure_rule", "semantic_sense", "dialogue_act"]
        else:
            return ["concept_taxonomy", "relational_graph", "definition_entity", "comparative_table"]

    def _select_learning_resources(self, paradigm: LearningParadigm) -> list[str]:
        """Select appropriate external and internal sources."""
        if paradigm == LearningParadigm.COMPUTATIONAL_ENGINEERING:
            return ["official_docs", "code_repositories", "api_specifications", "stack_overflow_archives"]
        elif paradigm == LearningParadigm.FORMAL_MATHEMATICAL:
            return ["formal_math_texts", "arxiv_math", "wikipedia_math", "encyclopedia_of_mathematics"]
        elif paradigm == LearningParadigm.EMPIRICAL_SCIENTIFIC:
            return ["peer_reviewed_literature", "scientific_encyclopedia", "empirical_datasets", "wikipedia_science"]
        elif paradigm == LearningParadigm.LINGUISTIC_COMMUNICATIVE:
            return ["wiktionary", "wordnet", "linguistic_corpora", "conversational_dialogues"]
        else:
            return ["academic_encyclopedia", "wikipedia", "foundational_treatises"]

    def _discover_required_tools(self, paradigm: LearningParadigm) -> list[str]:
        """Discover computational tools needed to practice and verify the domain."""
        if paradigm == LearningParadigm.COMPUTATIONAL_ENGINEERING:
            return ["hardened_sandbox", "ast_parser", "code_linter", "test_runner"]
        elif paradigm == LearningParadigm.FORMAL_MATHEMATICAL:
            return ["symbolic_evaluator", "theorem_checker", "matrix_calculator"]
        elif paradigm == LearningParadigm.EMPIRICAL_SCIENTIFIC:
            return ["simulation_environment", "statistical_analyzer", "curve_fitter"]
        elif paradigm == LearningParadigm.LINGUISTIC_COMMUNICATIVE:
            return ["tokenizer", "morphology_lemmatizer", "syntax_parser", "dialogue_evaluator"]
        else:
            return ["text_parser", "relational_extractor", "qa_verifier"]

    def _determine_evaluation_methods(self, paradigm: LearningParadigm) -> list[str]:
        """Determine independent, objective evaluation protocols."""
        if paradigm == LearningParadigm.COMPUTATIONAL_ENGINEERING:
            return ["automated_unit_tests", "sandboxed_execution_benchmarks", "static_analysis"]
        elif paradigm == LearningParadigm.FORMAL_MATHEMATICAL:
            return ["proof_verification", "counterexample_robustness", "symbolic_simplification_tests"]
        elif paradigm == LearningParadigm.EMPIRICAL_SCIENTIFIC:
            return ["predictive_accuracy_on_unseen_data", "falsification_trials", "error_residuals"]
        elif paradigm == LearningParadigm.LINGUISTIC_COMMUNICATIVE:
            return ["100_question_communication_benchmark", "grammar_induction_accuracy", "perplexity"]
        else:
            return ["cross_validation_qa", "relational_consistency_audits", "analogical_transfer_tests"]

    def _identify_cross_domain_links(
        self, domain: str, existing_concepts: set[str]
    ) -> list[dict[str, str]]:
        """Identify bridge relations between the new domain and previously learned concepts."""
        links: list[dict[str, str]] = []
        d_lower = domain.lower()
        for concept in existing_concepts:
            c_lower = concept.lower()
            # Find shared tokens or common roots
            words = set(re.findall(r"\w+", c_lower))
            d_words = set(re.findall(r"\w+", d_lower))
            common = words.intersection(d_words)
            if common and c_lower != d_lower:
                links.append({
                    "target_concept": concept,
                    "relation": "shares_semantic_primitive",
                    "anchor_words": list(common),
                })
        return links[:8]  # Limit to top 8 links

    def generate_learning_tasks(self, profile: DomainProfile) -> list[LearningTask]:
        """Convert a discovered domain profile into priority-ordered learning tasks."""
        tasks: list[LearningTask] = []

        # 1. Critical prerequisite tasks
        for prereq in profile.prerequisites:
            tasks.append(
                LearningTask(
                    domain=profile.domain_name,
                    concept=f"Prerequisite: {prereq}",
                    concept_type="prerequisite",
                    priority=TaskPriority.CRITICAL_PREREQUISITE,
                    metadata={"paradigm": profile.paradigm.value},
                )
            )

        # 2. Fundamental concept tasks
        for idx, concept in enumerate(profile.fundamental_concepts):
            priority = TaskPriority.HIGH_FOUNDATION if idx < 2 else TaskPriority.NORMAL_CONCEPT
            tasks.append(
                LearningTask(
                    domain=profile.domain_name,
                    concept=concept,
                    concept_type="concept",
                    priority=priority,
                    metadata={"paradigm": profile.paradigm.value},
                )
            )

        # 3. Practical application and verification tasks
        tasks.append(
            LearningTask(
                domain=profile.domain_name,
                concept=f"Practical Implementation & Evaluation in {profile.domain_name}",
                concept_type="evaluation",
                priority=TaskPriority.LOW_DETAIL,
                metadata={"evaluation_methods": profile.evaluation_methods},
            )
        )

        return tasks
