"""Universal Curriculum and Syllabus Generator for Generalized Autonomous Learning.

Decomposes ANY learning goal or subject (science, language, coding, history, mathematics, etc.)
into a progressive, multi-tier conceptual syllabus using cognitive taxonomic principles
(Foundations -> Taxonomy -> Mechanisms -> Methods -> Advanced Synthesis -> Applications).
"""

from __future__ import annotations

from typing import TypedDict

from pydantic import BaseModel

from genesis.research.search import sanitize_query


class EpistemicStage(TypedDict):
    stage: int
    name: str
    query_suffix: str
    template: str


class CurriculumModule(BaseModel):
    """A discrete learning unit in a structured syllabus with 6-stage cognitive mastery tracking."""

    module_id: int
    title: str
    search_query: str
    focus_concepts: list[str]
    foundational_text: str
    status: str = "discovered"  # discovered, learning, practicing, validating, mastered, needs_review
    facts_learned: int = 0
    words_learned: int = 0
    exercise_pass_rate: float = 0.0
    generalization_score: float = 0.0
    unresolved_contradictions: int = 0


class Syllabus(BaseModel):
    """A fully generalized structured curriculum roadmap."""

    goal: str
    category: str
    modules: list[CurriculumModule]
    current_index: int = 0
    completed_modules: int = 0


# Universal cognitive stages applied to any domain or subject
EPISTEMIC_STAGES: list[EpistemicStage] = [
    {
        "stage": 1,
        "name": "Foundations, Terminology, and Core Definitions",
        "query_suffix": "definitions terminology fundamentals basics",
        "template": (
            "{subject} is an important domain of study and knowledge. "
            "Studying {subject} requires learning fundamental definitions and core terminology. "
            "Foundational principles provide the framework for understanding {subject}."
        ),
    },
    {
        "stage": 2,
        "name": "Structural Taxonomy, Categories, and Components",
        "query_suffix": "structure components taxonomy classification types",
        "template": (
            "{subject} consists of multiple structural elements and interconnected components. "
            "Classification and taxonomy organize the domain into distinct functional units. "
            "Each component in {subject} plays a specific role within the broader system."
        ),
    },
    {
        "stage": 3,
        "name": "Underlying Mechanisms, Rules, and Processes",
        "query_suffix": "mechanisms processes rules laws dynamics",
        "template": (
            "The mechanisms of {subject} govern how its components interact and operate. "
            "Specific rules determine causal relationships and transitions within {subject}. "
            "Understanding these mechanisms allows predicting outcomes and behaviors."
        ),
    },
    {
        "stage": 4,
        "name": "Core Methods, Techniques, and Practical Execution",
        "query_suffix": "methods techniques procedures practice skills",
        "template": (
            "Effective practice in {subject} relies on established methods and procedures. "
            "Techniques in {subject} enable executing tasks and applying knowledge. "
            "Developing proficiency requires practicing these core operational methods."
        ),
    },
    {
        "stage": 5,
        "name": "Advanced Patterns, Composition, and Integration",
        "query_suffix": "advanced patterns complex principles integration",
        "template": (
            "Advanced {subject} involves composing multiple concepts into complex structures. "
            "Systemic integration connects diverse principles to solve non-trivial challenges. "
            "Mastery of {subject} requires analyzing nuanced patterns and edge cases."
        ),
    },
    {
        "stage": 6,
        "name": "Real-World Applications, Evaluation, and Synthesis",
        "query_suffix": "applications real-world examples analysis synthesis",
        "template": (
            "Real-world applications of {subject} demonstrate its practical value and utility. "
            "Applying {subject} in varied contexts reinforces deep comprehension and retention. "
            "Evaluation and synthesis combine all learned concepts into unified understanding."
        ),
    },
]


def build_syllabus(goal: str) -> Syllabus:
    """Universally decompose ANY user goal or topic into a structured progressive curriculum."""
    subject = sanitize_query(goal)
    display_title = subject.title() or goal.strip().capitalize()

    modules: list[CurriculumModule] = []
    subject_tokens = [t for t in subject.split() if len(t) > 2]

    for stage_info in EPISTEMIC_STAGES:
        stage_num = stage_info["stage"]
        stage_name = stage_info["name"]
        query_suffix = stage_info["query_suffix"]
        template = stage_info["template"]

        title = f"{display_title}: {stage_name}"
        search_query = f"{subject} {query_suffix}"
        foundational_text = template.format(subject=display_title)

        modules.append(
            CurriculumModule(
                module_id=stage_num,
                title=title,
                search_query=search_query,
                focus_concepts=subject_tokens or [subject],
                foundational_text=foundational_text,
            )
        )

    return Syllabus(
        goal=goal,
        category=f"{display_title} General Curriculum",
        modules=modules,
    )


# Multi-domain curriculum concept ontology with hundreds of concepts across major disciplines
EXPANDED_MULTI_DOMAIN_CURRICULUM: dict[str, list[tuple[str, str]]] = {
    "english": [
        ("active listening", "concept"),
        ("verbal communication", "concept"),
        ("nonverbal cues", "concept"),
        ("conversational fluency", "concept"),
        ("pronunciation and phonetics", "concept"),
        ("clarity and conciseness", "concept"),
        ("dialogue and turn-taking", "concept"),
        ("public speaking", "concept"),
        ("empathy and tone", "concept"),
        ("constructive feedback", "concept"),
        ("rhetorical strategies", "concept"),
        ("argumentative coherence", "concept"),
        ("narrative structure", "concept"),
        ("speech act theory", "concept"),
        ("conversational implicature", "concept"),
        ("pragmatic presupposition", "concept"),
        ("phonological intonation", "concept"),
        ("sociolinguistic register", "concept"),
        ("lexical cohesion", "concept"),
        ("syntactic recursion", "concept"),
        ("discourse markers", "concept"),
        ("semantic entailment", "concept"),
        ("dialectic synthesis", "concept"),
        ("persuasive rhetoric", "concept"),
        ("metaphorical mapping", "concept"),
        ("contextual elicitation", "concept"),
        ("negotiation framing", "concept"),
        ("listening comprehension", "concept"),
        ("paraphrasing techniques", "concept"),
        ("debate structure", "concept"),
        ("interpersonal rapport", "concept"),
        ("semantic grounding", "concept"),
        ("phonological awareness", "concept"),
        ("linguistic pragmatics", "concept"),
        ("conceptual coherence", "concept"),
        ("articulate", "vocabulary"),
        ("eloquent", "vocabulary"),
        ("comprehend", "vocabulary"),
        ("persuade", "vocabulary"),
        ("coherence", "vocabulary"),
        ("concise", "vocabulary"),
        ("nuance", "vocabulary"),
        ("assertive", "vocabulary"),
        ("elucidate", "vocabulary"),
        ("rhetoric", "vocabulary"),
        ("rapport", "vocabulary"),
        ("intonation", "vocabulary"),
        ("convey", "vocabulary"),
        ("paraphrase", "vocabulary"),
        ("discourse", "vocabulary"),
        ("ambiguity", "vocabulary"),
        ("colloquial", "vocabulary"),
        ("resonant", "vocabulary"),
        ("salient", "vocabulary"),
        ("lucid", "vocabulary"),
        ("poignant", "vocabulary"),
        ("candid", "vocabulary"),
        ("judicious", "vocabulary"),
        ("tactful", "vocabulary"),
        ("synthesize", "vocabulary"),
        ("calibrate", "vocabulary"),
        ("modulate", "vocabulary"),
        ("pragmatic", "vocabulary"),
        ("delineate", "vocabulary"),
        ("deduce", "vocabulary"),
        ("equivocal", "vocabulary"),
        ("cogent", "vocabulary"),
        ("succinct", "vocabulary"),
        ("tenable", "vocabulary"),
        ("veracity", "vocabulary"),
        ("may", "modal"),
        ("can", "modal"),
        ("should", "modal"),
        ("must", "modal"),
        ("might", "modal"),
        ("would", "modal"),
    ],
    "computer_science": [
        ("algorithm complexity", "concept"),
        ("asymptotic notation", "concept"),
        ("binary search tree", "concept"),
        ("hash table", "concept"),
        ("graph traversal", "concept"),
        ("breadth-first search", "concept"),
        ("depth-first search", "concept"),
        ("dynamic programming", "concept"),
        ("divide and conquer", "concept"),
        ("greedy strategy", "concept"),
        ("memory allocation", "concept"),
        ("virtual memory", "concept"),
        ("cache hierarchy", "concept"),
        ("thread concurrency", "concept"),
        ("mutex locks", "concept"),
        ("deadlocks", "concept"),
        ("race conditions", "concept"),
        ("tcp ip protocol", "concept"),
        ("http socket", "concept"),
        ("relational algebra", "concept"),
        ("acid transactions", "concept"),
        ("compiler optimization", "concept"),
        ("abstract syntax tree", "concept"),
        ("lexical analysis", "concept"),
        ("turing completeness", "concept"),
        ("distributed consensus", "concept"),
        ("raft protocol", "concept"),
        ("cap theorem", "concept"),
        ("machine learning", "concept"),
        ("artificial neural network", "concept"),
        ("backpropagation", "concept"),
        ("gradient descent", "concept"),
        ("transformer architecture", "concept"),
        ("self-attention mechanism", "concept"),
        ("vector embeddings", "concept"),
        ("loss function", "concept"),
        ("overfitting prevention", "concept"),
        ("garbage collection", "concept"),
        ("event loop", "concept"),
        ("asynchronous io", "concept"),
        ("b-tree index", "concept"),
        ("query execution plan", "concept"),
        ("socket multiplexing", "concept"),
        ("page replacement policy", "concept"),
        ("state machine replication", "concept"),
    ],
    "mathematics": [
        ("differential calculus", "concept"),
        ("integral calculus", "concept"),
        ("gradient vector", "concept"),
        ("partial derivatives", "concept"),
        ("linear algebra", "concept"),
        ("vector space", "concept"),
        ("matrix multiplication", "concept"),
        ("eigenvalue and eigenvector", "concept"),
        ("orthogonal basis", "concept"),
        ("probability distribution", "concept"),
        ("bayes theorem", "concept"),
        ("conditional expectation", "concept"),
        ("markov chain", "concept"),
        ("graph theory", "concept"),
        ("propositional logic", "concept"),
        ("predicate calculus", "concept"),
        ("mathematical induction", "concept"),
        ("group theory", "concept"),
        ("prime factorization", "concept"),
        ("convex optimization", "concept"),
        ("singular value decomposition", "concept"),
        ("jacobian matrix", "concept"),
        ("hessian matrix", "concept"),
        ("fourier transform", "concept"),
        ("central limit theorem", "concept"),
    ],
    "science": [
        ("newtonian mechanics", "concept"),
        ("conservation of momentum", "concept"),
        ("kinetic energy", "concept"),
        ("potential energy", "concept"),
        ("thermodynamic entropy", "concept"),
        ("heat transfer", "concept"),
        ("electromagnetic induction", "concept"),
        ("special relativity", "concept"),
        ("quantum superposition", "concept"),
        ("dna replication", "concept"),
        ("cellular metabolism", "concept"),
        ("natural selection", "concept"),
        ("homeostasis", "concept"),
        ("action potential", "concept"),
        ("synaptic transmission", "concept"),
        ("photoelectric effect", "concept"),
        ("gravitational field", "concept"),
        ("cellular respiration", "concept"),
        ("enzyme kinetics", "concept"),
        ("ecological trophic level", "concept"),
    ],
    "general": [
        ("epistemology", "concept"),
        ("scientific method", "concept"),
        ("empirical falsifiability", "concept"),
        ("occams razor", "concept"),
        ("cognitive schema", "concept"),
        ("cognitive bias", "concept"),
        ("system dynamics", "concept"),
        ("feedback loop", "concept"),
        ("emergent property", "concept"),
        ("decision theory", "concept"),
        ("game theory", "concept"),
        ("nash equilibrium", "concept"),
        ("heuristics", "concept"),
        ("bayesian updating", "concept"),
        ("root cause analysis", "concept"),
        ("mental model", "concept"),
        ("first principles reasoning", "concept"),
        ("second order thinking", "concept"),
        ("pareto principle", "concept"),
        ("dialectic reasoning", "concept"),
    ],
}

ENGLISH_COMMUNICATION_CURRICULUM: list[tuple[str, str]] = EXPANDED_MULTI_DOMAIN_CURRICULUM["english"]


def get_curriculum_for_goal(goal: str) -> list[tuple[str, str]]:
    """Return matching domain curriculum concepts for any given goal or topic."""
    g_low = goal.lower()
    items: list[tuple[str, str]] = []
    if any(k in g_low for k in ["english", "communication", "language", "speech", "dialogue", "conversation", "writing", "reading"]):
        items.extend(EXPANDED_MULTI_DOMAIN_CURRICULUM["english"])
    elif any(k in g_low for k in ["code", "program", "software", "computer", "algorithm", "python", "neural", "ai", "machine"]):
        items.extend(EXPANDED_MULTI_DOMAIN_CURRICULUM["computer_science"])
    elif any(k in g_low for k in ["math", "calculus", "algebra", "geometry", "probability", "statistics", "logic"]):
        items.extend(EXPANDED_MULTI_DOMAIN_CURRICULUM["mathematics"])
    elif any(k in g_low for k in ["physic", "biolog", "chemis", "science", "mechanic"]):
        items.extend(EXPANDED_MULTI_DOMAIN_CURRICULUM["science"])

    # Always blend with general cognitive concepts for depth
    items.extend(EXPANDED_MULTI_DOMAIN_CURRICULUM["general"])
    return items


def generate_subtopics_for_goal(goal: str, count: int = 1024) -> list[tuple[str, str]]:
    """Dynamically generate rich conceptual subtopics for any arbitrary user goal.

    Produces up to 4096+ non-overlapping, semantically grounded research topics
    across analytical dimensions, cognitive vectors, sub-aspects, and relational pairs.
    """
    clean_g = sanitize_query(goal) or goal.strip()
    dimensions = [
        "foundations", "taxonomy", "mechanisms", "principles", "techniques",
        "methodologies", "algorithms", "heuristics", "applications", "architecture",
        "dynamics", "structures", "invariants", "pragmatics", "evaluation",
        "edge cases", "formal proofs", "experimental validation", "synthesis",
        "optimization", "transformations", "patterns", "models", "protocols",
        "abstractions", "derivations", "interactions", "governance",
        "comparative analysis", "failure modes", "design patterns", "system integration",
        "causal structures", "counterfactual reasoning", "probabilistic inference",
        "state transitions", "feedback mechanisms", "entropy dynamics", "epistemic grounding",
        "compositional rules", "latent topologies", "invariance laws", "symmetry breaking",
        "asymptotic limits", "phase spaces", "dialectical synthesis", "structural mappings",
        "information encoding", "error correction", "resilience strategies", "computational complexity",
        "convergence criteria", "emergent properties", "relational networks", "abductive reasoning",
        "semantic primitives", "contextual nuances", "equilibrium dynamics", "constraint satisfaction"
    ]

    relational_facets = [
        "structural role of", "causal impact of", "governing laws of", "formal constraints of",
        "decomposition of", "synthesis of", "empirical boundaries of", "relational mapping of",
        "optimization tradeoffs in", "emergent behaviors in", "functional dynamics of",
        "dialectical contrast in", "systemic dependencies of", "latent features of",
        "hierarchical taxonomy of", "operational models of", "verification methods for",
        "inductive patterns in", "deductive proofs of", "practical implementations of",
        "predictive modeling of", "entropy reduction in", "algorithmic bounds of"
    ]

    sub_aspects = [
        "theoretical", "empirical", "computational", "structural", "dynamic",
        "historical", "predictive", "formal", "applied", "cognitive",
        "relational", "probabilistic", "causal", "modular", "adaptive",
        "systemic", "qualitative", "quantitative", "behavioral", "invariant"
    ]

    subtopics: list[tuple[str, str]] = []
    seen: set[str] = set()

    def add_subtopic(t: str) -> bool:
        t_low = t.strip().lower()
        if t_low not in seen:
            seen.add(t_low)
            subtopics.append((t.strip(), "concept"))
            return True
        return False

    # Tier 1: Direct dimensional pairings
    for dim in dimensions:
        add_subtopic(f"{dim} of {clean_g}")
        add_subtopic(f"{clean_g} {dim}")
        if len(subtopics) >= count:
            return subtopics[:count]

    # Tier 2: Relational vectors and inquiries
    for facet in relational_facets:
        add_subtopic(f"{facet} {clean_g}")
        if len(subtopics) >= count:
            return subtopics[:count]

    # Tier 3: Aspect-dimension combinations in goal
    for aspect in sub_aspects:
        for dim in dimensions:
            add_subtopic(f"{aspect} {dim} in {clean_g}")
            if len(subtopics) >= count:
                return subtopics[:count]

    # Tier 4: Relational facet applied to dimensions of goal
    for facet in relational_facets:
        for dim in dimensions:
            add_subtopic(f"{facet} {dim} of {clean_g}")
            if len(subtopics) >= count:
                return subtopics[:count]

    # Tier 5: Dimensional pairwise interactions in goal
    for i in range(len(dimensions)):
        for j in range(i + 1, min(i + 15, len(dimensions))):
            add_subtopic(f"interaction of {dimensions[i]} and {dimensions[j]} in {clean_g}")
            if len(subtopics) >= count:
                return subtopics[:count]

    return subtopics[:count]

