# Genesis Core: Conversational Intelligence Research and Architecture

> **Document Type:** Research and proposed architecture
> **Target Subsystem:** Genesis Communication & Conversational Intelligence Subsystem (CCS / `src/genesis/communication`)  
> **Status:** Early prototype and ongoing research; not production-ready
> **Last updated:** December 2026

> This document mixes literature review, design proposals, and older project
> descriptions. It is not evidence that open-ended conversational intelligence,
> zero hallucinations, or the full architecture has been achieved. Prototype
> modules exist, but their integration and reliability vary. See the
> [Project Status and Roadmap](PROJECT_STATUS_AND_ROADMAP.md) for what is present
> and what remains unproven.

---

## Executive Summary

This research note explores a modular design for conversational systems. It uses
the following areas as research dimensions, not as claims that Genesis currently
solves them:
1. **Linguistic & Morphosyntactic Perception:** Resolving lexical heads, dependencies, and compositional semantics.
2. **Pragmatics & Speech Acts:** Inferring illocutionary force (Austin, Searle), conversational implicatures (Grice), and indirect requests.
3. **Dialogue State & Common Ground:** Maintaining shared mental models, mutual beliefs (Clark's Grounding), discourse history, and coreference chains.
4. **Affective & Social Alignment:** Recognizing emotional appraisal dimensions, empathy, politeness registers, and embodiment self-awareness.
5. **Contextual Reasoning & Discourse Management:** Orchestrating conversation trajectories across mixed initiatives: casual rapport, Socratic inquiry, pedagogical explanation, debate/argumentation, and topic steering.
6. **Surface Realization & NLG:** Generating coherent, syntactically varied, discourse-connected language grounded strictly in verified memory.
7. **Reflective Self-Evaluation:** Quantitatively scoring conversations across faithfulness, empathy, coherence, and safety without hallucination.

The note reviews **Uber Plato**, **Meta ParlAI**, **ConvLab-3**, **spaCy**,
**Sentence-Transformers**, **LangGraph**, and **DeepEval**, and proposes ideas for
experimentation in Genesis. Any component described below must be verified
against the current source, tests, and measured behavior. The proposed stack is
not a completed or validated end-to-end architecture.

---

## 1. Deconstruction of Reference Architectures

```mermaid
graph TD
    subgraph Primary Reference Systems
        P1["Uber Plato<br/>(Modular DM, DST, Agenda-based Simulation)"]
        P2["Meta ParlAI<br/>(World-Agent, EmpatheticDialogues, BST, Persona)"]
        P3["ConvLab-3<br/>(Ontologies, Multi-Domain DST, User Simulator)"]
    end

    subgraph Supporting Infrastructure
        S1["spaCy<br/>(Token Lattice, Dep Parsing, Lemmatization)"]
        S2["Sentence-Transformers<br/>(Bi-Encoder Semantic Similarity, Cross-Ranking)"]
        S3["LangGraph<br/>(Cyclic Graph Execution, Checkpointing, State Reducers)"]
        S4["DeepEval<br/>(Unit-Testing Dialog Metrics, G-Eval, Faithfulness)"]
    end

    subgraph Integrated Genesis CCS
        G["Genesis Conversational Core<br/>(Neuro-Symbolic, 0-API, Grounded Common Ground)"]
    end

    P1 --> G
    P2 --> G
    P3 --> G
    S1 --> G
    S2 --> G
    S3 --> G
    S4 --> G
```

### 1.1 Uber Plato Research Dialogue System
- **Core Philosophy:** Strictly modular, statistical, and rule-governed task-oriented dialogue (TOD) framework.
- **Key Architectural Modules:**
  - `NLU`: Converts text utterances into communicative acts $\text{Act}(s_1=v_1, s_2=v_2)$.
  - `DST` (Dialogue State Tracking): Aggregates observed acts into an ongoing belief distribution over domain slots and conversational flags.
  - `Dialogue Policy / DM`: Maps dialogue state to system communicative acts using MDPs, reinforcement learning, or rule-based hierarchical agenda stacks.
  - `NLG`: Realizes communicative acts into surface text using template-based or neural conditional decoders.
- **Key Reusable Algorithms & Data Structures:**
  - **Standard Communicative Act Representation:** Typed communicative tuples `DialogueAct(intent, parameters)`.
  - **Hierarchical Agenda-Based Policy:** Maintaining an agenda stack of conversational commitments that dynamically push sub-dialogues and pop when fulfilled.
- **Limitations:** Optimized primarily for transactional, closed-domain task fulfillment (booking restaurants, booking taxis). Cannot natively handle fluid open-domain chit-chat, emotional shifts, or Socratic pedagogical debates.

### 1.2 Meta ParlAI
- **Core Philosophy:** Unified multi-task conversational ecosystem connecting agents in interactive worlds.
- **Key Architectural Concepts:**
  - **World-Agent Abstraction:** Unified protocol where every agent implements `observe(action)` and `act()`. The `World` orchestrates turn-taking via `world.parley()`.
  - **EmpatheticDialogues (Rashkin et al.):** Recognizes 32 emotional situation appraisal categories (e.g., *afraid, proud, embarrassed, devastated, grateful*) and maps appraisal to empathetic response strategies (acknowledgment, validation, exploratory questioning).
  - **PersonaChat (Zhang et al.):** Explicit conditioning on a set of consistent personal persona traits, preventing contradictory self-assertions across long interactions.
  - **BlendedSkillTalk (BST) (Smith et al.):** Dynamically blends four distinct conversational modes into a single conversation:
    1. Persona consistency
    2. Knowledge-grounded reasoning (Wizard of Wikipedia)
    3. Empathetic engagement
    4. Open-ended conversational chit-chat
- **Key Reusable Primitives:**
  - Situation appraisal taxonomy and emotional regulation strategies.
  - Multi-task conversational mode blending.
- **Limitations:** Heavily dependent on fine-tuned transformer weights (Seq2Seq, BlenderBot, LLaMA) with high parameter count and GPU requirements; tends to hallucinate facts without external verification loops.

### 1.3 ConvLab-3 (Tsinghua / Conversational AI)
- **Core Philosophy:** End-to-end and modular conversational workbench with cross-domain transfer learning and comprehensive dialogue state tracking.
- **Key Architectural Concepts:**
  - Multi-intent dialogue act ontology: Explicit division into `Inform`, `Request`, `Confirm`, `Affirm`, `Negate`, `ChitChat`, `Clarify`, `Recommend`.
  - State representations: Explicit representation of user constraints, system offers, unresolved queries, and historical slot-value commitments.
  - User Modeling: Agenda-based user simulator (ABUS) with pushdown automata to model realistic human conversational behaviors, interruptions, and misunderstandings.
- **Key Reusable Primitives:**
  - Rich Dialogue Act ontologies with slot-value confidence vectors.
  - Agenda-based multi-turn state tracking with repair mechanisms for speech-act misunderstandings.

### 1.4 spaCy (Explosion AI)
- **Core Philosophy:** Industrial-strength, high-speed linguistic pipeline with deterministic token-level attributes.
- **Key Architectural Components:**
  - Tokenization lattice with token boundaries, whitespace preservation, and morphological lemma lookup.
  - Part-of-Speech (POS) tagging (Universal POS tags) and syntactic dependency parsing (head tokens, dependency relations: `nsubj`, `dobj`, `prep`, `attr`, `relcl`).
  - Rule-based `Matcher` and `DependencyMatcher` for compiling syntactic trees into semantic extraction patterns.
- **Key Reusable Primitives:**
  - Fast, dependency-guided entity and predicate extraction without deep learning overhead.
  - Accurate pronoun antecedent identification via syntactic head-walking and grammatical agreement (number, gender, animacy).

### 1.5 Sentence-Transformers (Hugging Face / UKPLab)
- **Core Philosophy:** Dense semantic metric spaces where cosine similarity reflects semantic textual similarity (STS).
- **Key Architectural Primitives:**
  - Bi-encoders for independent representation calculation: $s(u, v) = \frac{u \cdot v}{\|u\|_2 \|v\|_2}$.
  - Poly-encoders / Cross-encoders for contextual reranking of candidate responses against conversation history.
- **Zero-Dependency Lightweight Adaptation for Genesis:**
  - A pure-python dense embedding approximation combining:
    1. Pointwise Mutual Information (PMI) semantic graph embeddings (from Genesis `aura.learning.concept_formation`).
    2. BM25 / token-overlap lexical scoring.
    3. Structural graph walk distance in `SemanticMemory`.

### 1.6 LangGraph (LangChain AI)
- **Core Philosophy:** Cyclical, state-machine-driven agent orchestration.
- **Key Architectural Primitives:**
  - **StateGraph:** A directed graph where nodes are deterministic or model-based transformers and edges represent state-conditional branches.
  - **State Reducers:** Deterministic functions that combine prior state with node outputs (e.g., appending turns, merging discovered entities, updating belief distribution).
  - **Memory Persistence & Checkpointing:** Versioned snapshots of conversational state at every turn, enabling rollback, replay, and human-in-the-loop corrections.
- **Key Reusable Primitives:**
  - Explicit multi-stage cyclical dialogue state graph:
    $$\text{Perceive} \rightarrow \text{Discourse Analysis} \rightarrow \text{Intent/Pragmatics} \rightarrow \text{Epistemic Check} \rightarrow \text{Plan Action} \rightarrow \text{Realize Surface} \rightarrow \text{Self-Critique}$$

### 1.7 DeepEval (Confident AI)
- **Core Philosophy:** Unit-testing mindset applied to conversational validation.
- **Key Metrics & Algorithms:**
  - **Conversational Completeness:** Did the agent resolve all goals introduced across turns?
  - **Faithfulness / Grounding Score:** Are claims in the response strictly entailed by the reference knowledge base (zero hallucination)?
  - **Answer Relevancy:** Semantic cosine distance between user intent and response content.
  - **Conversational Roleplay / Persona Fidelity:** Absence of persona drift or contradiction of embodiment axioms.
  - **Toxicity & Politeness Scoring:** Adherence to cooperative conversational norms.

---

## 2. Comparative Matrix: Strengths & Limitations

| Dimension | Plato (Uber) | ParlAI (Meta) | ConvLab-3 | spaCy | LangGraph | DeepEval | **Genesis Research Target (Unverified)** |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Primary Goal** | Task-oriented dialogue | Research / Multi-task | Multi-domain TOD | Linguistic parsing | Agent workflows | LLM test evaluation | **Explore grounded conversational behavior; broad ability not established** |
| **External API / GPU Cost** | High (Torch models) | Extremely High (LLMs) | High (Transformers) | Low (CPU optimized) | Variable (API based) | Variable (API based) | **Measure per workflow; no blanket project-wide claim** |
| **Epistemic Truthfulness** | Moderate (Slot values) | Variable by model/task | Moderate (DB lookup) | N/A | Variable (Prompting) | Evaluation capability | **Grounding is a target requiring independent measurement** |
| **Empathy & Emotion** | None | Dataset/model dependent | None | None | None | Metric only | **Prototype appraisal components; quality unestablished** |
| **Pragmatic Understanding** | Basic (Slot intents) | Implicit (Neural) | Moderate (Dialogue acts) | Dependency rules | Conditional branching | Metric only | **Prototype rules; robustness unestablished** |
| **Long-Term Memory** | Session only | Episodic memory modules| Session only | N/A | Checkpointed state | Metric only | **Memory components exist; cross-system retention unverified** |
| **Discourse Trajectories** | Fixed agenda | Open unconstrained | Slot agendas | N/A | Graph transitions | Test suites | **Multi-turn planning is a research target** |

---

## 3. Historical Gap Analysis and Research Questions

The following list came from an earlier design iteration. It is not a current
audit and should not be read as a claim that the listed gaps remain unchanged:

1. **Communication Gateway:** [`gateway.py`](../src/genesis/communication/gateway.py) was described as a stub in the original draft. It now contains a prototype pipeline; this historical observation is not a current code assessment.
2. **Coarse-Grained Pragmatics:** The intent parser classified utterances using surface regex heuristics, failing to detect indirect speech acts (e.g., *"It's quite chilly in here"* as a request to close the window, or *"I don't know anything about recursion"* as a pedagogy request).
3. **Absence of Systematic Affective Appraisal:** No structured representation of user emotion or social sentiment beyond basic dictionary lookups.
4. **Lack of Common Ground Tracking:** Herbert Clark's grounding theory (presentations, acknowledgments, mutual beliefs, and repair signals) was absent from multi-turn state.
5. **Rigid Surface Realization:** Response templates lacked microplanning, discourse connectors (e.g., *"Furthermore"*, *"On the other hand"*, *"Consequently"*), and stylistic register adaptation.
6. **No Argumentation & Debate Modeling:** When engaging in philosophical or technical discussions, Genesis had no formal representation of premises, claims, counter-arguments, and synthesis (Toulmin argument model).

---

## 4. Proposed Conversational Architecture

The diagram below is a target design for research. The current repository has
communication modules and orchestration code, but this diagram does not assert
that every stage is implemented, connected, reliable, or evaluated.

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                        GENESIS CONVERSATIONAL INTELLIGENCE STACK                       │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ Layer 1: LINGUISTIC PERCEPTION (spaCy-inspired)                                        │
│   • Tokenization Lattice • Morphological Lemmatizer • POS Tagger                       │
│   • Syntactic Dependency Matcher • Grammatical Agreement Engine                        │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ Layer 2: SEMANTIC & PRAGMATIC UNDERSTANDING (Plato/ConvLab-3-inspired)                │
│   • Communicative Speech-Act Classifier (Searle/Austin: Assertive, Directive, etc.)    │
│   • Gricean Implicature & Indirect Request Decoder                                     │
│   • Polysemy & Word-Sense Disambiguator (Active Goal & Topic Anchored)                │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ Layer 3: AFFECTIVE & SOCIAL COGNITION (ParlAI EmpatheticDialogues-inspired)           │
│   • 32-Dimension Situation Appraisal Engine (Emotion & Intensity Tracking)             │
│   • Politeness Register Selector (Brown & Levinson Face Theory)                       │
│   • Humour, Banter, & Non-Biological Embodiment Invariant Guardrails                   │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ Layer 4: COMMON GROUND & DIALOGUE STATE TRACKING (Clark's Grounding + LangGraph)       │
│   • Anaphora & Coreference Resolution • Topic Stack & Discourse Trajectory             │
│   • User Profile & Epistemic Belief Tracker (Shared Knowledge vs Unverified Believed)  │
│   • Repair & Clarification State Machine                                               │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ Layer 5: CONVERSATIONAL REASONING & STRATEGY PLANNING (BlendedSkillTalk + Socratic)   │
│   • Mixed-Initiative Multi-Strategy Selector:                                          │
│       - Casual Chit-Chat / Social Rapport                                              │
│       - Empathetic Reflection & Emotional Support                                      │
│       - Socratic Pedagogical Tutoring (Scaffolding & Hint Generation)                  │
│       - Philosophical & Technical Argumentation (Toulmin Model: Claim/Warrant/Rebuttal)│
│       - Direct Capability Execution & Grounded QA                                      │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ Layer 6: GROUNDED NATURAL LANGUAGE GENERATION (Deep NLG Pipeline)                     │
│   • Microplanner: Selects propositions, discourse relations, and sentence boundaries   │
│   • Surface Realization: Inflection, article agreement ('a' vs 'an'), non-repetition   │
│   • Zero-Dictionary-Leak Filter: Strict suppression of raw lexicographical artifacts    │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ Layer 7: QUANTITATIVE SELF-EVALUATION & BENCHMARKING (DeepEval-inspired)               │
│   • Multi-Turn Conversational Completeness Metric                                      │
│   • Grounding & Factual Faithfulness Metric (Zero Hallucination)                       │
│   • Pragmatic Appropriateness & Empathy Scorecard                                      │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

### Proposed Component Specifications

The subsections below describe candidate designs and evaluation ideas. Their
presence in this document is not a statement that they are implemented as
specified.

#### A. Speech Act & Pragmatics Research (`src/genesis/communication/dialogue/pragmatics.py`)
The prototype includes a pragmatics module. Further research could test how well
it classifies Searle’s five communicative categories:
- **Assertives:** Informing, claiming, stating beliefs.
- **Directives:** Requests, commands, queries, invitations.
- **Commissives:** Promises, commitments, offers.
- **Expressives:** Apologies, greetings, gratitude, emotional disclosures.
- **Declarations:** Direct modifications of conversational state.
Reliable detection of Gricean implicature, sarcasm, understatement, and indirect
speech acts remains an evaluation goal, not an established capability.

#### B. Affective & Social Alignment Research (`src/genesis/communication/dialogue/affect.py`)
The prototype includes affect-related components. A 32-class appraisal taxonomy
is a design reference, not a validated classifier:
- **Positive:** *proud, excited, joyful, grateful, hopeful, confident, content, impressed*.
- **Negative:** *frustrated, anxious, lonely, devastated, angry, ashamed, jealous, disgusted*.
- **Neutral/Reflective:** *nostalgic, curious, surprised, sentimental, pensive*.
Valence, arousal, and dominance estimates require validation against independent
labels before being treated as meaningful measures of user emotion.

#### C. Common Ground & Discourse Research (`src/genesis/communication/dialogue/grounding.py`)
The proposed model uses four states for shared topics and entities:
1. `PROPOSED`: Introduced by one participant.
2. `ACKNOWLEDGED`: Received and acknowledged by the other.
3. `CONFIRMED`: Explicitly ratified or built upon; belongs to **Mutual Common Ground**.
4. `CHALLENGED_OR_REPAIRED`: Contested or corrected; triggers clarification sub-dialogue.

#### D. Socratic & Argumentation Research (`src/genesis/communication/response/socratic.py`)
These are proposed behaviors to evaluate, not claims of advanced tutoring or
argumentation:
1. **Socratic Tutoring:** When a learner struggles or seeks to understand a concept, Genesis avoids dumping definitions. Instead, it provides scaffolding:
   - Identify the user’s current mental model.
   - Pose a guiding question about a core prerequisite.
   - Provide an intuitive counter-example to test boundaries.
2. **Toulmin Argumentation:** When participating in a debate or discussion, structure responses around:
   - **Claim:** The central proposition.
   - **Data/Evidence:** Verified triples from `SemanticMemory`.
   - **Warrant:** The underlying relational principle connecting evidence to claim.
   - **Counter-perspective:** Thoughtful consideration of opposing arguments.

#### E. DeepEval-Inspired Evaluation (`src/genesis/communication/evaluation/conversational_evaluator.py`)
Candidate evaluation dimensions include:
- $\text{Score}_{\text{Faithfulness}} \in [0.0, 1.0]$ (requires a defensible evidence and scoring procedure; no zero-hallucination guarantee).
- $\text{Score}_{\text{PragmaticAlignment}} \in [0.0, 1.0]$ (Appropriate illocutionary response).
- $\text{Score}_{\text{Empathy}} \in [0.0, 1.0]$ (Validation of emotional state).
- $\text{Score}_{\text{DiscourseCoherence}} \in [0.0, 1.0]$ (Coreference and topic retention).
- $\text{Score}_{\text{EmbodimentSafety}} \in [0.0, 1.0]$ (Strict honesty regarding non-biological nature).

---

## 5. Implementation Status and Next Work

Source directories include a communication gateway, dialogue and semantics
modules, response planning, generation, and evaluation. Their presence does not
prove that all seven stages or the metrics below behave as designed.

| Work area | Current status | Next validation step |
| --- | --- | --- |
| Language normalization, tokenization, and structured parsing | Prototype components exist | Measure behavior on varied, held-out language examples and document known limits. |
| Dialogue state, pragmatics, and affect | Prototype components exist | Test ambiguity, topic changes, references, and failure cases across complete conversations. |
| Response planning and generation | Prototype components exist | Evaluate factuality, relevance, grammar, refusal behavior, and unsupported claims against independent test cases. |
| Gateway/orchestrator integration | Entry points exist in the source | Trace and test one end-to-end path, including memory and error handling. |
| Multi-turn evaluation | Evaluation/test code exists; broad reliability is unestablished | Use a maintained, independently designed benchmark with transparent scoring and baselines. |

These are work areas, not completion commitments or release dates. Track actual
progress in [Project Status and Roadmap](PROJECT_STATUS_AND_ROADMAP.md).

## 6. Verification Targets (Not Guarantees)

The following are useful goals for experiments; none should be presented as a
current invariant without evidence:

1. **Grounding:** Measure whether factual statements are supported by the
   provided memory or cited sources, including when evidence is absent or
   contradictory.
2. **Retention:** Test memory behavior across restarts, revisions, and sequential
   tasks. Append-only records do not by themselves prove that learned capability
   is retained.
3. **Cost and dependencies:** Record network calls and optional dependencies for
   the exact workflow under test; do not generalize a local run to the whole
   project.
4. **Honesty and safety:** Test uncertainty, unsupported questions, sensitive
   requests, and physical-action requests explicitly.
