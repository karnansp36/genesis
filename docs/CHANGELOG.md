# Genesis Core Changelog

All notable changes to the Genesis Core project are documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

> **Historical record:** Entries below capture claims and results recorded at the
> time. Older benchmark scores and capability descriptions have not all been
> reproduced against the current checkout and are not guarantees of current
> behavior or production readiness. Genesis Core remains an early-stage research
> and prototype project. Historical `2.x` labels are not the current package
> version (`0.1.0` in `pyproject.toml`). See
> [Project Status and Roadmap](PROJECT_STATUS_AND_ROADMAP.md).

---

## [Unreleased]

### Changed
- Clarified that Genesis Core is an early research/prototype project, not a polished production-ready AI system.
- Added a current status and roadmap distinguishing implemented building blocks from unproven research goals.
- Reframed architecture documents as proposals and historical benchmark claims as results to reproduce, not guarantees.
- Changed the generated live-status document to report source-directory presence only, not inferred capability or health.

## [2.7.0] - 2026-11-10

### Added
- **Conversational Intelligence Research and Architecture (`docs/CONVERSATIONAL_INTELLIGENCE_RESEARCH_AND_ARCHITECTURE.md`)**:
  - Added a literature review and proposed architecture informed by seven reference systems. The proposal and its evaluation targets are not proof of achieved conversational intelligence.
- **Affective & Social Appraisal Engine (`src/genesis/communication/dialogue/affect.py`)**:
  - 32-class emotional appraisal taxonomy from EmpatheticDialogues.
  - Quantitative PAD (Pleasure-Arousal-Dominance) dimension tracking.
  - Active listening and empathy strategies (Validation, Shared Celebration, Supportive Inquiry, Calming Reassurance).
  - Linguistic politeness registers (Warm Casual, Empathetic, Professional, Socratic Tutor).
- **Pragmatics & Speech Act Recognition (`src/genesis/communication/dialogue/pragmatics.py`)**:
  - Searle's 5 speech acts (Assertive, Directive, Commissive, Expressive, Declarative).
  - Gricean conversational implicature: indirect requests, rhetorical questions, banter, and communicative obligations.
- **Herbert Clark Common Ground & Discourse Tracking (`src/genesis/communication/dialogue/grounding.py`, `topic_tracking.py`, `reference_resolution.py`)**:
  - Shared knowledge states: `PROPOSED` ➔ `ACKNOWLEDGED` ➔ `CONFIRMED` ➔ `MUTUAL_COMMON_GROUND`.
  - Anaphoric pronoun resolution across turns and hierarchical topic transitions.
- **Socratic Tutoring & Toulmin Argumentation Engines (`src/genesis/communication/response/socratic.py`, `argumentation.py`)**:
  - Multi-step pedagogical scaffolding: intuitive analogy, core mechanism, and guiding questions.
  - Toulmin argument model: claim, evidence, warrant, counter-perspective, and balanced synthesis.
- **Full 7-Stage Communication Gateway (`src/genesis/communication/gateway.py`)**:
  - End-to-end pipeline: Perception ➔ Semantics ➔ Pragmatics/Affect ➔ Grounding ➔ Reasoning ➔ Surface NLG ➔ Reflective Self-Evaluation.
  - Detailed pipeline execution traces with latency, quality score, and zero-leak verification.
- **Multi-Turn Conversational Benchmark (`experiments/benchmark_conversational_intelligence.py`)**:
  - 10 multi-turn scenarios testing casual rapport, emotional disclosure, technical debate, Socratic pedagogy, banter, and repair.
  - 100% scenario pass rate, 98.3% mean conversational quality, 100% zero-dictionary-leak rate, 0.46ms CPU latency.

---

## [2.6.0] - 2026-11-10

### Added
- **Context-Based Language Learning & Multi-Sense Lexicon (`src/genesis/communication/semantics/contextual_lexicon.py`)**:
  - Implemented `ContextualLexiconEntry` and `WordSense` modeling:
    - Canonical word, lemma, and morphological inflections.
    - Multiple contextual senses with domain tagging (`finance`, `geography`, `linguistics`, `sports`, etc.).
    - Collocations, context-specific examples, synonyms, antonyms, formality register, and IPA pronunciation.
    - Contextual sense selection algorithm using lexical overlap, domain match, and collocation affinity.
- **Word Sense Disambiguator & Lexical Knowledge Engine (`src/genesis/communication/semantics/word_sense.py`, `lexical.py`)**:
  - Replaced stubs with full context-based sense resolution.
  - Resolved the "Spinning English" bug by prioritizing communicative/linguistic senses for communication contexts.
  - Linked inflected forms (`banks`, `launching`, `mastered`) to canonical lemmas.
- **10-Dimension Interconnected Communication Skills (`src/genesis/communication/skills/`)**:
  - Integrated full evaluation and practice across all 10 communicative dimensions:
    `Vocabulary`, `Grammar`, `Semantics`, `Phonetics`, `Listening Comprehension`, `Reading Comprehension`, `Speaking Fluency`, `Writing Cohesion`, `Pragmatics`, `Discourse Coherence`.
  - Produces `HolisticCommunicationProfile` diagnostics.
- **Independent Practical Exercises & Evaluation Engine (`src/genesis/communication/evaluation/practical_exercises.py`)**:
  - Generates and grades exercises on held-out data:
    1. Explain without copying (conceptual formulation).
    2. Construct original sentences (generative grammar & syntax).
    3. Interpret unfamiliar examples (held-out reading comprehension).
    4. Identify incorrect usage (adversarial error spotting).
    5. Complete dialogues (conversational turn completion).
- **6-Stage Curriculum Mastery State Machine (`src/genesis/communication/curriculum/mastery.py`)**:
  - Replaced single-pass completion with progressive cognitive stages:
    `DISCOVERED` ➔ `LEARNING` ➔ `PRACTICING` ➔ `VALIDATING` ➔ `MASTERED` ➔ `NEEDS_REVIEW`.
  - Requires satisfying 5 objective quantitative gates before transitioning to `MASTERED`:
    $\ge 3$ validated facts, $\ge 1$ mastered word, $\ge 80\%$ exercise pass rate, $\ge 80\%$ held-out generalization, and $0$ unresolved contradictions.
- **Polysemy-Aware Reviewer Judge (`src/genesis/research/agents.py`)**:
  - Eliminated the punitive contradiction penalty on multi-sense words (previously penalizing alternate definitions with $-1.0$).
  - Now rewards polysemous sense discovery ($+0.8 / +1.0$) while reserving contradiction checks strictly for mutually exclusive negations.
- **Repeatable Communication Audit Benchmark (`experiments/benchmark_communication_audit.py`)**:
  - Evaluates 8 core dimensions: definition accuracy, contextual usage, grammar, generalization, coherence, retention, contradiction rate, and cost.
  - Achieved **100.0% Overall Communication Quality Index** ($0.00 API cost).

---

## [2.5.0] - 2026-11-10

### Added
- **Open-Ended Autonomous Domain Discovery (`src/genesis/cple/discovery/open_domain.py`)**:
  - Removed reliance on closed domain lists; Genesis now analyzes arbitrary, previously unknown domains (e.g., Quantum Computing, Bioinformatics, Robotics).
  - Profiles domain paradigm, fundamental concepts, prerequisites, knowledge structures, resources, tools, evaluation methods, and cross-domain links.
- **Autonomous Learning Strategy Discovery (`src/genesis/cple/discovery/strategies.py`)**:
  - Dynamically constructs and refines pedagogical workflows tailored to epistemological paradigms:
    - Computational/Engineering (specs ➔ code ➔ sandbox testing ➔ procedural memory).
    - Formal/Mathematical (axioms ➔ derivation ➔ contradiction check ➔ adversarial counterexamples).
    - Empirical/Scientific (observations ➔ hypotheses ➔ simulations ➔ falsification).
    - Linguistic/Communicative (morphology ➔ syntax ➔ semantics ➔ discourse dialogue).
- **Autonomous Tool Discovery & Safe Integration (`src/genesis/tools/`)**:
  - Automated discovery and AST docstring inspection across Python modules (`math`, `statistics`, `difflib`, `re`, `json`).
  - Safe adapter generation and validation inside `SandboxedExecutionEngine`.
  - Reliability scoring ($0.0 \dots 1.0$) and permission tier enforcement (`PURE_COMPUTATION`, `READ_ONLY`, `RESTRICTED_SANDBOX`).
- **Autonomous Capability Development Engine (`src/genesis/learning/capability.py`)**:
  - Implements the complete 12-stage capability acquisition lifecycle:
    `Identify ➔ Prerequisites ➔ Tools ➔ Methods ➔ Strategy ➔ Acquire ➔ Practice ➔ Implement ➔ Test ➔ Improve ➔ Generalize ➔ Consolidate in Procedural Memory`.
- **Epistemic Intelligence System (`src/genesis/memory/epistemic.py`)**:
  - 4-tier epistemic state tracking: `OBSERVATION` ➔ `HYPOTHESIS` ➔ `BELIEF` ➔ `VALIDATED_KNOWLEDGE`.
  - Shannon uncertainty entropy calculation, provenance chains, and automated cascade invalidation on falsification.
- **Isolated Self-Modification & Self-Evolution Pipeline (`src/genesis/core/self_evolution.py`)**:
  - Full self-improvement loop: `Observe ➔ Diagnose Weakness ➔ Form Hypothesis ➔ Generate Patch ➔ Sandbox Test ➔ Benchmark Compare ➔ Promote/Reject ➔ Rollback on Regression`.
- **Open-Ended Self-Evaluation Engine (`src/genesis/evaluation/open_eval.py`)**:
  - Generates independent challenges probing understanding, generalization, reasoning depth, practical implementation, and reliability.
- **Unified Continuous Intelligence Orchestrator (`src/genesis/core/continuous_intelligence.py`)**:
  - Perpetual cycle: `Discover ➔ Learn ➔ Understand ➔ Reason ➔ Experiment ➔ Implement ➔ Evaluate ➔ Consolidate ➔ Identify Limitations ➔ Improve ➔ Discover Again`.
  - Persistent state in `data/genesis/continuous_intelligence_state.json`.
- **CLI & REST API Integration**:
  - CLI: `python -m genesis genesis-cycle [domain]`
  - API endpoints: `POST /api/genesis/cycle`, `GET /api/genesis/profile`.
- **Test Suite**:
  - `tests/unit/test_open_ended_intelligence.py` (8 new tests passed).
  - Total unit test suite: **112 / 112 passed**.
  - 100-Question English Benchmark: **100 / 100 passed (100.0%)**.

---

## [2.4.0] - 2026-11-10

### Added
- **Dynamic Self-Sizing Multi-Agent Concurrency (`src/genesis/cple/workers/reusable_pool.py`, `src/genesis/research/agents.py`)**:
  - Replaced fixed 15-worker concurrency with autonomous self-sizing elasticity:
    - **Host Hardware Profiling**: `calculate_system_capacity()` dynamically calculates safe concurrency limits from `os.cpu_count()` and available memory (`max(2, min(16, cores * 3))`).
    - **Workload-Driven Elasticity**: Worker count dynamically scales with active task queue depth ($\text{workers} = \min(\text{task\_count}, \text{system\_capacity})$). Tasks needing only 2 workers spawn 2 workers; larger queues dynamically expand up to hardware limits.
    - **Automatic Idle Scale-Down**: Workers idle for $>4.0\text{s}$ gracefully retire and terminate background loops when the queue drains, scaling back to `min_workers`.
    - **Backward Compatibility**: Fully honors explicit fixed `concurrency=N` arguments when provided by callers or legacy benchmarks.
- **Dynamic Scaling Unit Test Suite (`tests/unit/test_dynamic_scaling.py`)**:
  - 5 comprehensive tests validating system capacity bounds, auto-scaling defaults, queue-demand worker calculation, dynamic scale-up, and swarm sizing.

### Removed
- **Dead Code and Unused Imports Cleanup**:
  - Removed 28 unused imports and 7 dead local variables across `src/`, `tests/`, and `experiments/` (`ruff check --select F401,F841` passed with 0 errors).
  - Cleaned up obsolete scratch directories.

### Changed
- `CentralIntelligenceController` and `ParallelResearchSwarm` default `concurrency=None` enabling dynamic elastic auto-scaling out of the box.
- Updated FastAPI server endpoints and continuous learning loop to operate under dynamic swarm concurrency.
- Full test suite expanded to **104/104 passing tests**.
- Maintained **100/100 (100.0%)** on the 100-Question English Communication Benchmark.

---

## [2.3.0] - 2026-11-10

### Added
- **Continuous Parallel Learning Engine (CPLE) — Genesis Core (`src/genesis/cple/`)**:
  - Replaced legacy batch-barrier workflow with a fully continuous, event-driven streaming learning pipeline.
  - **Dynamic Task Lifecycle (`pipeline/task.py`)**:
    - States: `DISCOVERED` ➔ `QUEUED` ➔ `RESEARCHING` ➔ `EXTRACTED` ➔ `INTERPRETED` ➔ `REASONED` ➔ `VALIDATING` ➔ `ACCEPTED` / `REJECTED` / `DUPLICATE`.
  - **Continuous Priority Task Queue (`pipeline/queue.py`)**:
    - Non-blocking asynchronous priority queue with canonical key deduplication.
  - **Multi-Source Content Cache (`pipeline/cache.py`)**:
    - LRU in-memory and disk content cache to eliminate redundant external HTTP requests and prevent rate-limiting.
  - **Universal Topic & Dependency Discoverer (`discovery/topic_discovery.py`)**:
    - Domain-agnostic taxonomy scaffolding across 10 dimensions for arbitrary goals (English, Python, Physics, Biology, Math, etc.).
    - Automatic subconcept discovery and fan-out from acquired text chunks.
  - **Reusable Streaming Worker Pool (`workers/reusable_pool.py`)**:
    - Persistent pool of asynchronous workers processing tasks independently without peer batch synchronization barriers.
    - Zero batch-wait overhead; throughput reached **293.7 concepts/min** (vs 35s–45s per batch in legacy architecture).
  - **Domain-Agnostic Knowledge Store (`knowledge/store.py`)**:
    - Multi-domain long-term memory for structured concepts, definitions, rules, relationships, and examples.
    - Automatic two-way synchronization with `DualMemorySystem` and `data/knowledge_base.json`.
  - **Central Intelligence Controller (`intelligence/controller.py`)**:
    - Autonomous goal management, queue monitoring, dynamic knowledge gap discovery, and live telemetry.
- **CLI & API Integration**:
  - Added CLI commands: `python -m genesis cple` and `python -m genesis cple-bench`.
  - Added FastAPI endpoints: `GET /api/cple/status` and `POST /api/cple/goal`.
- **Unit Test Suite**:
  - `tests/unit/test_cple.py` (7 tests passed).
  - `tests/unit/test_cple_pipeline.py` (end-to-end streaming learning passed).
  - Full suite: **101/101 tests passed**.

---

## [2.2.0] - 2026-11-10

### Added
- **Cognitive Communication System (CCS) v1.0 Foundation (`src/genesis/communication/`)**:
  - Full 7-subsystem modular directory structure established across 50+ files without pretrained LLM dependency.
  - **Perception Subsystem (Phase C1)**:
    - `InputNormalizer` (`communication/perception/normalizer.py`): Contraction expansion, Unicode normalization, whitespace standardization.
    - `Tokenizer` (`communication/perception/tokenizer.py`): Rule-based tokenization with part-of-speech annotation (NOUN, VERB, ADJ, ADV, AUX, DET, PRON, PREP, CONJ, NUM, PUNCT).
    - `MorphologicalAnalyzer` (`communication/perception/morphology.py`): Lemmatization with suffix reduction and irregular verb/plural dictionaries.
    - `SyntaxAnalyzer` (`communication/perception/syntax.py`): Sentence type detection (interrogative, declarative, imperative, exclamatory), question word parsing, and subject-predicate-object role extraction.
  - **Grammar Engine (`communication/generation/grammar.py`)**:
    - Phonetically accurate indefinite article selection (`a` vs `an`, handling silent-h and consonant-u exceptions).
    - Subject-verb agreement enforcement, irregular plural formation, and auxiliary conjugation.
- **Reference Resolution & Multi-Turn Dialogue Memory**:
  - Pronoun and demonstrative reference resolution (`it`, `that`, `this`, `they`) across conversational turns.
  - Dynamic topic stack tracking and entity registry in `HumanDialogueEngine`.
- **100-Question English Communication Benchmark Perfect Score**:
  - Benchmark score advanced from 79.0% to **100.0% (100/100)** across all 8 capabilities:
    - Greetings: 10/10 (100.0%)
    - Capabilities: 15/15 (100.0%)
    - Vocabulary: 15/15 (100.0%)
    - Grammar: 15/15 (100.0%)
    - QA: 15/15 (100.0%)
    - Context: 15/15 (100.0%)
    - Correction: 5/5 (100.0%)
    - MultiTurn: 10/10 (100.0%)
- **CCS Unit Test Suite**:
  - `tests/unit/test_ccs_perception.py` (18 tests passed).
  - `tests/unit/test_grammar_engine.py` (11 tests passed).
  - Complete repository test suite: **93/93 tests passing**.

---

## [2.1.0] - 2026-11-10

### Added
- **Living Architecture Self-Documentation System (`aura.core.doc_sync`)**:
  - Added a generated repository snapshot at `docs/LIVE_SYSTEM_STATUS.md`.
  - Added `python -m genesis doc-sync` CLI command.
  - Linked documentation synchronization to server startup and selected cycles. The generated snapshot reports source-directory presence only; it does not verify runtime health or capabilities.
- **Master Engineering Manual (`docs/SYSTEM_DOCUMENTATION.md`)**:
  - Full system architecture manual covering the 7-stage cognitive loop, 15-agent swarm, dual memory, episodic ledger, and UI operations.

---

## [2.0.0] - 2026-11-10

### Added
- **Paperclip-Inspired 15-Agent Parallel Research Swarm (`aura.research.agents.ParallelResearchSwarm`)**:
  - Deployed 15 named, specialized autonomous worker agents (Agent Alpha through Omicron).
  - Implemented `ExplorerAgent.generate_batch_tasks(count=15)` for diverse, non-overlapping hypothesis generation.
  - Parallel asynchronous execution via `asyncio.gather` bounded by the 50 RPS token-bucket rate limiter.
  - 10x-15x learning acceleration: processing 15 hypotheses concurrently in ~1.5s rather than sequentially.
  - Added `ReviewerJudge.evaluate_batch` for concurrent consensus evaluation.
- **Web UI Swarm Matrix**:
  - Live 15-agent dashboard grid showing individual worker status (Ready, Researching, Committed), active target concept, completed tasks, and real-time throughput.
- **Unit Test Suite (`tests/unit/test_swarm.py`)**:
  - Tests verifying 15-agent initialization, batch generation, parallel execution, and telemetry.

---

## [1.8.0] - 2026-11-10

### Added
- **Conversational Memory & Episodic Chat Replay (`aura.reasoning.dialogue`)**:
  - Natural dialogue interface answering questions strictly from grounded memory.
  - Active assertion teaching: users can state facts in chat, which are extracted into semantic triples and persisted into the Knowledge Base.
  - Replay system: users can ask *"What did we talk about earlier?"* or *"Replay our chat"* to reconstruct past conversational episodes from the ledger.
  - Consolidated conversational episodes during sleep cycles (`run_sleep_cycle`).
- **Cryptographic Ledger Fork Recovery (`aura.memory.ledger`)**:
  - Automatic on-disk sync (`_sync_with_disk`) before writes to prevent race conditions.
  - Self-healing recovery in `_load()`: detects index discontinuities or hash forks, backs up diverged lines, and cleanly truncates to the valid verified chain.

---

## [1.5.0] - 2026-11-09

### Added
- **Universal Epistemic Curriculum Generator (`aura.research.curriculum`)**:
  - 6-stage cognitive taxonomy (Definitions, Taxonomy, Mechanisms, Methods, Patterns, Applications).
- **High-Throughput Network Engine (`aura.research.network`)**:
  - 50 requests/second token-bucket rate limiter with connection pooling.
  - Asynchronous multi-source ingestion: Free Dictionary API, Wikipedia REST API, and DuckDuckGo (`ddgs`).
- **Pointwise Mutual Information Concept Network (`aura.learning.concept_formation`)**:
  - Dynamic semantic clustering using PMI co-occurrence matrices.
- **Interactive Control Center & Live Dashboard (`aura.api`)**:
  - FastAPI web server with real-time SSE telemetry.
  - D3 force-directed topological canvas visualizing concepts, relations, and clusters.

---

## [1.0.0] - 2026-11-08

### Added
- **Genesis-Core Dual Memory Architecture (`aura.memory.dual_memory`)**:
  - `EpisodicLedger`: Append-only, immutable SHA-256 hash-chained episodic record.
  - `SemanticMemory`: Triplestore knowledge graph with contradiction rejection.
- **Dreaming & Sleep Consolidation (`aura.dreaming.consolidation`)**:
  - Offline consolidation replaying episodes, abstracting procedural skills, and compressing weights.
- **Active Inference & Domain Adaptation (`aura.learning.active_inference`)**:
  - Epistemic uncertainty minimization and policy selection.

---

## [0.1.0] - 2026-11-07

### Added - Phase 0 Foundations
- Initial repository layout, packaging (`pyproject.toml`), and virtual environment setup.
- GitHub Actions CI workflow for automated linting (`ruff`), typing (`mypy`), and testing (`pytest`).
- Seed utility (`aura.core.seed`) ensuring deterministic random execution.
- System Vision, Architecture Specification, and Research Foundations documentation.
