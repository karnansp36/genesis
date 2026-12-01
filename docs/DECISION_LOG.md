# AURA Architectural Decision Log

This log records architectural intent, options considered, and rationale. An
**Accepted** decision means the design choice was accepted for exploration; it
does not mean its implementation is complete, integrated, or production-ready.
See [Project Status and Roadmap](PROJECT_STATUS_AND_ROADMAP.md) for the current
implementation maturity.

---

## ADR-001: Storage and Retrieval Layer
- **Date**: 2026-11-07
- **Status**: Accepted
- **Context**: The cognitive architecture requires persistent storage for five memory systems (working, episodic, semantic, procedural, meta-memory) and fast retrieval capabilities.
- **Options Considered**:
  1. SQLite with standard library `sqlite3` + FTS5 full-text indexing
  2. PostgreSQL with pgvector
  3. Embedded vector database (e.g. Chroma, LanceDB)
- **Decision**: SQLite with stdlib `sqlite3` and FTS5.
- **Rationale**: Zero external daemon dependencies, zero cost, cross-platform portability, atomic transactions, fully reproducible in-memory or on-disk on any standard CPU. Vector stores and PostgreSQL deferred to future phases when scale demands it.

---

## ADR-002: Data Modeling and Validation Framework
- **Date**: 2026-11-07
- **Status**: Accepted
- **Context**: Memory entries, events, hypotheses, and protocol messages must be strictly typed, validated, and inspectable.
- **Options Considered**:
  1. Pydantic v2
  2. Standard library `dataclasses`
  3. Attrs
- **Decision**: Pydantic v2.
- **Rationale**: Built-in JSON serialization, robust runtime validation, deep schema generation for inspectable artifacts, native support for immutable models and discriminated unions.

---

## ADR-003: Strict CPU-Only and Zero-Paid-API Constraint for Core
- **Date**: 2026-11-07
- **Status**: Accepted
- **Context**: Core learning mechanisms must be scientifically validated and universally reproducible.
- **Decision**: Core learning operations run on standard CPU with no mandatory GPU or paid external LLM dependencies. Mentors are optional, swappable sidecars; all benchmark results must reproduce with mentors turned off.
- **Rationale**: Prevents confounding from closed-source, non-deterministic API changes, and enforces genuine concept acquisition rather than prompting shortcuts.

---

## ADR-004: Unified Document and Artifact Naming Convention
- **Date**: 2026-11-07
- **Status**: Accepted
- **Context**: Prevent redundant documentation and maintain strict deliverable clarity across stages.
- **Decision**: Strictly enforce the `AURA_*.md` naming convention in `docs/` for the 8 core deliverables:
  1. `GENESIS_SYSTEM_VISION.md`
  2. `GENESIS_RESEARCH_FOUNDATION.md`
  3. `GENESIS_ARCHITECTURE.md`
  4. `GENESIS_MEMORY_SPECIFICATION.md`
  5. `GENESIS_LEARNING_PROTOCOL.md`
  6. `GENESIS_EXPERIMENT_PLAN.md`
  7. `GENESIS_TECHNICAL_ROADMAP.md`
  8. `GENESIS_ACCEPTANCE_CRITERIA.md`
  Along with `DECISION_LOG.md` and `CHANGELOG.md`.

---

## ADR-005: Hypothesis Representation in Minimal Learning Loop
- **Date**: 2026-11-07
- **Status**: Accepted
- **Context**: Learner must formulate, test, and revise hypotheses regarding hidden transformations.
- **Options Considered**:
  1. Custom Domain-Specific Language (DSL) programs (AST)
  2. Rule lists / Decision tables
  3. First-order logic predicates
- **Decision**: Custom small compositional DSL with primitive transformations and combinators.
- **Rationale**: Provides clear discrete semantics, enables exact symbolic execution, program synthesis, and clear hypothesis verification/falsification.

---

## ADR-006: Active Experiment Selection Criterion
- **Date**: 2026-11-07
- **Status**: Accepted
- **Context**: The learner actively queries input examples within a fixed observation budget.
- **Options Considered**:
  1. Maximum disagreement among competing candidate hypotheses
  2. Expected Information Gain (mutual information)
  3. Uncertainty sampling (entropy over output distributions)
- **Decision**: Maximum disagreement first, progressing to expected information gain.
- **Rationale**: Discrete DSL hypotheses produce concrete output predictions; maximum disagreement directly pinpoints inputs that split the hypothesis space with minimal computational overhead.

---

## ADR-007: Experiment Tracking and Provenance
- **Date**: 2026-11-07
- **Status**: Accepted
- **Context**: Need reproducible experiment recording without server dependencies.
- **Decision**: Plain structured JSON/CSV reports committed alongside Git commit hashes and seed logs.
- **Rationale**: Maximizes auditability and eliminates external service lock-in.

---

## ADR-008: Mentor Strategy in v1
- **Date**: 2026-11-07
- **Status**: Accepted
- **Context**: Mentors can provide hints or corrections.
- **Decision**: Use rule-based evaluator/mentor in v1, with all primary baseline runs conducted with mentor strictly disabled (independent learning).
- **Rationale**: Isolates intrinsic learning capability from mentor quality.

---

## ADR-009: Statistical Significance and Split Integrity
- **Date**: 2026-11-07
- **Status**: Accepted
- **Context**: Validating H1, H2, and H3 requires formal statistical validation.
- **Decision**: Minimum 20 random seeds, paired bootstrap testing with 95% confidence intervals, and automated test-set leakage detection via SHA-256 integrity verification.


---

## ADR-010: Self-Updating Code via Sandboxed Empirical Gating and Versioned Promotion
- **Date**: 2026-11-07
- **Status**: Accepted
- **Context**: AURA must be capable of autonomously improving its own procedural skills, domain operations, and candidate learning heuristics through successful empirical experimentation.
- **Options Considered**:
  1. Direct runtime monkey-patching of production memory/code without isolation.
  2. Unrestricted LLM code self-modification without formal verification.
  3. Tiered self-updating architecture: Sandboxed candidate synthesis -> Multi-seed benchmark evaluation -> Automated regression & retention gating -> Version-controlled atomic git promotion with automated rollback.
- **Decision**: Option 3 (Tiered self-updating with strict empirical promotion gates).
- **Rationale**:
  - **Safety & Epistemic Stability**: Unchecked code self-modification rapidly causes catastrophic divergence or corrupts evaluation criteria (Goodhart's Law).
  - **Inviolable Core Micro-kernel**: The evaluation harness, cryptographic hash checkers, and promotion gates remain immutable to prevent the system from gaming its own benchmarks.
  - **Empirical Justification**: Code changes are only merged into production if and only if they demonstrate statistically significant performance gains ($p < 0.01$) without causing any regression on historical test suites ($R \ge 1.0$).
  - **Full Reversibility**: Every code update generates an atomic Git commit tagged with benchmark artifacts, enabling instant automated rollback upon detection of runtime anomalies.
