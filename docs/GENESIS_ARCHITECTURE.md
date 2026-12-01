# AURA Architecture Specification

**Document Identifier**: `GENESIS_ARCHITECTURE.md`  
**Phase**: Architecture and Experiment Design
**Status**: Proposed target architecture; implementation and safety gates are incomplete
**Version**: 1.0  

> This document describes a research design, not the architecture of a verified,
> production-ready system. In particular, autonomous code promotion, statistical
> gates, rollback, and the full layered learning workflow must not be assumed to
> exist merely because they appear below. Check the current
> [Project Status and Roadmap](PROJECT_STATUS_AND_ROADMAP.md) and source/tests.

---

## 1. Proposed System Decomposition

The target design separates three layers and an isolated Evolution & Self-Updating
subsystem. This diagram is conceptual; it is not evidence that these layers are
implemented as one integrated system.

```
┌────────────────────────────────────────────────────────────────────────┐
│                        LAYER A: COGNITIVE ARCHITECTURE                 │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌────────────┐  │
│  │  Controller  │  │  Event Bus   │  │  Executive   │  │ Meta-Cogn. │  │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘  └─────┬──────┘  │
│         └─────────────────┼─────────────────┘                │         │
│                           ▼                                  │         │
│  ┌────────────────────────────────────────────────────────┐  │         │
│  │                    FIVE-TIER MEMORY                    │  │         │
│  │  Working  │  Episodic  │  Semantic  │ Procedural│ Meta │  │         │
│  └────────────────────────────────────────────────────────┘  │         │
└───────────────────────────────────┬──────────────────────────┼─────────┘
                                    │                          │
┌───────────────────────────────────▼──────────────────────────┴─────────┐
│                    LAYER B: UNIVERSAL LEARNING ENGINE                  │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌────────────┐  │
│  │ Pattern Disc.│  │Concept Form. │  │ Hypoth. Eng. │  │Active Exp. │  │
│  └──────────────┘  └──────────────┘  └──────────────┘  └────────────┘  │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
┌───────────────────────────────────▼────────────────────────────────────┐
│                        LAYER C: DOMAIN ADAPTERS                        │
│  ┌──────────────────────────────────────────────────────────────────┐  │
│  │                     Universal Domain Interface                   │  │
│  └──────────────────────────────────────────────────────────────────┘  │
│      │                        │                           │            │
│  ┌───▼──────────────┐   ┌─────▼───────────────┐   ┌───────▼─────────┐  │
│  │ Symbol Sequence  │   │  Toy Natural Lang.  │   │  Python Code    │  │
│  └──────────────────┘   └─────────────────────┘   └─────────────────┘  │
└────────────────────────────────────────────────────────────────────────┘

                        EVOLUTION & SELF-UPDATING LAB
┌────────────────────────────────────────────────────────────────────────┐
│  src/genesis/lab/                                                         │
│  ┌──────────────────┐   ┌──────────────────┐   ┌────────────────────┐  │
│  │ Candidate Synthes│──▶│ Sandboxed Runner │──▶│ Empirical Promoter │  │
│  │ (DSL Primitives /│   │ (Resource Limits)│   │ (Gate: R=1, p<0.01)│  │
│  │ Search Heuristics│   │                  │   │                    │  │
│  └──────────────────┘   └──────────────────┘   └─────────┬──────────┘  │
│                                                          │             │
│                 Promote upon experiment success          │             │
│                 (Atomic Git commit + hot reload)         ▼             │
│           ┌─────────────────────────────────────────────────────────┐  │
│           │ Production Procedural Codebase & Primitive Registry     │  │
│           │ (src/genesis/memory/procedural.py / DSL Primitives)        │  │
│           └─────────────────────────────────────────────────────────┘  │
└────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Layer A: Cognitive Architecture

### 2.1 Cognitive Controller
The central deterministic state machine that coordinates execution cycles:
- Dispatches sensory perceptions into working memory.
- Triggers pattern extraction, hypothesis proposal, and active experiment selection.
- Manages goal stacks, task transitions, and epistemic revisions.
- Operates strictly deterministically with explicit clock cycles.

### 2.2 Event Bus and Auditing
Every operation, observation, hypothesis generation, and memory modification emits an immutable `Event`:
```python
class Event(BaseModel):
    id: UUID
    type: str
    payload: dict[str, Any]
    timestamp: datetime
    trace_id: UUID
```
All events are persisted in SQLite, providing complete, replayable flight-recorder diagnostics.

### 2.3 Five-Tier Memory
1. **Working Memory**: Dynamic scratchpad with fixed capacity; holds active goals, current observations, and active competing hypotheses.
2. **Episodic Memory**: Chronological, immutable log of sensory observations, actions executed, experimental feedback, and prediction errors.
3. **Semantic Memory**: Verified relational concept graphs, taxonomies, and invariant domain facts.
4. **Procedural Memory**: Verified executable algorithms, search operators, and synthesized library functions.
5. **Meta-Memory**: Confidence tracking, epistemic uncertainty, calibration logs, and knowledge gap maps.

---

## 3. Layer B: Universal Learning Engine

1. **Pattern Discovery**: Scans episodic observations for regularities (sub-sequence repetitions, symmetric inversions, syntactic motifs).
2. **Concept Formation**: Synthesizes structured candidate primitives from regularities, ranking them by Minimum Description Length (MDL).
3. **Hypothesis Engine**: Composes primitives into predictive candidate programs using a typed Domain-Specific Language (DSL).
4. **Active Experimentation**: Queries candidate inputs that maximize prediction disagreement across top competing hypotheses (Query-by-Committee).
5. **Prediction & Error Evaluation**: Compares predicted outcomes with empirical ground-truth responses, computing discrete residuals that drive hypothesis revision.

---

## 4. Layer C: Domain Adapters

Every environment exposes one uniform, minimal interface:
```python
class DomainAdapter(Protocol):
    def observe(self) -> Observation: ...
    def available_actions(self) -> list[Action]: ...
    def run_experiment(self, action: Action) -> Outcome: ...
    def evaluate(self, prediction: Prediction, truth_handle: Handle) -> Score: ...
    def hidden_test(self, split: str) -> Iterator[TestCase]: ...
```
- Learners have zero access to `truth_handle` or hidden split generator code.
- Domain specifics remain isolated in Layer C; cognitive Layers A and B are domain-agnostic.

---

## 5. Proposed Self-Updating Code Subsystem (Evolution Lab)

One long-term research question is whether candidate code can be safely
generated, evaluated, and promoted. Autonomous production code updates are not
established by this proposal.

### 5.1 Three Tiers of Self-Modification
1. **Tier 1: Procedural DSL Primitive Synthesis (Library Expansion)**
   - When the learner repeatedly discovers common composite transformation sub-trees across multiple tasks, the DreamCycle abstracts them into named, reusable primitives (lambda abstraction).
   - The new primitive is compiled into the active DSL library in `src/genesis/memory/procedural.py` and immediately becomes available for future hypothesis generation.
2. **Tier 2: Learning Heuristic and Strategy Synthesis**
   - The Evolution Lab (`src/genesis/lab`) mutates or synthesizes candidate search heuristics, ranking metrics, or active selection strategies.
   - Example: Synthesizing an information-gain scorer that replaces pure random sampling or greedy search.
3. **Tier 3: Core Optimization and Refactoring**
   - Parameterizations, indexing strategies, or pattern matching engines proposed by the system are evaluated against execution runtime and memory efficiency benchmarks.

### 5.2 The Empirical Promotion Pipeline
No candidate code is ever directly written into production without surviving the empirical promotion gate:

```
[Candidate Code Generated]
          │
          ▼
[Sandbox Static & Safety Verification]
- AST parsing & validation
- Strict typing (mypy --strict)
- Linting (ruff check)
- Sandboxed execution (resource, memory, and timeout limits; zero network)
          │
          ▼
[Multi-Seed Empirical Benchmarking]
- Evaluated on benchmark tasks across >= 20 random seeds
- Measures: Sample efficiency, Generalization accuracy, Wall-clock runtime
          │
          ▼
[Acceptance & Promotion Gate]
- Performance Gate: Statistically significant improvement over incumbent (p < 0.01)
- Regression Gate: Perfect retention on all existing competencies (R = 1.0)
- Invariant Gate: Candidate does NOT touch evaluation harness or promotion gate
          │
          ▼
[Atomic Deployment & Versioned Code Update]
- Automated Git commit tagging benchmark report hash
- Hot-reload of updated module or dynamic primitive registry
- Rollback snapshot preserved
```

### 5.3 Safety Invariants and Rollback
- **Micro-Kernel Inviolability**: The evaluation harness (`src/genesis/evaluation/`), cryptographic verification utilities, and the promotion gate itself are immutable. Self-modifying code cannot alter the tests that evaluate it.
- **Automated Rollback Engine**: If any runtime exception, performance regression, or calibration degradation is detected post-deployment, the system instantly executes an automated rollback to the preceding Git commit snapshot.
