# AURA Learning Protocol

**Document Identifier**: `GENESIS_LEARNING_PROTOCOL.md`  
**Phase**: Architecture and Experiment Design
**Status**: Proposed protocol; not a report of completed functionality
**Version**: 1.0  

> The steps below describe a research target. The repository contains experimental
> learning, memory, and orchestration components, but this complete protocol,
> including autonomous code synthesis, multi-seed promotion, and rollback, has
> not been demonstrated end to end. See the
> [Project Status and Roadmap](PROJECT_STATUS_AND_ROADMAP.md).

---

## 1. Learning Protocol Overview

This proposal organizes a target learning workflow into two tiers, including a
proposed **Self-Updating Code Protocol**. It is not a description of a proven
end-to-end system.

```
                           MINIMAL LEARNING LOOP (TIER 1)
   ┌────────────────────────────────────────────────────────────────────────┐
   │ 1. Observe ──▶ 2. Extract ──▶ 3. Form Provisional ──▶ 4. Hypothesize   │
   │    Examples       Patterns       Concepts                Programs      │
   │       ▲                                                     │          │
   │       │                                                     ▼          │
   │ 8. Revise/Split ◀── 7. Evaluate ◀── 6. Select Exp.  ◀── 5. Predict     │
   │    Hypotheses          Error         (Max Disagree)        Outcomes    │
   └────────────────────────────────────────────────────────────────────────┘

                           CONSOLIDATION & SELF-UPDATE (TIER 2)
   ┌────────────────────────────────────────────────────────────────────────┐
   │ 9. DreamCycle (Sleep Replay & Contradiction Resolution)                │
   │ 10. Abstraction & Candidate Code Synthesis (Library Primitives/Skills) │
   │ 11. Sandboxed Multi-Seed Empirical Benchmarking                        │
   │ 12. Gating: Regression Test (R=1.0) & Performance Check (p<0.01)       │
   │ 13. Atomic Promotion: Git Commit + Dynamic Reload + Rollback Snapshot   │
   └────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Minimal Learning Loop (Tier 1: Phases 1–5)

### Step 1: Observation Ingestion
The learner queries the environment adapter via `observe()` to obtain initial input/output training tuples:
$$\mathcal{D}_{\text{obs}} = \{(x_1, y_1), (x_2, y_2), \dots, (x_k, y_k)\}$$
Each observation is immutably logged into Episodic Memory.

### Step 2: Pattern Discovery
Pattern extractors scan $\mathcal{D}_{\text{obs}}$ to identify structural regularities:
- Identity mappings, token shifts, reversals, repetitions, and positional swaps.
- Emits candidate structural motifs with observed support counts.

### Step 3: Provisional Concept Formation
Discovered motifs are parameterized into candidate primitives:
$$C_j = (N_j, \mathcal{S}_j, f_{\theta_j})$$
Provisional concepts are staged in Working Memory with `status = "observation"`.

### Step 4: Hypothesis Generation
The Hypothesis Engine enumerates compositional candidate programs up to depth $D$:
$$H_m = f_{j_1} \circ f_{j_2} \circ \dots \circ f_{j_d}$$
Each hypothesis is scored by Minimum Description Length (MDL):
$$\mathcal{L}(H) = \text{complexity}(H) - \lambda \sum_{(x, y) \in \mathcal{D}_{\text{obs}}} \log P(y \mid H(x))$$

### Step 5: Multi-Hypothesis Prediction
Top-$K$ candidate hypotheses predict outputs on unlabelled candidate inputs $x^* \in \mathcal{X}_{\text{candidate}}$:
$$\hat{y}_{m} = H_m(x^*)$$

### Step 6: Active Experiment Selection
The Experiment Designer evaluates candidate inputs to identify maximum disagreement:
$$x_{\text{exp}} = \arg\max_{x^* \in \mathcal{X}} \mathcal{H}(\{\hat{y}_1(x^*), \hat{y}_2(x^*), \dots, \hat{y}_K(x^*)\})$$
The chosen action is submitted to `run_experiment(x_exp)`.

### Step 7: Prediction Error Evaluation
The actual outcome $y_{\text{obs}} = \text{run\_experiment}(x_{\text{exp}})$ is recorded into Episodic Memory and compared against predictions:
$$\epsilon_m = \mathcal{L}_{\text{eval}}(\hat{y}_m(x_{\text{exp}}), y_{\text{obs}})$$

### Step 8: Hypothesis Revision and Splitting
- **Survival**: Hypotheses with $\epsilon_m = 0$ receive positive evidence links; confidence is updated via Bayesian updates.
- **Falsification**: Hypotheses with $\epsilon_m > 0$ are moved to `status = "refuted"` or split into refined sub-hypotheses.
- **Termination**: The loop terminates when a dominant hypothesis achieves $\text{conf}(H) \ge \tau_{\text{verified}}$ or the observation budget is exhausted.

---

## 3. Self-Updating Code Protocol (Tier 2: Phases 6–12)

When experiments succeed, AURA translates discovered knowledge into executable code updates:

### Stage 1: Candidate Extraction & Lambda Abstraction
1. **Recurring Subtree Detection**: DreamCycle inspects semantic memory for common program subtrees across multiple solved tasks.
2. **Code Synthesis**: Synthesizes a new modular Python function or DSL AST primitive representing the abstracted capability.
3. **Staging**: Writes candidate code to `src/genesis/lab/candidates/` with unique hash identifier.

### Stage 2: Sandboxed Static and Runtime Verification
1. **Syntax & AST Validation**: Candidate source is parsed; disallowed AST nodes (e.g., `os.system`, `subprocess`, socket operations) are strictly rejected.
2. **Type Checking & Linting**: Verified via `mypy --strict` and `ruff check`.
3. **Execution Sandbox**: Candidate is executed in an isolated process with CPU timeouts and memory caps.

### Stage 3: Empirical Multi-Seed Benchmarking
1. Candidate code is evaluated against a test suite across at least 20 random seeds.
2. **Metrics Measured**:
   - Solution accuracy on held-out tasks.
   - Search steps / budget required to reach solution.
   - Execution wall-clock and CPU cycle overhead.

### Stage 4: Promotion Gate Verification
A candidate code update is promoted to production if and only if:
1. **Superiority**: Beats incumbent implementation by a statistically significant margin ($p < 0.01$, paired bootstrap).
2. **Zero Regression**: Retention metric $R = 1.0$ across all prior test suites; 0 existing tests may fail.
3. **Micro-kernel Integrity**: Cryptographic check confirms candidate does not alter evaluation harness or test sets.

### Stage 5: Atomic Deployment and Rollback
1. **Atomic Code Merge**: Candidate code is written to `src/genesis/memory/procedural.py` or the production library.
2. **Version Control Commit**: Programmatic Git commit created with benchmark metrics attached:
   `git commit -m "Auto-promotion [candidate-id]: +28% efficiency on task suite [seed-hash]"`
3. **Hot-Reload**: The Procedural Registry dynamically reloads the updated primitive/module.
4. **Watchdog Monitoring**: If any unexpected exception occurs during subsequent execution cycles, an automated `git revert` is triggered immediately.
