# AURA System Vision: Purpose, Hypotheses, and Operational Definitions

**Document Identifier**: `GENESIS_SYSTEM_VISION.md`  
**Phase**: Research and Vision
**Status**: Research proposal; not an implementation or validation report
**Version**: 1.0  

> Genesis Core is an early research/prototype project. AURA is a name used in
> older research notes. The hypotheses and operational definitions below are
> questions and proposed evaluation criteria, not established capabilities or
> completed phases. See [Project Status and Roadmap](PROJECT_STATUS_AND_ROADMAP.md)
> for the current implementation summary.

---

## 1. Purpose and Philosophy

AURA (Autonomous Universal Learning Intelligence) is a foundational research system designed to investigate whether an epistemic agent, built around reusable, inspectable learning mechanisms rather than monolithic static pretraining, can autonomously discover concepts, formulate and verify hypotheses, and generalize across tasks with minimal supervision.

AURA rejects four prevailing paradigms of contemporary AI engineering:
1. **The Wrapper Fallacy**: The research vision is not to stop at an LLM wrapper, agent orchestrator, or RAG pipeline. The actual dependency and determinism properties must be measured for each implemented workflow.
2. **The Black-Box Overwrite**: The research question is whether explicit memory and revision histories can make learning behavior more inspectable and reduce interference. The current project does not guarantee that all observations, hypotheses, evidence, and verified knowledge are decoupled or immutable.
3. **Fluency as Ground Truth**: Coherent linguistic generation is not evidence of causal comprehension or valid reasoning. AURA measures epistemic validity exclusively through empirical predictive accuracy on unseen compositions, tracked alongside formal uncertainty calibration.
4. **Source Conflation**: Information ingested from repeated citations of a shared origin is not independent verification. The research goal is explicit source deduplication and provenance auditing; coverage and correctness remain to be demonstrated.

---

## 2. Research Questions and Formal Hypotheses

### Central Research Question
> Can a system equipped with explicit multi-tier memory, active hypothesis formulation, and prediction-error-driven revision discover reusable, compositional concepts from few observations and generalize systematically to unseen combinations significantly better than classical statistical and neural baselines?

### Formal Research Hypotheses

| ID | Hypothesis Statement | Testing Methodology & Measurable Threshold |
| :--- | :--- | :--- |
| **H1** | A hypothesis-driven program induction learner discovers reusable symbolic concepts from significantly fewer observations than statistical or incremental neural baselines. | Evaluated in **Experiment 001** across fixed observation budgets ($N \in \{10, 25, 50, 100\}$). Must achieve higher sample efficiency ($p < 0.01$, paired bootstrap) over decision-tree and MLP baselines on held-out compositions. |
| **H2** | Active query selection (targeting regions of maximal hypothesis disagreement) reduces the observation budget required to reach 90% held-out accuracy compared to random observation sampling. | Ablation in **Experiment 001**: Compare sample complexity curves under active selection vs. passive uniform random exploration across 20 distinct seeds. |
| **H3** | Epistemic self-correction—explicitly updating, splitting, or falsifying candidate hypotheses upon encountering prediction errors—yields higher held-out accuracy than static, one-pass hypothesis filtering. | Ablation in **Experiment 001**: Compare the full adaptive loop against an ablated learner that commits to initial candidate hypotheses without revision. |
| **H4** | Decoupling cognitive and learning mechanisms (Layers A & B) from environment specifics via a Universal Domain Adapter (Layer C) allows novel environments to be mastered without architectural modification. | Phase 10 validation: Adding symbol sequence, Python evaluation, and toy natural language domains with 0 lines changed in `src/genesis/core`, `src/genesis/memory`, or `src/genesis/learning`. |
| **H5** | Offline memory consolidation (DreamCycle replay and contradiction resolution) preserves earlier task competence during sequential learning without degrading new concept acquisition rate. | Continual learning benchmark (Phase 11): Retention metric $R \ge 0.95$ on Task Set A after training on Task Set B, compared to standard sequential fine-tuning ($R < 0.60$). |
| **H6** | Autonomous code updating—promoting empirically successful candidate procedures and heuristics from the Evolution Lab into production code—accelerates future problem solving without human intervention. | Phase 9/Lab evaluation: Synthesized domain primitives and evolved search heuristics achieve $\ge 25\%$ reduction in search steps on novel tasks, with zero regressions on historical test suites ($R = 1.0$). |

---

## 3. Formal Operational Definitions

To make evaluation more objective, this proposal defines measurable criteria for
the cognitive constructs under study:

### 3.1 Concept
A **Concept** $C = (N, \mathcal{S}, f_\theta)$ is a structured, named entity where:
- $N \in \text{String}$ is a unique identifier.
- $\mathcal{S}$ is an inspectable structural specification (such as a Domain-Specific Language abstract syntax tree, relational graph, or transformation rule).
- $f_\theta: \mathcal{X} \to \mathcal{Y}$ is an executable predictor mapping inputs from domain $\mathcal{X}$ to expected outputs in $\mathcal{Y}$.
- **Measurement**: An entity is accepted as a concept if and only if $f_\theta$ successfully predicts outcomes for inputs $x \notin \mathcal{D}_{\text{derivation}}$ with accuracy above chance.

### 3.2 Reusable
A concept $C$ is **Reusable** if and only if:
- Given derivation in task context $T_1$, $C$ is utilized as a primitive or sub-component in a distinct task context $T_2$ ($T_1 \ne T_2$) without re-learning $\mathcal{S}$ from scratch.
- **Measurement**: Reusability score $\rho(C) = \mathbb{I}(\text{Steps to learn } T_2 \text{ with } C < \text{Steps to learn } T_2 \text{ tabula rasa})$. In Experiment 001, primitive transformations (e.g., `mirror`, `repeat`, `shift`) must be successfully composed into compound programs (e.g., `shift` $\circ$ `mirror`) without re-inducing the primitives.

### 3.3 Independently Discovered
Knowledge is **Independently Discovered** if and only if:
- Formed with `mentor_enabled = False`.
- Zero access to ground-truth rule definitions or latent environment configuration variables.
- Zero exposure to the hidden test partition $\mathcal{D}_{\text{held-out}}$ prior to final unblinded evaluation.
- **Measurement**: Verified by cryptographic audit hashes: training environment trace log contains no reads from `data/hidden/` and no external network calls.

### 3.4 Generalization
**Generalization** is defined as out-of-distribution systematicity:
- Measured as top-1 accuracy on held-out compositions:
  $$\text{Acc}_{\text{gen}} = \frac{1}{|\mathcal{D}_{\text{held-out}}|} \sum_{(x, y) \in \mathcal{D}_{\text{held-out}}} \mathbb{I}(f_{\text{induced}}(x) = y)$$
- where $\mathcal{D}_{\text{held-out}}$ contains composite transformations whose exact combinations were strictly withheld during observation and active query phases.

### 3.5 Verified Knowledge
A hypothesis $H$ transitions to **Verified Knowledge** if and only if all of the following conditions hold simultaneously:
1. **Empirical Survival**: Correctly predicts $k$ consecutive unseen test instances ($k \ge 10$) with accuracy $\text{Acc} \ge \tau_{\text{verified}} = 0.95$.
2. **Confidence Threshold**: Meta-memory estimated confidence $c(H) \ge 0.90$.
3. **Consistency**: Zero unresolved contradiction events recorded against verified semantic memory entries ($\text{Contradictions}(H, \mathcal{M}_{\text{semantic}}) = \emptyset$).
4. **Inspectability**: Provenance links trace back to verifiable episodic observations.

### 3.6 Retention
**Retention** quantifies the resistance to catastrophic forgetting across sequential tasks:
$$R(T_A \mid T_B) = \frac{\text{Acc}(T_A \text{ evaluated after learning } T_B)}{\text{Acc}(T_A \text{ evaluated immediately after learning } T_A)}$$
- **Measurement**: Complete retention corresponds to $R = 1.0$. Catastrophic forgetting is defined as $R < 0.70$.

### 3.7 Calibration
**Calibration** measures whether stated confidence accurately reflects empirical correctness:
$$\text{ECE} = \sum_{m=1}^{M} \frac{|B_m|}{N} |\text{acc}(B_m) - \text{conf}(B_m)|$$
- Where predictions are partitioned into $M=10$ confidence bins $B_m$.
- **Measurement**: A system is well-calibrated if $\text{ECE} \le 0.08$. Stating 95% confidence on an incorrect hypothesis is penalized heavily in meta-memory evaluation.

### 3.8 Autonomous Code Update and Promotion Gate
An **Autonomous Code Update** is an operation whereby candidate executable code (a procedural primitive, domain operator, or search heuristic $\pi_{\text{cand}}$) developed in the sandboxed Evolution Lab is merged into active production code/libraries.
- **Empirical Promotion Gate**: $\pi_{\text{cand}}$ is promoted to production if and only if:
  1. **Performance Gain**: Demonstrates statistically significant superiority over the incumbent implementation on designated tasks ($p < 0.01$).
  2. **Zero Regression**: Retains 100% of existing capabilities on historical regression suites ($R = 1.0$).
  3. **Static Invariants**: Passes static type validation (`mypy --strict`), linting (`ruff`), and security/resource bounds in sandbox execution.
  4. **Micro-kernel Inviolability**: The candidate code does not modify core evaluation metrics, test datasets, or the promotion gate itself.
  5. **Reversibility**: An atomic Git commit and rollback checkpoint are created upon every deployment.

---

## 4. Scope, Non-Goals, and Kill Criteria

### Explicit Non-Goals
1. **Matching Massive Large Language Models**: AURA will not attempt to generate open-ended poetry, essay-length dialogue, or conversational chitchat.
2. **End-to-End Deep Black Boxes**: AURA does not seek to train multi-billion parameter neural networks end-to-end.
3. **GPU Cluster Dependencies**: Core operations must operate with deterministic predictability on modern multi-core consumer CPUs.
4. **Premature Commercialization**: The current project is a research prototype. Productization or claims of user-ready conversational intelligence are out of scope until the evidence and engineering gaps are addressed.

### Pre-Registered Kill & Reassessment Criteria
1. **Experiment 001 Failure**: If, following Experiment 001 and one targeted architectural revision cycle, the active hypothesis learner fails to beat simple baselines (majority-class, decision trees, small MLPs) by a statistically significant margin on held-out compositions, all further architectural development stops immediately to reassess foundational hypotheses.
2. **Consecutive Phase Failure**: If any development phase misses its acceptance criteria on two consecutive full test passes, work pauses until an architectural review determines the theoretical root cause.
3. **Unmitigated Leakage**: Any detection of test-data leakage or illicit evaluation imports renders an experimental run instantly invalid.
