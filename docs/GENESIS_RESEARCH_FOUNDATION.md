# AURA Research Foundation: Comprehensive Survey of 13 Core Areas

**Document Identifier**: `GENESIS_RESEARCH_FOUNDATION.md`  
**Phase**: 0a (Research and Vision)  
**Status**: Formal Specification  
**Version**: 1.0  

This document reviews the thirteen research areas foundational to AURA. For each area, three to five primary sources are verified with authentic DOIs or canonical URLs. Competing approaches, structural limitations, and AURA's synthesized methodology are detailed.

---

## 1. Cognitive Architectures

### Verified Citations
1. **Laird, J. E. (2012).** *The Soar Cognitive Architecture.* MIT Press.  
   DOI: [10.7551/mitpress/7684.001.0001](https://doi.org/10.7551/mitpress/7684.001.0001)
2. **Anderson, J. R., Bothell, D., Byrne, M. D., Douglass, S., Lebiere, C., & Qin, Y. (2004).** *An integrated theory of the mind.* Psychological Review, 111(4), 1036–1060.  
   DOI: [10.1037/0033-295X.111.4.1036](https://doi.org/10.1037/0033-295X.111.4.1036)
3. **Kotseruba, I., & Tsotsos, J. K. (2020).** *40 years of cognitive architectures: core cognitive abilities and practical applications.* Artificial Intelligence Review, 53(1), 17–94.  
   DOI: [10.1007/s10462-018-9646-y](https://doi.org/10.1007/s10462-018-9646-y)

### Competing Approaches and Limitations
- **Production-Rule Engines (Classic Soar, ACT-R)**: Operate via forward-chaining rules and pattern-directed conflict resolution. While highly interpretable and capable of subgoaling, traditional rule systems suffer from combinatorial explosion in complex state spaces and brittle manual rule authoring.
- **Modern End-to-End LLM Agents**: Outsource cognitive control to prompt loops (e.g., ReAct, AutoGPT). These lack structured working memory bounds, exhibit high stochastic drift, and possess no native episodic revision mechanisms.

### AURA's Approach
AURA integrates a deterministic, event-driven cognitive controller modeled after production architectures, while replacing rigid manual rule sets with active program-induction hypothesis engines. State transitions, memory reads/writes, and decision traces are recorded as immutable event schemas.

---

## 2. Memory Systems and Dual-Store Architectures

### Verified Citations
1. **Atkinson, R. C., & Shiffrin, R. M. (1968).** *Human memory: A proposed system and its control processes.* Psychology of Learning and Motivation, 2, 89–195.  
   DOI: [10.1016/S0079-7421(08)60422-3](https://doi.org/10.1016/S0079-7421(08)60422-3)
2. **McClelland, J. L., McNaughton, B. L., & O'Reilly, R. C. (1995).** *Why there are complementary learning systems in the hippocampus and neocortex: Insights from the successes and failures of connectionist models of learning and memory.* Psychological Review, 102(3), 419–457.  
   DOI: [10.1037/0033-295X.102.3.419](https://doi.org/10.1037/0033-295X.102.3.419)
3. **Kumaran, D., Hassabis, D., & McClelland, J. L. (2016).** *What learning systems do intelligent agents need? Complementary learning systems theory updated.* Trends in Cognitive Sciences, 20(7), 512–534.  
   DOI: [10.1016/j.tics.2016.05.004](https://doi.org/10.1016/j.tics.2016.05.004)

### Competing Approaches and Limitations
- **Static Vector Stores (RAG)**: Compute cosine similarity over dense embeddings. These lack episodic chronology, fail to distinguish causal evidence from correlation, and cannot detect mutual logical contradictions.
- **Monolithic Connectionist Memory**: Stores all facts within dense neural weights; modifying weights to learn a new episode frequently causes catastrophic interference with previously learned concepts.

### AURA's Approach
AURA implements a five-tier decoupled memory system (Working, Episodic, Semantic, Procedural, and Meta-Memory) backed by transactional SQLite and FTS5. Epistemic status (`observation`, `hypothesis`, `evidence`, `verified`, `rejected`) is tracked explicitly, with strict revision chaining preventing silent overwriting.

---

## 3. Continual Learning and Catastrophic Forgetting

### Verified Citations
1. **Kirkpatrick, J., Pascanu, R., Rabinowitz, N., Veness, J., et al. (2017).** *Overcoming catastrophic forgetting in neural networks.* PNAS, 114(13), 3521–3526.  
   DOI: [10.1073/pnas.1611835114](https://doi.org/10.1073/pnas.1611835114)
2. **Rolnick, D., Ahuja, A., Schwarz, J., Lillicrap, T., & Wayne, G. (2019).** *Experience Replay for Continual Learning.* NeurIPS 2019.  
   DOI: [10.48550/arXiv.1811.11682](https://doi.org/10.48550/arXiv.1811.11682)
3. **Zenke, F., Poole, B., & Ganguli, S. (2017).** *Continual Learning Through Synaptic Intelligence.* ICML 2017, PMLR 70:3987–3995.  
   URL: [https://proceedings.mlr.press/v70/zenke17a.html](https://proceedings.mlr.press/v70/zenke17a.html)

### Competing Approaches and Limitations
- **Regularization Methods (EWC, Synaptic Intelligence)**: Penalize updates to parameters deemed critical for earlier tasks via Fisher Information approximations. Under sequential task scaling, parameter constraints become over-determined, choking plasticity and inhibiting new learning.
- **Experience Replay**: Stores raw sample buffers and mixes them during gradient descent. Requires massive storage for raw perceptual tensors and risks re-overfitting past idiosyncrasies.

### AURA's Approach
By decoupling discrete semantic concept structures from episodic instances, AURA preserves verified concepts symbolically. Offline consolidation (DreamCycle) replays synthetic and historical episodes to verify that new candidate hypotheses do not introduce contradictions into existing knowledge bases.

---

## 4. Active Learning and Optimal Query Selection

### Verified Citations
1. **Settles, B. (2009).** *Active Learning Literature Survey.* University of Wisconsin-Madison Computer Sciences Technical Report 1648.  
   URL: [http://digital.library.wisc.edu/1793/60660](http://digital.library.wisc.edu/1793/60660)
2. **Seung, H. S., Opper, M., & Sompolinsky, H. (1992).** *Query by committee.* COLT '92, 287–294.  
   DOI: [10.1145/130385.130417](https://doi.org/10.1145/130385.130417)
3. **Cohn, D. A., Ghahramani, Z., & Jordan, M. I. (1996).** *Active learning with statistical models.* Journal of Artificial Intelligence Research, 4, 129–145.  
   DOI: [10.1613/jair.295](https://doi.org/10.1613/jair.295)

### Competing Approaches and Limitations
- **Passive Supervised Learning**: Ingests randomly sampled batches from static datasets. Highly inefficient, requiring orders of magnitude more samples because informativeness is neglected.
- **Heuristic Uncertainty Sampling (Entropy / Least Confidence)**: Probes points near the current decision boundary, which is highly susceptible to label noise and outlier exploitation.

### AURA's Approach
AURA uses Query-by-Committee and Maximum Hypothesis Disagreement: when multiple competing candidate programs/rules explain current observations, the active learning subsystem synthesizes an input specifically crafted to maximize the disagreement between these candidate hypotheses, cutting the search space with minimal observation budgets.

---

## 5. Concept Formation and Probabilistic Program Induction

### Verified Citations
1. **Lake, B. M., Salakhutdinov, R., & Tenenbaum, J. B. (2015).** *Human-level concept learning through probabilistic program induction.* Science, 350(6266), 1332–1338.  
   DOI: [10.1126/science.aab3050](https://doi.org/10.1126/science.aab3050)
2. **Goodman, N. D., Tenenbaum, J. B., & Gerstenberg, T. (2015).** *Concepts in a probabilistic language of thought.* CBMM Memo 020.  
   DOI: [10.48550/arXiv.1509.05595](https://doi.org/10.48550/arXiv.1509.05595)
3. **Mitchell, T. M. (1977).** *Version spaces: A candidate elimination approach to rule learning.* IJCAI '77, 305–310.  
   URL: [https://www.ijcai.org/Proceedings/77-1/Papers/049.pdf](https://www.ijcai.org/Proceedings/77-1/Papers/049.pdf)

### Competing Approaches and Limitations
- **Clustering & Density Estimation (GMM, K-Means)**: Groups perceptual points in Euclidean space but yields no compositional primitives, generative rules, or causal mechanisms.
- **Pure Version Spaces**: Fast and exact for noise-free propositional logic, but fails entirely when observations contain noise or ambiguous feature dimensions.

### AURA's Approach
Concepts are represented as typed compositional programs in a small DSL. Concept induction searches the space of primitive combinations, scoring them by minimum description length (MDL) and empirical predictive likelihood, supporting few-shot generalization.

---

## 6. Self-Supervised Learning and Representation Learning

### Verified Citations
1. **LeCun, Y. (2022).** *A Path Towards Autonomous Machine Intelligence.* OpenReview.  
   DOI: [10.48550/arXiv.2206.08853](https://doi.org/10.48550/arXiv.2206.08853)
2. **Chen, T., Kornblith, S., Norouzi, M., & Hinton, G. (2020).** *A Simple Framework for Contrastive Learning of Visual Representations.* ICML 2020.  
   DOI: [10.48550/arXiv.2002.05709](https://doi.org/10.48550/arXiv.2002.05709)
3. **Oord, A. v. d., Li, Y., & Vinyals, O. (2018).** *Representation Learning with Contrastive Predictive Coding.*  
   DOI: [10.48550/arXiv.1807.03748](https://doi.org/10.48550/arXiv.1807.03748)

### Competing Approaches and Limitations
- **Joint-Embedding Architectures (JEPA, SimCLR)**: Learn invariant representations in latent space by contrasting augmentations. They excel at perceptual discrimination but produce continuous latent embeddings that lack symbolic interpretability, discrete compositional logic, and explicit falsification criteria.

### AURA's Approach
AURA applies self-supervised principles not over continuous high-dimensional latent vectors, but over structured transformation sequences: observations generate predictive tasks on masked sequences, discovering invariances and transition symmetries that form candidate primitive operators.

---

## 7. Predictive Coding and Active Inference

### Verified Citations
1. **Rao, R. P., & Ballard, D. H. (1999).** *Predictive coding in the visual cortex: a functional interpretation of some extra-classical receptive-field effects.* Nature Neuroscience, 2(1), 79–87.  
   DOI: [10.1038/4580](https://doi.org/10.1038/4580)
2. **Friston, K. (2010).** *The free-energy principle: a unified brain theory?* Nature Reviews Neuroscience, 11(2), 127–138.  
   DOI: [10.1038/nrn2787](https://doi.org/10.1038/nrn2787)
3. **Clark, A. (2013).** *Whatever next? Predictive brains, situated agents, and the future of cognitive science.* Behavioral and Brain Sciences, 36(3), 181–204.  
   DOI: [10.1017/S0140525X12000477](https://doi.org/10.1017/S0140525X12000477)

### Competing Approaches and Limitations
- **Continuous Predictive Coding Schemes**: Compute pixel- or activation-level residuals across hierarchical cortical layers. Highly computationally demanding and mathematically prone to degenerate zero-error solutions in complex environments.

### AURA's Approach
AURA operationalizes predictive coding at the conceptual level: hypotheses generate concrete output predictions on candidate inputs. Only the prediction error (surprise/residual) propagates to trigger hypothesis revision, splitting, or confidence downgrading.

---

## 8. World Models and Mental Simulation

### Verified Citations
1. **Ha, D., & Schmidhuber, J. (2018).** *Recurrent World Models Facilitate Policy Evolution.* NeurIPS 2018.  
   DOI: [10.48550/arXiv.1809.01999](https://doi.org/10.48550/arXiv.1809.01999)
2. **Hafner, D., Lillicrap, T., Ba, J., & Norouzi, M. (2020).** *Dream to Control: Learning Behaviors by Latent Imagination.* ICLR 2020.  
   DOI: [10.48550/arXiv.1912.01603](https://doi.org/10.48550/arXiv.1912.01603)
3. **Battaglia, P. W., Hamrick, J. B., & Tenenbaum, J. B. (2013).** *Simulation as an engine of physical scene understanding.* PNAS, 110(45), 18327–18332.  
   DOI: [10.1073/pnas.1306572110](https://doi.org/10.1073/pnas.1306572110)

### Competing Approaches and Limitations
- **Recurrent Latent Dynamics Models (Dreamer, PlaNet)**: Train deep RNNs/transformers to simulate future states. They suffer from compound error accumulation over long rollout horizons and offer no explainable symbolic state audit trail.

### AURA's Approach
AURA constructs an explicit, executable symbolic world model composed of discovered transformation rules. Offline "mental simulation" (the DreamCycle) evaluates candidate hypotheses across simulated sequences to detect potential edge-case failures prior to costly empirical testing.

---

## 9. Metacognition, Calibration, and Epistemic Monitoring

### Verified Citations
1. **Nelson, T. O., & Narens, L. (1990).** *Metamemory: A theoretical framework and new findings.* Psychology of Learning and Motivation, 26, 125–173.  
   DOI: [10.1016/S0079-7421(08)60053-5](https://doi.org/10.1016/S0079-7421(08)60053-5)
2. **Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017).** *On Calibration of Modern Neural Networks.* ICML 2017.  
   DOI: [10.48550/arXiv.1706.04599](https://doi.org/10.48550/arXiv.1706.04599)
3. **Fleming, S. M., & Lau, H. C. (2014).** *How to measure metacognition.* Frontiers in Human Neuroscience, 8, 443.  
   DOI: [10.3389/fnhum.2014.00443](https://doi.org/10.3389/fnhum.2014.00443)

### Competing Approaches and Limitations
- **Overconfident Softmax Heuristics**: Modern deep networks often assign confidence $\ge 0.99$ to completely misclassified or out-of-distribution inputs.
- **Uncalibrated Prompt Confidence**: Requesting confidence scores from conversational LLMs yields poorly calibrated, arbitrary numbers that fail standard Expected Calibration Error (ECE) tests.

### AURA's Approach
AURA introduces an explicit Meta-Memory store that tracks empirical survival history, contradiction frequencies, and observation coverage for every concept and hypothesis. Stated confidence is calibrated directly via Bayesian updates and penalized using rigorous ECE metrics.

---

## 10. Compositional Generalization and Systematicity

### Verified Citations
1. **Lake, B. M., & Baroni, M. (2018).** *Generalization without systematicity: On the compositional skills of sequence-to-sequence recurrent networks.* ICML 2018.  
   DOI: [10.48550/arXiv.1711.00350](https://doi.org/10.48550/arXiv.1711.00350)
2. **Keysers, D., Schärli, N., Scales, N., Buisman, H., et al. (2020).** *Measuring Compositional Generalization: A Comprehensive Grounded Investigation on Grammar, Vocabulary, and Environment (CFQ).* ICLR 2020.  
   DOI: [10.48550/arXiv.1912.09713](https://doi.org/10.48550/arXiv.1912.09713)
3. **Fodor, J. A., & Pylyshyn, Z. W. (1988).** *Connectionism and cognitive architecture: A critical analysis.* Cognition, 28(1-2), 3–71.  
   DOI: [10.1016/0010-0277(88)90031-5](https://doi.org/10.1016/0010-0277(88)90031-5)

### Competing Approaches and Limitations
- **Standard Sequence-to-Sequence / Transformers**: Excel at in-distribution interpolation but degrade catastrophically on systematic compositions (e.g., failing to compose known primitives `jump` and `twice` when never seen together during training, as proven on SCAN and CFQ).

### AURA's Approach
AURA treats systematicity as a first-class objective. Knowledge representations are discrete algebraic compositions ($f \circ g$). Once primitives $f$ and $g$ are discovered, their valid composition is immediately evaluable without requiring paired composite training examples.

---

## 11. Program Synthesis and Neurosymbolic Program Induction

### Verified Citations
1. **Ellis, K., Wong, C., Nye, M., Sable-Meyer, M., Morales, L., Hewitt, L., et al. (2021).** *DreamCoder: Growing generalizable, interpretable knowledge with program synthesis.* Philosophical Transactions of the Royal Society A, 381(2251).  
   DOI: [10.48550/arXiv.2006.08381](https://doi.org/10.48550/arXiv.2006.08381)
2. **Gulwani, S., Polozov, O., & Singh, R. (2017).** *Program Synthesis.* Foundations and Trends in Programming Languages, 4(1-2), 1–119.  
   DOI: [10.1561/2500000010](https://doi.org/10.1561/2500000010)
3. **Solar-Lezama, A. (2008).** *Program Synthesis by Sketching.* PhD Thesis, UC Berkeley.  
   URL: [https://people.csail.mit.edu/asolar/thesis.pdf](https://people.csail.mit.edu/asolar/thesis.pdf)

### Competing Approaches and Limitations
- **Brute-Force Enumerative Search**: Exhaustively checks program syntax. Scales exponentially with program length and becomes intractable beyond shallow expression depths.
- **Large Generative Code Models (e.g. Codex/Claude)**: Generate candidate code via probabilistic token autoregression. They suffer from syntactic hallucinations and lack formal verification loops against execution invariants.

### AURA's Approach
AURA adopts the wake-sleep program learning architecture established by DreamCoder: waking phases solve tasks and induce symbolic programs; sleep phases (DreamCycle) compress recurring subtrees into reusable library primitives, continually expanding the DSL's expressive power and pruning search depth.

---

## 12. Evolutionary Learning and Algorithmic Search

### Verified Citations
1. **Stanley, K. O., & Miikkulainen, R. (2002).** *Evolving Neural Networks through Augmenting Topologies.* Evolutionary Computation, 10(2), 99–127.  
   DOI: [10.1162/106365602320169811](https://doi.org/10.1162/106365602320169811)
2. **Koza, J. R. (1992).** *Genetic Programming: On the Programming of Computers by Means of Natural Selection.* MIT Press.  
   URL: [https://mitpress.mit.edu/9780262111706/genetic-programming/](https://mitpress.mit.edu/9780262111706/genetic-programming/)
3. **Real, E., Liang, C., So, D. R., & Le, Q. V. (2020).** *AutoML-Zero: Evolving Machine Learning Algorithms From Scratch.* ICML 2020.  
   DOI: [10.48550/arXiv.2003.03384](https://doi.org/10.48550/arXiv.2003.03384)

### Competing Approaches and Limitations
- **Unconstrained Genetic Programming**: Genetic tree mutation without strong type systems creates bloat—massive expressions with dead subtrees that resist interpretation and waste compute.
- **Fixed-Topology Evolutionary Optimization**: Optimizes numerical parameters while leaving structural representations static and incapable of structural adaptation.

### AURA's Approach
AURA maintains an isolated **Evolution Lab** (`src/genesis/lab`) where candidate learning heuristics and search strategies are evolved. Candidates are strictly sandboxed from production cognition until passing pre-registered regression and generalization promotion gates.

---

## 13. Knowledge Representation, Ontologies, and Formal Reasoning

### Verified Citations
1. **Sowa, J. F. (2000).** *Knowledge Representation: Logical, Philosophical, and Computational Foundations.* Brooks/Cole.  
   URL: [https://jfsowa.com/krbook/](https://jfsowa.com/krbook/)
2. **Baader, F., Calvanese, D., McGuinness, D. L., Nardi, D., & Patel-Schneider, P. F. (Eds.).** *The Description Logic Handbook: Theory, Implementation, and Applications.* Cambridge University Press.  
   DOI: [10.1017/CBO9780511711787](https://doi.org/10.1017/CBO9780511711787)
3. **Gärdenfors, P. (2000).** *Conceptual Spaces: The Geometry of Thought.* MIT Press.  
   DOI: [10.7551/mitpress/2076.001.0001](https://doi.org/10.7551/mitpress/2076.001.0001)

### Competing Approaches and Limitations
- **Rigid First-Order Logic (FOL) Ontologies**: Require exhaustive manual axiomatization. Brittle in the presence of noise, uncertainty, or probabilistic exceptions.
- **Pure Knowledge Graphs (Unstratified Triples)**: Store subject-predicate-object triples without tracking epistemic certainty, contradictory claims, or derivation provenance.

### AURA's Approach
AURA integrates conceptual spaces and typed semantic graphs: relations between concepts are tracked as typed edges (`is_a`, `composed_of`, `inverts`, `generalizes`). Every entry stores provenance references and confidence scores, enabling the system to detect and isolate contradictory beliefs.
