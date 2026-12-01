# AURA: Autonomous Universal Learning Intelligence
## Comprehensive System Architecture & Engineering Manual

> **System Version**: `2.1.0`  
> **Architecture Paradigm**: Pure Epistemic Neuro-Symbolic Intelligence (No External LLMs, Zero API Cost)  
> **Core Guarantee**: Deterministic CPU Execution, Cryptographic Auditability, Zero Catastrophic Forgetting

---

## 1. Executive Summary & Foundational Vision

**AURA** (*Autonomous Universal Learning Intelligence*) is a self-grounding cognitive intelligence designed to answer a central computer science question:

> **Can a cognitive system with explicit memory, active hypothesis formulation, and empirical verification acquire reusable concepts, language, and skills from scratch without relying on pre-trained black-box Large Language Models (LLMs)?**

Unlike systems that query closed-source cloud LLMs, AURA builds its own intelligence from ground truth:
- **Zero Cloud Dependence**: Operates locally on standard consumer CPU hardware.
- **$0 API Cost**: Queries open epistemic endpoints (Free Dictionary API, Wikipedia REST API, sanitized web indexing).
- **Epistemic Hygiene**: Strictly separates observations, hypotheses, consensus-evaluated evidence, and verified knowledge.
- **Tamper-Evident Memory**: Every thought, observation, experiment, and conversation is cryptographically sealed into an append-only SHA-256 hash-chained ledger.
- **Paperclip-Inspired Multi-Agent Parallel Swarm**: Dispatches up to 15 concurrent specialist agents (`asyncio.gather`), achieving a 15x acceleration in knowledge induction without compute exhaustion.

---

## 2. High-Level System Architecture

The following diagram illustrates the complete end-to-end information flow of AURA:

```mermaid
flowchart TD
    subgraph UI ["Interactive Control Center & Live Dashboard (FastAPI / D3.js)"]
        D3["Topological Neural Graph<br/>(Force-Directed Canvas)"]
        SWARM_UI["15-Agent Parallel Swarm Matrix<br/>(Real-Time Agent States)"]
        CHAT_UI["Human Dialogue Room<br/>(Natural Chat & Teaching)"]
        LOGS["Real-Time Streaming Event Terminal"]
    end

    subgraph Orchestration ["Cognitive Director & Curriculum"]
        CURR["Universal Epistemic Curriculum<br/>(6 Cognitive Taxonomic Stages)"]
        EXPLORER["Swarm Director (ExplorerAgent)<br/>(Batch Hypothesis Dispatcher)"]
    end

    subgraph SwarmPool ["Paperclip 15-Agent Parallel Research Swarm"]
        direction TB
        W1["Agent Alpha: Lexical Semanticist"]
        W2["Agent Beta: Structural Syntactician"]
        W3["Agent Gamma: Epistemic Ontologist"]
        W4["Agent Delta: Causal Mechanics Analyst"]
        W5["Agent Epsilon: Pragmatic Communicator"]
        W6["Agent Zeta: Empirical Scientist"]
        W7["Agent Eta to Omicron: Logic, Systems, Relations..."]
    end

    subgraph NetworkEngine ["Asynchronous High-Throughput Network Engine"]
        BUCKET["Token-Bucket Rate Limiter<br/>(50 requests/sec limit)"]
        DICT["Free Dictionary API"]
        WIKI["Wikipedia REST API"]
        WEB["Sanitized Web Indexing"]
    end

    subgraph Consensus ["Consensus Validation & Scoring"]
        JUDGE["ReviewerJudge<br/>(Syntactic & Semantic Consistency)"]
        REWARD["RewardEngine<br/>(Reinforcement Scoring & Empirical Accuracy)"]
    end

    subgraph DualMemory ["Genesis-Core Dual Memory Subsystem"]
        SEMANTIC["Semantic Memory<br/>(Triplestore Knowledge Base & Lexicon)"]
        EPISODIC["Episodic Ledger<br/>(SHA-256 Append-Only Blockchain-Style Hash Chain)"]
        CONCEPT_NET["Concept Network<br/>(Pointwise Mutual Information Graph)"]
    end

    subgraph SleepDreaming ["Dreaming & Sleep Consolidation"]
        DREAM["DreamConsolidator<br/>(Synaptic Weight Compaction & Chat Replay)"]
    end

    CURR --> EXPLORER
    EXPLORER -->|Dispatches 15 Tasks| SwarmPool
    SwarmPool --> NetworkEngine
    NetworkEngine --> BUCKET
    BUCKET --> DICT & WIKI & WEB
    SwarmPool -->|Candidate Evidence Bundles| Consensus
    Consensus -->|Validated Relations & Definitions| DualMemory
    SEMANTIC --> CONCEPT_NET
    EPISODIC --> SleepDreaming
    SleepDreaming -->|Consolidated Knowledge| SEMANTIC
    DualMemory <--> UI
```

---

## 3. The 7-Stage Epistemic Cognitive Pipeline

AURA does not randomly browse. Every learning cycle follows a disciplined, 7-stage cognitive loop:

### Stage 1: Epistemic Curriculum Generation (`curriculum.py`)
Learning goals (e.g., *"English Communication"*, *"Quantum Mechanics"*, *"Computer Science"*) are decomposed into 6 cognitive taxonomic stages:
1. **Foundations & Terminology**: Core vocabulary, phonetic structures, and elementary definitions.
2. **Structural Taxonomy & Components**: Hierarchy, classifications, and component breakdowns.
3. **Underlying Mechanisms & Dynamics**: Functional rules, causal interactions, and natural laws.
4. **Core Operational Methods**: Practical techniques, standard procedures, and execution steps.
5. **Advanced Patterns & Synthesis**: Compositionality, structural nuances, and systemic integration.
6. **Creative Generalization & Applications**: Real-world execution, transfer learning, and analogical mapping.

### Stage 2: Hypothesis Formulation & Swarm Batching (`agents.py`)
The `ExplorerAgent` functions as the **Swarm Director**. It generates a batch of 15 diverse, non-overlapping hypotheses. Hypotheses are framed as empirical queries:
- Vocabulary: *"What is the grammatical part of speech and exact definition of 'nuance'?"*
- Relational: *"What foundational mechanisms govern dialogue and turn-taking in communication?"*

### Stage 3: High-Throughput Parallel Research (`network.py`, `agents.py`)
The batch of 15 tasks is dispatched across the **15-Agent Swarm** using non-blocking asynchronous concurrency (`asyncio.gather`).
- A single token-bucket rate limiter enforces a safety envelope of **50 requests per second**.
- Queries Wikipedia REST APIs, lexical dictionary endpoints, and web indexes concurrently.
- Processing 15 hypotheses drops from ~20 seconds sequentially to **~1.5 seconds in parallel**.

### Stage 4: Statistical Concept Network & PMI Induction (`concept_formation.py`)
All cleaned text ingested by the swarm trains a living **Pointwise Mutual Information (PMI)** network:
$$PMI(x, y) = \log \frac{P(x, y)}{P(x)P(y)}$$
- Measures true semantic affinity rather than raw frequency.
- Terms with high mutual information form emergent topological clusters visible in the UI.

### Stage 5: Relational Triple Induction (`english.py`)
Text is parsed into unambiguous semantic triples:
- `subject` — `predicate` (`is_a`, `can_perform`, `has_property`) — `object_val`
- Example: `("chloroplast", "can_perform", "photosynthesis")`
- Example: `("articulate", "is_a", "adjective: expressing oneself clearly")`

### Stage 6: Multi-Perspective Consensus & Review (`ReviewerJudge`)
Before any finding can enter memory, the `ReviewerJudge` conducts three validation gates:
1. **Syntactic Purity**: Rejects pronouns, non-substantive words, and noise.
2. **Contradiction Detection**: Rejects any assertion that directly conflicts with established definitions in semantic memory.
3. **Multi-Source Consensus**: Favors claims confirmed across multiple independent references.
4. **Reinforcement Scoring**: `RewardEngine` awards $+1.0$ for consensus, $+0.5$ for grounded singles, and penalizes $-1.0$ for contradictions.

### Stage 7: Dual Memory Sealing & Sleep Consolidation
- **Semantic Memory**: Validated facts are registered into `data/knowledge_base.json`.
- **Episodic Ledger**: Raw experiences are sealed into `data/genesis/episodic_ledger.jsonl`.
- **Sleep Consolidation (`DreamConsolidator`)**: Offline dreaming cycles replay past episodes, prune low-confidence associations, and compact synaptic weights.

---

## 4. Paperclip-Inspired 15-Agent Parallel Swarm

Inspired by the multi-agent organizational structure of [Paperclip](https://github.com/paperclipai/paperclip), AURA partitions research tasks across 15 named, specialized worker agents:

| Worker ID | Name | Role | Epistemic Focus |
| :--- | :--- | :--- | :--- |
| `Worker-01` | **Agent Alpha** | Lexical Semanticist | Root morphology, definitions, phonetics |
| `Worker-02` | **Agent Beta** | Structural Syntactician | Parts of speech, grammar, syntactic trees |
| `Worker-03` | **Agent Gamma** | Epistemic Ontologist | Taxonomies, classifications, `is_a` relations |
| `Worker-04` | **Agent Delta** | Causal Mechanics Analyst | Operational capabilities, `can_perform` functions |
| `Worker-05` | **Agent Epsilon** | Pragmatic Communicator | Conversational cues, tone, feedback, discourse |
| `Worker-06` | **Agent Zeta** | Empirical Scientist | Natural laws, physical phenomena, biology |
| `Worker-07` | **Agent Eta** | Cognitive Psychologist | Mental models, attention, perception, schemas |
| `Worker-08` | **Agent Theta** | Logical Deduction Agent | Syllogisms, conditional logic, formal inference |
| `Worker-09` | **Agent Iota** | Systems Engineer | Architectures, practical implementations |
| `Worker-10` | **Agent Kappa** | Relational Inducer | Subject-predicate-object knowledge triples |
| `Worker-11` | **Agent Lambda** | Semantic Scout | Association networks, mutual information clusters |
| `Worker-12` | **Agent Mu** | Usage Analyst | Authentic sentence examples, contextual nuance |
| `Worker-13` | **Agent Nu** | Quantitative Formalist | Quantitative properties, bounds, equations |
| `Worker-14` | **Agent Xi** | Comparative Auditor | Distinction boundaries, comparative analysis |
| `Worker-15` | **Agent Omicron** | Synthesis Director | Multi-source evidence fusion and holistic principles |

---

## 5. Dual Memory & Cryptographic Ledger Architecture

AURA's memory system guarantees **Zero Catastrophic Forgetting** and complete auditability:

```
[Genesis-Core Memory]
  ├── Episodic Ledger (data/genesis/episodic_ledger.jsonl)
  │     ├── Block 0: Genesis Seed Hash
  │     ├── Block 1: Hash(Block 0 + Observation 1)
  │     └── Block N: Hash(Block N-1 + Event N)
  │
  ├── Semantic Memory (data/knowledge_base.json)
  │     ├── Vocabulary Lexicon (Pronunciation, POS, Definition, Synonyms)
  │     ├── Relational Triplestore (subject, predicate, object, confidence)
  │     └── Provenance References (URLs, Snippets, Timestamps)
  │
  └── Concept Network (data/concept_network.json)
        └── PMI Matrix & Topological Clusters
```

### Self-Healing Fork Recovery in the Episodic Ledger
To protect against concurrent write collisions or unclean process terminations:
1. Before every write, `_sync_with_disk()` verifies the current file state.
2. On boot, `verify_integrity()` traverses the entire hash chain from block 0.
3. If an index discontinuity or hash fork is detected, `_load()` automatically creates a timestamped backup of the diverged line (`.fork_backup_<timestamp>.jsonl`), truncates the ledger back to the last verified cryptographic block, and resumes cleanly.

---

## 6. Grounded Human Dialogue, Active Teaching & Replay

AURA interacts with humans directly via its interactive chat room:

### 1. Zero-Hallucination Answers
When asked a question, AURA resolves the query against its semantic memory. It only outputs facts verified through its research pipeline, reporting its exact epistemic confidence score.

### 2. Active In-Chat Teaching
When a human states a new fact in dialogue (e.g., *"Photosynthesis is a biochemical process that converts sunlight into sugar"*):
1. AURA recognizes the input as an assertion.
2. Extracts relational triples (`is_a`, `can_perform`).
3. Instantly commits them to the knowledge base.
4. Responds acknowledging the newly learned concept.

### 3. Episodic Chat Replay
Because all chat turns are sealed into the episodic ledger as `EventType.OBSERVATION` records, the user can ask:
- *"Can you replay our conversation?"*
- *"What did we talk about earlier?"*
AURA queries its chronological ledger and replays past user questions and system replies in sequence. During sleep cycles, conversations are consolidated into permanent memory.

---

## 7. Interactive Web Control Center

Start the dashboard:
```bash
python -m genesis ui
```
Access at **`http://127.0.0.1:8000`**:

- **Living Neural Brain View**:
  - D3 force-directed topological network of concepts, definitions, and primitives.
  - Interactive Node Inspector: click any node to view structural details and Python code.
  - **15-Agent Swarm Matrix**: Live telemetry of all 15 agents (Alpha to Omicron), showing active targets, status dots, completed tasks, and real-time throughput.
  - Live Streaming Console Log.
- **Human Conversation & Chat Tab**:
  - Full natural language dialogue interface with speech bubbles.
  - One-click prompt chips to test vocabulary, ask questions, or request episodic chat replays.

---

## 8. Command-Line Interface (CLI) Reference

| Command | Description |
| :--- | :--- |
| `python -m genesis ui` | Launch the web control center and interactive dashboard (port 8000). |
| `python -m genesis` | Run the continuous 15-agent autonomous learning loop in terminal mode. |
| `python -m genesis inspect` | Inspect the persistent knowledge base and compiled procedural memory. |
| `python -m genesis demo` | Run an interactive single-task symbolic learning demo. |
| `python -m genesis exp001` | Execute the formal Experiment 001 benchmark suite. |
| `python -m genesis doc-sync` | Automatically re-synchronize documentation with the running codebase. |
| `python -m genesis test` | Run all automated unit, integration, and security tests. |

---

## 9. Automated Documentation Synchronization Protocol

To ensure documentation **never becomes stale or diverged from the codebase**:
1. **Module Inspection**: `aura.core.doc_sync` dynamically inspects installed modules, memory volumes, ledger block counts, and swarm configurations.
2. **Automated Live Record**: Generates [`docs/LIVE_SYSTEM_STATUS.md`](file:///home/kalki/aura/docs/LIVE_SYSTEM_STATUS.md) on startup, after programmatic changes, or on demand.
3. **Synchronizer CLI**: Run `python -m genesis doc-sync` at any time to regenerate system status documentation.

---

## 10. Verification & Test Suite

The system includes comprehensive automated tests covering all subsystems:
- `tests/unit/test_swarm.py`: 15-agent swarm roles, batch task dispatch, concurrent execution, and telemetry.
- `tests/unit/test_dialogue_replay.py`: Human chat dialogue, in-chat fact learning, and episodic replay.
- `tests/unit/test_ledger.py`: SHA-256 hash chaining, fork detection, and self-healing recovery.
- `tests/unit/test_agents.py`: ExplorerAgent, ResearcherAgent, ReviewerJudge, and RewardEngine.
- `tests/unit/test_network.py`: 50 req/sec token bucket limiter and connection pooling.
- `tests/unit/test_api_server.py`: FastAPI endpoints, status telemetry, and background loops.

Run tests:
```bash
.venv/bin/pytest
```
EOF
