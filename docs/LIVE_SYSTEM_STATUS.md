# AURA Live System Status & State Record

> **Automated System Generation**: This document is maintained automatically by `aura.core.doc_sync`.
> It reflects the live operational state, component topology, memory volumes, and active capabilities of the running AURA intelligence kernel.

---

## 1. System Metadata & Health

| Metric | Current Value | Notes |
| :--- | :--- | :--- |
| **System Version** | `v2.1.0` | Paperclip Multi-Agent Swarm & Grounded Dialogue Release |
| **Last Synchronized** | `2026-11-30 21:32:13` | Synchronized upon programmatic boot/update |
| **Execution Paradigm** | Pure Neuro-Symbolic (No External LLMs) | Deterministic CPU execution with $0 external API cost |
| **Cryptographic Ledger Depth** | **234** sealed blocks | SHA-256 tamper-evident episodic hash-chain |
| **Verified Semantic Relations** | **118088** axioms | Non-contradictory subject-predicate-object triples |
| **Lexicon Vocabulary Entries** | **15331** words | Grounded dictionary definitions & phonetic records |
| **Swarm Parallel Concurrency** | **15** concurrent workers | 15x parallel asynchronous acceleration |
| **Zero-Forgetting Guarantee** | **100% Invariant** | Procedural & episodic append-only verification |

---

## 2. Paperclip-Inspired 15-Agent Parallel Swarm Pool

AURA distributes epistemic investigation across 15 specialized autonomous agents executing concurrently via `asyncio.gather` bounded by a 50 RPS token-bucket limiter.

| Worker ID | Agent Name | Specialist Role | Cognitive / Epistemic Mandate |
| :--- | :--- | :--- | :--- |
| `Worker-01` | **Agent Alpha** | Lexical Semanticist | Definitions, phonetics, and root morphology |
| `Worker-02` | **Agent Beta** | Structural Syntactician | Grammatical roles, parts of speech, and sentence trees |
| `Worker-03` | **Agent Gamma** | Epistemic Ontologist | Taxonomy, hierarchical classifications, and is_a relations |
| `Worker-04` | **Agent Delta** | Causal Mechanics Analyst | Operational capabilities and can_perform functions |
| `Worker-05` | **Agent Epsilon** | Pragmatic Communicator | Conversational cues, tone, feedback, and discourse |
| `Worker-06` | **Agent Zeta** | Empirical Scientist | Physical phenomena, biological systems, and natural laws |
| `Worker-07` | **Agent Eta** | Cognitive Psychologist | Mental models, attention, perception, and reasoning |
| `Worker-08` | **Agent Theta** | Logical Deduction Agent | Syllogisms, conditionality, and formal relations |
| `Worker-09` | **Agent Iota** | Systems Engineer | Practical applications, architecture, and implementations |
| `Worker-10` | **Agent Kappa** | Relational Inducer | Knowledge graph subject-predicate-object triples |
| `Worker-11` | **Agent Lambda** | Semantic Scout | Association networks, mutual information, and clustering |
| `Worker-12` | **Agent Mu** | Usage Analyst | Real-world examples, contextual nuance, and phrasing |
| `Worker-13` | **Agent Nu** | Quantitative Formalist | Formulas, quantitative relations, and structural bounds |
| `Worker-14` | **Agent Xi** | Comparative Auditor | Differences, distinctions, and categorical boundaries |
| `Worker-15` | **Agent Omicron** | Synthesis Director | Multi-source evidence fusion and holistic principles |

---

## 3. Registered Core Subsystems & Components

| Module Namespace | Subsystem Description | Status |
| :--- | :--- | :--- |
| `genesis.core` | Core kernel, event bus, determinism seeds, and documentation sync | **Active** |
| `genesis.domains.english` | Lexicographical domain models, morphological relations, and vocabulary entries | **Active** |
| `genesis.domains.symbol_world` | Abstract symbolic induction and procedural primitive execution | **Active** |
| `genesis.dreaming.consolidation` | Sleep cycle dreaming, procedural abstraction, and conversational consolidation | **Active** |
| `genesis.learning.concept_formation` | Statistical concept networks and Pointwise Mutual Information (PMI) clustering | **Active** |
| `genesis.research.curriculum` | Autonomous curriculum and stage-based cognitive progression | **Active** |
| `genesis.memory.dual_memory` | Genesis-Core dual memory coordinator (Episodic + Semantic) | **Active** |
| `genesis.memory.ledger` | Cryptographic SHA-256 append-only ledger with fork recovery and self-healing | **Active** |
| `genesis.memory.semantic` | Triplestore semantic graph with contradiction detection and confidence scores | **Active** |
| `genesis.reasoning.dialogue` | Grounded conversational engine, in-chat human teaching, and episodic replay | **Active** |
| `genesis.reasoning.qa` | Question-answering inference with zero-hallucination verification | **Active** |
| `genesis.research.agents` | Paperclip-inspired 15-agent parallel research swarm, ReviewerJudge, and RewardEngine | **Active** |
| `genesis.research.network` | 50 requests/sec token-bucket rate limiter and async HTTP connection pool | **Active** |
| `genesis.research.search` | Multi-source evidence gathering (Free Dictionary, Wikipedia, DuckDuckGo) | **Active** |
| `genesis.api.server` | FastAPI web control center, streaming SSE endpoints, and telemetry | **Active** |

---

## 4. Dual Memory & Storage Subsystem

```mermaid
flowchart LR
    subgraph WorkingMemory ["Working Memory"]
        WM["Active Hypotheses & Batch Queue"]
    end

    subgraph EpisodicStore ["Episodic Ledger (data/genesis/episodic_ledger.jsonl)"]
        EL["SHA-256 Hash-Chained Append-Only Blocks<br/>Chronological Audit Trail & Conversational Replay"]
    end

    subgraph SemanticStore ["Semantic Triplestore (data/knowledge_base.json)"]
        SM["Relational Triples ('is_a', 'can_perform', 'has_property')<br/>Contradiction-Rejecting Knowledge Graph"]
    end

    subgraph ConceptNetwork ["Concept Network (data/concept_network.json)"]
        PMI["Pointwise Mutual Information (PMI) Graph<br/>Associative Concept Clusters"]
    end

    subgraph Dreaming ["Sleep Consolidation (genesis.dreaming)"]
        DC["DreamConsolidator: Pruning, Weight Compaction,<br/>Procedural Abstraction & Chat Grounding"]
    end

    WM -->|Candidate Evidence| SemanticStore
    WM -->|Raw Events| EpisodicStore
    SemanticStore --> ConceptNetwork
    EpisodicStore --> Dreaming
    Dreaming -->|Consolidated Knowledge| SemanticStore
```

---

## 5. Documentation Maintenance Protocol

To re-synchronize this document with the running codebase at any time, execute:
```bash
python -m genesis doc-sync
```
Or trigger it programmatically via `genesis.core.doc_sync.sync_system_documentation()`.
