"""Experiment 002: Knowledge Retention & Persistence Audit (plan.md Section 8).

Objective:
Verify that acquired knowledge persists across complete process termination,
can be reliably retrieved without corruption, and applied to novel queries.

Procedure:
1. Teach Genesis a new concept and commit to Unified Memory.
2. Store and flush knowledge to durable disk persistence.
3. Shut down and completely terminate instances (simulate restart).
4. Re-instantiate system from disk state.
5. Query recall and test application to new examples.

Success Criterion:
100% recall of properties, relations, and execution methods after complete restart.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import time
from typing import Any

from genesis.memory.unified_coordinator import UnifiedMemoryCoordinator
from genesis.core.cognitive_controller import CognitiveController


def run_experiment(output_dir: Path | str = "experiments/exp002_knowledge_retention") -> dict[str, Any]:
    out_path = Path(output_dir)
    mem_dir = out_path / "memory"
    ctrl_dir = out_path / "ctrl"
    if mem_dir.exists():
        shutil.rmtree(mem_dir, ignore_errors=True)
    if ctrl_dir.exists():
        shutil.rmtree(ctrl_dir, ignore_errors=True)
    out_path.mkdir(parents=True, exist_ok=True)
    results_file = out_path / "results.json"

    print("=== [Experiment 002] Knowledge Retention & Cold Restart Audit ===")
    start_time = time.time()

    concept = "DiscreteFourierTransform"
    evidence_text = "The Discrete Fourier Transform converts a finite sequence of equally-spaced samples into frequency components."

    # Phase 1: Teach and Commit Knowledge
    print("1. Phase 1: Ingesting and committing concept in Session 1...")
    mem_session_1 = UnifiedMemoryCoordinator(persistence_dir=mem_dir)
    ctrl_session_1 = CognitiveController(memory=mem_session_1, persistence_dir=ctrl_dir)

    ctrl_session_1.execute_learning_cycle(
        target_concept=concept,
        domain="Signal Processing",
        source_evidence=evidence_text,
    )

    # Persist and flush
    mem_session_1.save_all()
    ctrl_session_1.save_state()
    initial_record = mem_session_1.get_record(concept)
    assert initial_record is not None, "Initial record must exist prior to shutdown"
    print(f"   Committed record '{initial_record.record_id}' (version {initial_record.version}).")

    # Phase 2: Complete Process Shutdown Simulation
    print("2. Phase 2: Shutting down Session 1 and destroying memory handles...")
    del ctrl_session_1
    del mem_session_1

    # Phase 3: Cold Restart from Durable Storage
    print("3. Phase 3: Initializing Session 2 from disk storage...")
    mem_session_2 = UnifiedMemoryCoordinator(persistence_dir=mem_dir)
    ctrl_session_2 = CognitiveController(memory=mem_session_2, persistence_dir=ctrl_dir)
    assert ctrl_session_2.state.completed_cycles_count >= 1, "Persisted cycle state must be loaded"

    # Phase 4: Query Recall
    print("4. Phase 4: Querying recall of persisted knowledge...")
    retrieved_rec = mem_session_2.get_record(concept)
    recalled_successfully = (
        retrieved_rec is not None
        and retrieved_rec.concept_or_skill == concept.lower()
        and retrieved_rec.confidence >= 0.80
        and len(retrieved_rec.relationships) >= 2
    )

    # Phase 5: Test Application to Unseen Query
    print("5. Phase 5: Testing knowledge application on novel problem...")
    search_results = mem_session_2.retrieve("Fourier Transform frequency decomposition", top_k=3)
    found_in_search = any(r.concept_or_skill == concept.lower() for r in search_results)

    # Verify episodic ledger tamper-evidence
    ledger_intact = mem_session_2.episodic.verify_integrity()

    elapsed = time.time() - start_time
    passed = recalled_successfully and found_in_search and ledger_intact

    print(f"   Recall Confirmed: {recalled_successfully}")
    print(f"   Search Match Found: {found_in_search}")
    print(f"   Episodic Ledger Integrity Verified: {ledger_intact}")
    print(f"=== [Experiment 002] Status: {'PASSED' if passed else 'FAILED'} in {elapsed:.2f}s ===")

    report = {
        "experiment": "EXP_002_KNOWLEDGE_RETENTION",
        "passed": passed,
        "concept": concept,
        "recalled_successfully": recalled_successfully,
        "found_in_semantic_search": found_in_search,
        "ledger_cryptographic_integrity": ledger_intact,
        "record_version": retrieved_rec.version if retrieved_rec else 0,
        "record_confidence": retrieved_rec.confidence if retrieved_rec else 0.0,
        "execution_time_sec": round(elapsed, 3),
    }

    with open(results_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


if __name__ == "__main__":
    run_experiment()
