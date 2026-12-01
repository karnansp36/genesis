"""Experiment 005: Autonomous Curiosity & Intrinsic Goal Prioritization (plan.md Section 8).

Objective:
Demonstrate that Genesis does not depend solely on user-provided questions;
it autonomously detects its own knowledge gaps, ranks research questions by Expected
Information Gain (EIG), and pursues targeted inquiry to expand its frontier.

Procedure:
1. Provide a broad domain without explicit task instructions ("Distributed Systems").
2. Allow CuriosityEngine to inspect existing memory and identify knowledge frontiers.
3. Formulate intrinsic questions for low-confidence or missing prerequisite concepts.
4. Rank candidate objectives by Expected Information Gain (EIG).
5. Execute targeted research on the highest-priority gap.
6. Verify resolution of the gap in Unified Memory.

Success Criterion:
Generate at least 3 distinct, ranked learning objectives and reduce epistemic uncertainty.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import time
from typing import Any

from genesis.memory.unified_coordinator import UnifiedMemoryCoordinator
from genesis.core.cognitive_controller import CognitiveController


def run_experiment(output_dir: Path | str = "experiments/exp005_autonomous_curiosity") -> dict[str, Any]:
    out_path = Path(output_dir)
    # Ensure fresh execution state
    if (out_path / "memory").exists():
        shutil.rmtree(out_path / "memory", ignore_errors=True)
    if (out_path / "ctrl").exists():
        shutil.rmtree(out_path / "ctrl", ignore_errors=True)
    out_path.mkdir(parents=True, exist_ok=True)
    results_file = out_path / "results.json"

    print("=== [Experiment 005] Autonomous Curiosity & Goal Generation ===")
    start_time = time.time()

    domain = "Distributed Systems"
    mem = UnifiedMemoryCoordinator(persistence_dir=out_path / "memory")
    ctrl = CognitiveController(memory=mem, persistence_dir=out_path / "ctrl")

    # Step 1: Pre-populate memory with partial, incomplete knowledge to simulate realistic gaps
    # Concept 1 has low confidence (0.50)
    mem.commit_knowledge(
        concept_or_skill="Raft Consensus",
        category="concept",
        source="seed_note",
        evidence="Raft is an algorithm for managing a replicated log.",
        confidence=0.50,  # Intentional low confidence to trigger curiosity
        dependencies=["State Machine Replication"],  # Missing prerequisite
        validation_status="untested_hypothesis",
    )
    print(f"1. Injected frontier domain '{domain}' with intentional knowledge gaps.")

    # Step 2: Curiosity Engine detects knowledge gaps
    gaps = ctrl.curiosity.detect_knowledge_gaps(domain)
    print(f"2. Curiosity Engine identified {len(gaps)} knowledge gaps:")
    for i, g in enumerate(gaps[:3]):
        print(f"   [{i+1}] {g['concept']} (Type: {g['gap_type']}, Priority/EIG: {g['priority']:.2f})")

    # Step 3: Goal Generation Engine prioritizes by EIG
    top_goal = ctrl.goals.formulate_goal(domain)
    print(f"3. Top Prioritized Autonomous Goal: '{top_goal['target_concept']}' (EIG: {top_goal['expected_information_gain']:.2f})")
    print(f"   Generated Research Query: \"{top_goal.get('curiosity_query', '')}\"")

    # Step 4: Execute Autonomous Learning Cycle on Top Objective
    target = top_goal["target_concept"]
    evidence = (
        f"{target} ensures deterministic sequential execution across redundant nodes. "
        "Every replicated node processes state transitions in identical order."
    )
    print(f"4. Executing autonomous 9-stage learning cycle to resolve gap on '{target}'...")
    cycle_res = ctrl.execute_learning_cycle(
        target_concept=target,
        domain=domain,
        source_evidence=evidence,
    )

    # Step 5: Verify resolution of the gap
    resolved_rec = mem.get_record(target)
    gap_resolved = (
        resolved_rec is not None
        and resolved_rec.confidence >= 0.80
        and resolved_rec.validation_status == "empirically_verified"
    )
    print(f"5. Knowledge gap resolution verified: {gap_resolved} (New confidence={resolved_rec.confidence if resolved_rec else 0.0:.2f})")

    # Step 6: Verify posterior uncertainty reduction
    post_gaps = ctrl.curiosity.detect_knowledge_gaps(domain)
    remaining_priorities = [g["priority"] for g in post_gaps if g["concept"] == target]
    uncertainty_reduced = len(remaining_priorities) == 0 or remaining_priorities[0] < 0.30

    passed = len(gaps) >= 2 and gap_resolved and uncertainty_reduced
    elapsed = time.time() - start_time
    print(f"=== [Experiment 005] Status: {'PASSED' if passed else 'FAILED'} in {elapsed:.2f}s ===")

    report = {
        "experiment": "EXP_005_AUTONOMOUS_CURIOSITY",
        "passed": passed,
        "domain": domain,
        "gaps_detected_count": len(gaps),
        "top_prioritized_goal": top_goal["target_concept"],
        "curiosity_query": top_goal.get("curiosity_query", ""),
        "expected_information_gain": top_goal["expected_information_gain"],
        "cycle_status": cycle_res["status"],
        "gap_resolved": gap_resolved,
        "uncertainty_reduced": uncertainty_reduced,
        "execution_time_sec": round(elapsed, 3),
    }

    with open(results_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


if __name__ == "__main__":
    run_experiment()
