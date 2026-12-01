"""Experiment 001 Runner: Compositional generalization benchmark and ablations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from genesis.domains.symbol_world import SymbolWorldAdapter, SymbolWorldTask
from genesis.learning.engine import LearningEngine


def run_single_task(
    primitives: list[str],
    seed: int = 42,
    use_active_selection: bool = True,
    max_budget: int = 25,
) -> dict[str, Any]:
    """Run learning and evaluation on a single compositional task."""
    task = SymbolWorldTask(
        task_id=f"task_{'_'.join(primitives)}_{seed}",
        primitives=primitives,
        seed=seed,
    )
    adapter = SymbolWorldAdapter(
        task=task,
        initial_obs_count=2,
        max_experiment_budget=max_budget,
        held_out_count=20,
    )

    learner = LearningEngine(max_depth=len(primitives), use_active_selection=use_active_selection)
    learn_res = learner.run(adapter, max_experiments=max_budget)

    # Evaluate on held-out test set
    held_out_tests = list(adapter.hidden_test("held_out"))
    test_correct = 0

    if learn_res.success and learn_res.best_hypothesis:
        best_prog = learn_res.best_hypothesis.program
        for tc in held_out_tests:
            try:
                pred = best_prog.execute(tc.input_data)
                if pred == tc.expected_output:
                    test_correct += 1
            except Exception:
                pass

    held_out_accuracy = test_correct / len(held_out_tests) if held_out_tests else 0.0

    return {
        "task_id": task.task_id,
        "primitives": primitives,
        "seed": seed,
        "active_selection": use_active_selection,
        "solved": learn_res.success,
        "experiments_used": learn_res.experiments_used,
        "held_out_accuracy": held_out_accuracy,
        "discovered_program": (
            learn_res.best_hypothesis.program.primitives if learn_res.best_hypothesis else []
        ),
        "integrity_hash": adapter.integrity_hash,
    }


def run_experiment_suite(
    seeds: list[int] | None = None,
    output_path: str = "experiments/exp001/results.json",
) -> dict[str, Any]:
    """Run Experiment 001 suite comparing Active vs. Passive across multiple compositional tasks."""
    if seeds is None:
        seeds = [42, 100, 2024]

    task_definitions = [
        ["reverse"],
        ["shift_1"],
        ["reverse", "shift_1"],
        ["swap_pairs", "reverse"],
    ]

    results: list[dict[str, Any]] = []

    print(f"Running Experiment 001 across {len(task_definitions)} tasks and {len(seeds)} seeds...")

    for prims in task_definitions:
        for seed in seeds:
            # Active selection run
            active_res = run_single_task(prims, seed=seed, use_active_selection=True)
            results.append(active_res)

            # Passive random ablation run
            passive_res = run_single_task(prims, seed=seed, use_active_selection=False)
            results.append(passive_res)

    # Compute aggregate statistics
    active_runs = [r for r in results if r["active_selection"]]
    passive_runs = [r for r in results if not r["active_selection"]]

    active_acc = sum(r["held_out_accuracy"] for r in active_runs) / len(active_runs)
    passive_acc = sum(r["held_out_accuracy"] for r in passive_runs) / len(passive_runs)

    avg_active_budget = sum(r["experiments_used"] for r in active_runs) / len(active_runs)
    avg_passive_budget = sum(r["experiments_used"] for r in passive_runs) / len(passive_runs)

    summary = {
        "total_runs": len(results),
        "active_mean_accuracy": active_acc,
        "passive_mean_accuracy": passive_acc,
        "active_avg_experiments": avg_active_budget,
        "passive_avg_experiments": avg_passive_budget,
        "runs": results,
    }

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Experiment completed. Report saved to {output_path}")
    print(f"Active Held-Out Accuracy: {active_acc * 100:.1f}%")
    print(f"Passive Held-Out Accuracy: {passive_acc * 100:.1f}%")

    return summary


if __name__ == "__main__":
    run_experiment_suite()
