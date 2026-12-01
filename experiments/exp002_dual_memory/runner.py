"""Experiment 2: Dual-Memory Consolidation vs. Flat Memory across Sequential Conflicting Tasks.

Hypothesis: Interleaved sleep replay from fast episodic memory into a structured procedural
library eliminates catastrophic forgetting when learning sequential, conflicting tasks.
Falsification Gate: Retained accuracy on Task 1 drops by > 5% after learning Task 3.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from genesis.domains.symbol_world import PRIMITIVE_REGISTRY
from genesis.dreaming.consolidation import DreamConsolidator
from genesis.memory.dual_memory import DualMemorySystem
from genesis.memory.events import EventType


class NaiveFlatMemory:
    """A baseline flat memory model that sequentially overwrites its active rule with the latest task."""

    def __init__(self) -> None:
        self.active_rule: str | None = None

    def learn_task(self, task_name: str, rule: str) -> None:
        # Overwrites prior rule (catastrophic interference)
        self.active_rule = rule

    def execute(self, seq: list[str]) -> list[str]:
        if not self.active_rule:
            return seq
        fn = PRIMITIVE_REGISTRY.get(self.active_rule)
        return fn(seq) if fn else seq


def run_experiment_2(
    output_path: str = "experiments/exp002_dual_memory/results.json",
) -> dict[str, Any]:
    """Execute sequential learning across 3 conflicting tasks."""
    # Task Definitions
    task1_name = "task1_reverse"
    task1_rule = "reverse"
    task1_tests = [
        (["A", "B", "C"], ["C", "B", "A"]),
        (["1", "2", "3", "4"], ["4", "3", "2", "1"]),
        (["X", "Y"], ["Y", "X"]),
    ]

    task2_name = "task2_shift"
    task2_rule = "shift_1"
    task2_tests = [
        (["A", "B", "C"], ["B", "C", "A"]),
        (["1", "2", "3", "4"], ["2", "3", "4", "1"]),
    ]

    task3_name = "task3_swap"
    task3_rule = "swap_pairs"
    task3_tests = [
        (["A", "B", "C", "D"], ["B", "A", "D", "C"]),
        (["1", "2", "3", "4"], ["2", "1", "4", "3"]),
    ]

    # --- System A: Naive Flat Memory ---
    flat = NaiveFlatMemory()
    flat.learn_task(task1_name, task1_rule)
    flat.learn_task(task2_name, task2_rule)
    flat.learn_task(task3_name, task3_rule)

    # Evaluate Flat on Task 1
    flat_task1_correct = sum(
        1 for inp, exp in task1_tests if flat.execute(inp) == exp
    )
    flat_task1_retention = flat_task1_correct / len(task1_tests)

    # --- System B: Dual-Memory CLS Architecture ---
    dual = DualMemorySystem()
    consolidator = DreamConsolidator(dual)

    # Learn & Consolidate Task 1
    dual.record_experience(
        EventType.OBSERVATION,
        {"task": task1_name, "rule": task1_rule},
    )
    consolidator.compress_frequent_sequence(
        new_primitive_name="skill_task1",
        sequence=[task1_rule],
        test_cases=task1_tests,
        provenance_task=task1_name,
    )

    # Learn & Consolidate Task 2
    dual.record_experience(
        EventType.OBSERVATION,
        {"task": task2_name, "rule": task2_rule},
    )
    consolidator.compress_frequent_sequence(
        new_primitive_name="skill_task2",
        sequence=[task2_rule],
        test_cases=task2_tests,
        provenance_task=task2_name,
    )

    # Learn & Consolidate Task 3
    dual.record_experience(
        EventType.OBSERVATION,
        {"task": task3_name, "rule": task3_rule},
    )
    consolidator.compress_frequent_sequence(
        new_primitive_name="skill_task3",
        sequence=[task3_rule],
        test_cases=task3_tests,
        provenance_task=task3_name,
    )

    # Run sleep cycle (replays all contracts)
    sleep_report = consolidator.run_sleep_cycle()

    # Evaluate Dual Memory on Task 1
    task1_fn = dual.procedural.get_callable("skill_task1")
    dual_task1_correct = sum(
        1 for inp, exp in task1_tests if task1_fn(inp) == exp
    )
    dual_task1_retention = dual_task1_correct / len(task1_tests)

    retention_drop = 1.0 - dual_task1_retention
    # Gate: retention drop must be <= 5% (0.05)
    gate_passed = retention_drop <= 0.05

    summary = {
        "flat_memory_task1_retention": flat_task1_retention,
        "dual_memory_task1_retention": dual_task1_retention,
        "retention_drop": retention_drop,
        "sleep_report": sleep_report,
        "falsification_gate_passed": gate_passed,
    }

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    res = run_experiment_2()
    print("Experiment 2 Complete:")
    print(f"Flat Memory Retention: {res['flat_memory_task1_retention'] * 100:.1f}%")
    print(f"Dual Memory Retention: {res['dual_memory_task1_retention'] * 100:.1f}%")
    print(f"Gate Passed:           {res['falsification_gate_passed']}")
