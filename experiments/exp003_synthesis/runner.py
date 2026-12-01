"""Experiment 3: Verifiable Program Synthesis vs. Statistical Memorization.

Hypothesis: Representing discovered relations as executable functional programs achieves
100% held-out generalization on transformation tasks with zero hallucination, whereas
statistical memorization fails on out-of-distribution inputs.
Falsification Gate: Synthesized programs must achieve 100% held-out accuracy on valid tests.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from genesis.learning.synthesis import ProgramSynthesizer, SynthesisTask


class StatisticalMemorizationBaseline:
    """A statistical baseline that memorizes training pairs and uses prefix matching for test cases."""

    def __init__(self) -> None:
        self.memory: dict[tuple[str, ...], list[str]] = {}

    def fit(self, examples: list[tuple[list[str], list[str]]]) -> None:
        for inp, out in examples:
            self.memory[tuple(inp)] = list(out)

    def predict(self, inp: list[str]) -> list[str]:
        # Exact match
        key = tuple(inp)
        if key in self.memory:
            return self.memory[key]
        # Fallback: statistical identity or empty (cannot extrapolate unseen sequences)
        return list(inp)


def run_experiment_3(
    output_path: str = "experiments/exp003_synthesis/results.json",
) -> dict[str, Any]:
    """Run program synthesis vs. statistical memorization across compositional tasks."""
    # Define compositional tasks with short training inputs and out-of-distribution long test inputs
    tasks = [
        SynthesisTask(
            name="task_reverse_shift",
            train_examples=[
                (["A", "B", "C"], ["B", "A", "C"]),  # reverse then shift_1
                (["1", "2", "3", "4"], ["3", "2", "1", "4"]),
                (["X", "Y", "Z"], ["Y", "X", "Z"]),
            ],
            test_examples=[
                # Out-of-distribution long sequences
                (["A", "B", "C", "D", "E", "F"], ["E", "D", "C", "B", "A", "F"]),
                (["1", "2", "3", "4", "5", "6", "7"], ["6", "5", "4", "3", "2", "1", "7"]),
                (["P", "Q", "R", "S"], ["R", "Q", "P", "S"]),
            ],
        ),
        SynthesisTask(
            name="task_swap_pairs",
            train_examples=[
                (["A", "B"], ["B", "A"]),
                (["1", "2", "3", "4"], ["2", "1", "4", "3"]),
                (["X", "Y", "M", "N"], ["Y", "X", "N", "M"]),
            ],
            test_examples=[
                (["A", "B", "C", "D", "E", "F"], ["B", "A", "D", "C", "F", "E"]),
                (["1", "2", "3", "4", "5", "6", "7", "8"], ["2", "1", "4", "3", "6", "5", "8", "7"]),
            ],
        ),
        SynthesisTask(
            name="task_shift_2",
            train_examples=[
                (["A", "B", "C"], ["C", "A", "B"]),
                (["1", "2", "3", "4"], ["3", "4", "1", "2"]),
            ],
            test_examples=[
                (["A", "B", "C", "D", "E"], ["C", "D", "E", "A", "B"]),
                (["1", "2", "3", "4", "5", "6"], ["3", "4", "5", "6", "1", "2"]),
            ],
        ),
    ]

    synthesizer = ProgramSynthesizer(max_depth=3)
    results: list[dict[str, Any]] = []

    for task in tasks:
        # Fit statistical baseline
        stat_model = StatisticalMemorizationBaseline()
        stat_model.fit(task.train_examples)

        # Evaluate statistical baseline on OOD test
        stat_correct = 0
        for inp, expected in task.test_examples:
            if stat_model.predict(inp) == expected:
                stat_correct += 1
        stat_acc = stat_correct / len(task.test_examples)

        # Synthesize program
        prog, evals = synthesizer.synthesize(task)
        synth_acc = 0.0
        if prog is not None:
            synth_correct = 0
            for inp, expected in task.test_examples:
                if prog.execute(inp) == expected:
                    synth_correct += 1
            synth_acc = synth_correct / len(task.test_examples)

        results.append(
            {
                "task": task.name,
                "statistical_ood_accuracy": stat_acc,
                "synthesized_ood_accuracy": synth_acc,
                "synthesized_program": prog.primitives if prog else [],
                "evaluations_used": evals,
            }
        )

    avg_stat_acc = sum(r["statistical_ood_accuracy"] for r in results) / len(results)
    avg_synth_acc = sum(r["synthesized_ood_accuracy"] for r in results) / len(results)

    # Gate: 100% generalization on valid tests (1.0)
    gate_passed = avg_synth_acc == 1.0 and avg_synth_acc > avg_stat_acc

    summary = {
        "avg_statistical_ood_accuracy": avg_stat_acc,
        "avg_synthesized_ood_accuracy": avg_synth_acc,
        "falsification_gate_passed": gate_passed,
        "task_results": results,
    }

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    res = run_experiment_3()
    print("Experiment 3 Complete:")
    print(f"Statistical OOD Accuracy: {res['avg_statistical_ood_accuracy'] * 100:.1f}%")
    print(f"Synthesized OOD Accuracy: {res['avg_synthesized_ood_accuracy'] * 100:.1f}%")
    print(f"Gate Passed:              {res['falsification_gate_passed']}")
