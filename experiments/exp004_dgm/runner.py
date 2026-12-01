"""Experiment 4: Sandboxed Darwin Gödel Machine (DGM) Self-Modification of Search Heuristics.

Hypothesis: An evolutionary code loop can propose and validate mutations to its own search heuristic,
demonstrating statistically significant performance gains (>= 15% reduction in search steps)
on a benchmark suite without regressions.
Falsification Gate: Self-modified heuristics fail to achieve >= 15% reduction or produce regressions.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from genesis.core.evolution import DGMEvolutionEngine
from genesis.learning.dsl import Program
from genesis.learning.synthesis import SynthesisTask


def create_standard_benchmark_suite() -> list[SynthesisTask]:
    """Create a standardized suite of diverse multi-step transformation tasks."""
    p1 = Program(primitives=["shift_1", "reverse"])
    p2 = Program(primitives=["shift_1", "swap_pairs"])
    p3 = Program(primitives=["reverse", "shift_2"])

    inputs = [
        ["A", "B", "C", "D"],
        ["1", "2", "3", "4"],
        ["W", "X", "Y", "Z"],
    ]
    test_inputs = [
        ["P", "Q", "R", "S"],
        ["5", "6", "7", "8"],
    ]

    return [
        SynthesisTask(
            name="bench_shift1_reverse",
            train_examples=[(inp, p1.execute(inp)) for inp in inputs],
            test_examples=[(inp, p1.execute(inp)) for inp in test_inputs],
        ),
        SynthesisTask(
            name="bench_shift1_swap",
            train_examples=[(inp, p2.execute(inp)) for inp in inputs],
            test_examples=[(inp, p2.execute(inp)) for inp in test_inputs],
        ),
        SynthesisTask(
            name="bench_reverse_shift2",
            train_examples=[(inp, p3.execute(inp)) for inp in inputs],
            test_examples=[(inp, p3.execute(inp)) for inp in test_inputs],
        ),
    ]


def run_experiment_4(
    generations: int = 25,
    seed: int = 42,
    output_path: str = "experiments/exp004_dgm/results.json",
) -> dict[str, Any]:
    """Execute DGM self-evolution cycle on search heuristics."""
    suite = create_standard_benchmark_suite()
    engine = DGMEvolutionEngine(benchmark_tasks=suite, seed=seed, target_improvement=0.15)

    res = engine.run_evolution_cycle(generations=generations)

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)

    return res


if __name__ == "__main__":
    res = run_experiment_4()
    print("Experiment 4 Complete:")
    print(f"Baseline Evaluations: {res['baseline_evals']}")
    print(f"Final Evaluations:    {res['final_evals']}")
    print(f"Total Improvement:    {res['total_improvement'] * 100:.1f}%")
    print(f"Promotions:           {res['promotions']}")
    print(f"Gate Passed:          {res['gate_passed']}")
