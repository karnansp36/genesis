"""Darwin Gödel Machine (DGM) Self-Evolution Engine for Search Heuristics."""

from __future__ import annotations

import copy
import random
from typing import Any

from pydantic import BaseModel, Field

from genesis.learning.synthesis import ProgramSynthesizer, SynthesisTask


class SearchHeuristicGenome(BaseModel):
    """Evolvable heuristic genome parameterizing program search."""

    complexity_weight: float = 1.0
    error_weight: float = 100.0
    primitive_weights: dict[str, float] = Field(default_factory=dict)
    generation: int = 0
    total_evals_on_benchmark: int = 0
    benchmark_solve_rate: float = 0.0

    def mutate(self, rng: random.Random) -> SearchHeuristicGenome:
        """Create a mutated variant with bounded perturbations."""
        child = copy.deepcopy(self)
        child.generation += 1

        mutation_type = rng.choice(["complexity", "error", "primitive_weights"])
        if mutation_type == "complexity":
            child.complexity_weight = max(0.1, child.complexity_weight + rng.uniform(-0.3, 0.3))
        elif mutation_type == "error":
            child.error_weight = max(10.0, child.error_weight + rng.uniform(-20.0, 20.0))
        elif mutation_type == "primitive_weights":
            if not child.primitive_weights:
                from genesis.domains.symbol_world import PRIMITIVE_REGISTRY
                child.primitive_weights = {p: 1.0 for p in PRIMITIVE_REGISTRY.keys()}
            chosen_p = rng.choice(list(child.primitive_weights.keys()))
            child.primitive_weights[chosen_p] = max(0.1, min(5.0, child.primitive_weights[chosen_p] + rng.uniform(-0.5, 0.5)))

        return child


class DGMEvolutionEngine:
    """Evaluates and evolves search heuristics against a formal benchmark suite."""

    def __init__(
        self,
        benchmark_tasks: list[SynthesisTask],
        seed: int = 42,
        target_improvement: float = 0.15,  # 15% reduction in search steps
    ) -> None:
        self.benchmark_tasks = benchmark_tasks
        self.rng = random.Random(seed)
        self.target_improvement = target_improvement
        self.current_champion = SearchHeuristicGenome()
        self.history: list[dict[str, Any]] = []

    def evaluate_genome(self, genome: SearchHeuristicGenome) -> tuple[float, int]:
        """Run genome against all benchmark tasks.

        Returns (solve_rate, total_evaluations).
        """
        solved = 0
        total_evals = 0

        synthesizer = ProgramSynthesizer(
            complexity_weight=genome.complexity_weight,
            error_weight=genome.error_weight,
            primitive_weights=genome.primitive_weights if genome.primitive_weights else None,
        )

        for task in self.benchmark_tasks:
            prog, evals = synthesizer.synthesize(task, max_evaluations=1500)
            total_evals += evals
            if prog is not None:
                # Check generalization on test examples
                if task.test_examples:
                    if prog.evaluate_on(task.test_examples) == 1.0:
                        solved += 1
                else:
                    solved += 1

        solve_rate = solved / len(self.benchmark_tasks) if self.benchmark_tasks else 0.0
        genome.benchmark_solve_rate = solve_rate
        genome.total_evals_on_benchmark = total_evals
        return solve_rate, total_evals

    def run_evolution_cycle(self, generations: int = 15) -> dict[str, Any]:
        """Execute evolutionary loop, promoting candidates that satisfy regression & efficiency gates."""
        # Baseline champion evaluation
        base_rate, base_evals = self.evaluate_genome(self.current_champion)

        promotions = 0
        best_evals = base_evals

        for gen in range(1, generations + 1):
            mutant = self.current_champion.mutate(self.rng)
            mutant_rate, mutant_evals = self.evaluate_genome(mutant)

            # Strict Falsification Gate:
            # 1. Zero regression on solve rate (must solve >= base_rate, ideal 1.0)
            # 2. Reduction in evaluations
            if mutant_rate >= base_rate and mutant_evals < best_evals:
                improvement = (best_evals - mutant_evals) / best_evals
                self.current_champion = mutant
                best_evals = mutant_evals
                promotions += 1
                self.history.append(
                    {
                        "generation": gen,
                        "promoted": True,
                        "improvement": improvement,
                        "total_evals": mutant_evals,
                        "solve_rate": mutant_rate,
                    }
                )
            else:
                self.history.append(
                    {
                        "generation": gen,
                        "promoted": False,
                        "total_evals": mutant_evals,
                        "solve_rate": mutant_rate,
                    }
                )

        total_improvement = (base_evals - best_evals) / base_evals if base_evals > 0 else 0.0
        gate_passed = total_improvement >= self.target_improvement and self.current_champion.benchmark_solve_rate >= base_rate

        return {
            "baseline_evals": base_evals,
            "final_evals": best_evals,
            "total_improvement": total_improvement,
            "promotions": promotions,
            "gate_passed": gate_passed,
            "champion_genome": self.current_champion.model_dump(),
        }
