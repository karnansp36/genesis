"""Unit tests for Darwin Gödel Machine self-evolution engine."""

from genesis.core.evolution import DGMEvolutionEngine, SearchHeuristicGenome
from genesis.learning.synthesis import SynthesisTask


def test_dgm_mutation_and_evaluation():
    genome = SearchHeuristicGenome()
    task = SynthesisTask(
        name="simple_shift",
        train_examples=[(["A", "B", "C"], ["B", "C", "A"])],
    )
    engine = DGMEvolutionEngine(benchmark_tasks=[task], seed=42)
    rate, evals = engine.evaluate_genome(genome)

    assert rate == 1.0
    assert evals > 0


def test_dgm_evolution_cycle():
    task = SynthesisTask(
        name="simple_shift",
        train_examples=[(["A", "B", "C"], ["B", "C", "A"])],
    )
    engine = DGMEvolutionEngine(benchmark_tasks=[task], seed=42, target_improvement=0.05)
    res = engine.run_evolution_cycle(generations=5)

    assert "total_improvement" in res
    assert "champion_genome" in res
