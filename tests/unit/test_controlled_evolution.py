"""Unit tests for Controlled Self-Evolution Protocol (Priority 6 & Section 5.3)."""

import pytest
from genesis.core.controlled_evolution import (
    ControlledSelfEvolutionEngine,
    EvolutionStage,
)
from genesis.memory.unified_coordinator import UnifiedMemoryCoordinator


@pytest.fixture
def evolution_engine(tmp_path):
    mem = UnifiedMemoryCoordinator(persistence_dir=tmp_path / "memory")
    audit_file = tmp_path / "evolution_audit.json"
    return ControlledSelfEvolutionEngine(memory=mem, persistence_path=audit_file)


def test_successful_controlled_evolution_promotion(evolution_engine):
    engine = evolution_engine

    baseline = "def solve(x):\n    return x + 1\n"
    # Candidate optimizes performance
    candidate = "def solve(x):\n    return (x * 2) // 2 + 1\n"
    unit_tests = "assert solve(5) == 6\nassert solve(0) == 1\n"
    regression_tests = "assert solve(-1) == 0\n"

    def benchmark_eval(code: str) -> float:
        if "(x * 2)" in code:
            return 0.95  # Candidate performs better
        return 0.80

    result = engine.execute_controlled_evolution_cycle(
        target_component="arithmetic_solver",
        baseline_code=baseline,
        candidate_code=candidate,
        unit_test_code=unit_tests,
        benchmark_evaluator=benchmark_eval,
        regression_test_code=regression_tests,
        min_improvement_threshold=0.05,
    )

    assert result.decision == "PROMOTED"
    assert len(result.stages_completed) == 10
    assert result.stages_completed[0] == EvolutionStage.STEP_1_DETECT_WEAKNESS
    assert result.stages_completed[-1] == EvolutionStage.STEP_10_RECORD_ROLLBACK
    assert result.unit_tests_passed is True
    assert result.regression_detected is False
    assert result.rollback_available is True

    # Test rollback functionality
    rolled_back_code = engine.rollback("arithmetic_solver")
    assert rolled_back_code == baseline


def test_evolution_rejected_on_unit_test_failure(evolution_engine):
    engine = evolution_engine
    baseline = "def solve(x): return x\n"
    candidate = "def solve(x): return x - 99\n"  # Buggy candidate
    unit_tests = "assert solve(10) == 10\n"

    result = engine.execute_controlled_evolution_cycle(
        target_component="buggy_component",
        baseline_code=baseline,
        candidate_code=candidate,
        unit_test_code=unit_tests,
        benchmark_evaluator=lambda c: 0.9,
    )

    assert result.decision == "REJECTED"
    assert result.unit_tests_passed is False


def test_evolution_rejected_on_regression(evolution_engine):
    engine = evolution_engine
    baseline = "def process(x): return x if x > 0 else 0\n"
    candidate = "def process(x): return x\n"  # Fails for negative inputs
    unit_tests = "assert process(5) == 5\n"
    regression_tests = "assert process(-5) == 0\n"

    result = engine.execute_controlled_evolution_cycle(
        target_component="relu_processor",
        baseline_code=baseline,
        candidate_code=candidate,
        unit_test_code=unit_tests,
        benchmark_evaluator=lambda c: 0.99,
        regression_test_code=regression_tests,
    )

    assert result.decision == "REJECTED"
    assert result.regression_detected is True


def test_dynamic_installation_and_durable_registry_recovery(tmp_path):
    mem = UnifiedMemoryCoordinator(persistence_dir=tmp_path / "memory")
    audit_file = tmp_path / "evolution_audit.json"
    engine = ControlledSelfEvolutionEngine(memory=mem, persistence_path=audit_file)

    baseline = "def multiply(a, b):\n    return a * b\n"
    candidate = "def multiply(a, b):\n    # Optimized bit shift or direct op\n    return (a * b) + 0\n"
    unit_tests = "assert multiply(3, 4) == 12\n"

    result = engine.execute_controlled_evolution_cycle(
        target_component="multiplier",
        baseline_code=baseline,
        candidate_code=candidate,
        unit_test_code=unit_tests,
        benchmark_evaluator=lambda c: 0.95 if "+ 0" in c else 0.80,
        min_improvement_threshold=0.05,
    )
    assert result.decision == "PROMOTED"
    assert engine.is_promoted("multiplier") is True

    # Test dynamic execution of promoted component
    multiplier_fn = engine.get_active_executable("multiplier")
    assert callable(multiplier_fn)
    assert multiplier_fn(5, 6) == 30

    # Verify durable persistence across a cold engine restart
    new_engine = ControlledSelfEvolutionEngine(memory=mem, persistence_path=audit_file)
    assert new_engine.is_promoted("multiplier") is True
    reloaded_fn = new_engine.get_active_executable("multiplier")
    assert callable(reloaded_fn)
    assert reloaded_fn(7, 8) == 56

    # Test rollback dynamically updates active executable and durable registry
    new_engine.rollback("multiplier")
    assert new_engine.is_promoted("multiplier") is True  # reverted to baseline code
    assert new_engine.get_active_code("multiplier") == baseline

