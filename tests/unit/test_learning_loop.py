"""Unit tests for the Minimal Learning Loop and hypothesis induction."""

from genesis.core.sandbox import run_sandboxed
from genesis.domains.symbol_world import SymbolWorldAdapter, SymbolWorldTask
from genesis.learning.dsl import Program
from genesis.learning.engine import LearningEngine


def test_program_execution_and_python_code() -> None:
    prog = Program(primitives=["reverse", "shift_1"])
    out = prog.execute(["A", "B", "C"])
    assert out == ["B", "A", "C"]

    # Convert to python code and execute inside sandbox
    py_code = prog.to_python_code(function_name="transform")
    res = run_sandboxed(py_code, "transform", args=(["A", "B", "C"],))
    assert res.success is True
    assert res.output == ["B", "A", "C"]


def test_learning_engine_solves_compositional_task() -> None:
    # Hidden rule: swap_pairs then reverse
    task = SymbolWorldTask(task_id="test_comp", primitives=["swap_pairs", "reverse"], seed=123)
    adapter = SymbolWorldAdapter(
        task=task,
        initial_obs_count=4,
        max_experiment_budget=10,
        held_out_count=15,
    )

    engine = LearningEngine(max_depth=2, use_active_selection=True)
    result = engine.run(adapter, max_experiments=10)

    assert result.success is True
    assert result.best_hypothesis is not None
    assert result.best_hypothesis.program.primitives == ["swap_pairs", "reverse"]

    # Evaluate on held-out test cases
    held_out = list(adapter.hidden_test("held_out"))
    correct = 0
    for tc in held_out:
        if result.best_hypothesis.program.execute(tc.input_data) == tc.expected_output:
            correct += 1

    accuracy = correct / len(held_out)
    assert accuracy == 1.0  # Perfect systematic generalization
