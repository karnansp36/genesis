"""Unit tests for the SymbolWorld environment and primitives."""

import pytest

from genesis.domains.base import Action
from genesis.domains.symbol_world import (
    SymbolWorldAdapter,
    SymbolWorldTask,
    prim_mirror,
    prim_repeat_2,
    prim_reverse,
    prim_shift_1,
    prim_shift_2,
    prim_swap_pairs,
)


def test_primitives() -> None:
    seq = ["A", "B", "C", "D"]

    assert prim_reverse(seq) == ["D", "C", "B", "A"]
    assert prim_shift_1(seq) == ["B", "C", "D", "A"]
    assert prim_shift_2(seq) == ["C", "D", "A", "B"]
    assert prim_swap_pairs(seq) == ["B", "A", "D", "C"]
    assert prim_repeat_2(["A", "B"]) == ["A", "A", "B", "B"]
    assert prim_mirror(["A", "B"]) == ["A", "B", "B", "A"]


def test_symbol_world_adapter_workflow() -> None:
    task = SymbolWorldTask(task_id="t1", primitives=["reverse", "shift_1"], seed=42)
    adapter = SymbolWorldAdapter(
        task=task, initial_obs_count=3, max_experiment_budget=5, held_out_count=10
    )

    # Initial observations
    obs = adapter.observe()
    assert len(obs) == 3
    for o in obs:
        expected = prim_shift_1(prim_reverse(o.input_data))
        assert o.output_data == expected

    # Run experiments within budget
    outcome = adapter.run_experiment(Action(query_input=["A", "C", "B"]))
    assert outcome.result_output == ["C", "A", "B"]
    assert adapter.experiments_used == 1

    # Held out tests
    tests = list(adapter.hidden_test("held_out"))
    assert len(tests) == 10

    # Budget exhaustion check
    for _ in range(4):
        adapter.run_experiment(Action(query_input=["A", "B"]))

    with pytest.raises(RuntimeError, match="Budget exhausted"):
        adapter.run_experiment(Action(query_input=["A", "B"]))
