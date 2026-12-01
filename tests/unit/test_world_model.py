"""Unit tests for Predictive World Model (Section 5.2)."""

import pytest
from genesis.learning.world_model import PredictiveWorldModel


@pytest.fixture
def world_model(tmp_path):
    p = tmp_path / "test_world_model.json"
    return PredictiveWorldModel(persistence_path=p)


def test_transition_learning_and_prediction(world_model):
    wm = world_model
    # Train deterministic transition: (idle, press_start) -> running
    for _ in range(5):
        wm.register_transition("idle", "press_start", "running")

    pred, conf = wm.predict_outcome("idle", "press_start")
    assert pred == "running"
    assert conf == 1.0


def test_surprise_and_prediction_error(world_model):
    wm = world_model
    # Baseline
    wm.register_transition("room", "flip_switch", "light_on")
    wm.register_transition("room", "flip_switch", "light_on")

    # Introduce unexpected surprise
    surprise = wm.register_transition("room", "flip_switch", "blackout")
    assert surprise > 0.0
    assert wm.total_surprises >= 1


def test_counterfactual_query(world_model):
    wm = world_model
    for _ in range(3):
        wm.register_transition("junction", "turn_left", "highway")
        wm.register_transition("junction", "turn_right", "city_center")

    cf = wm.counterfactual_query("junction", "turn_left", "turn_right")
    assert cf["diverges"] is True
    assert cf["actual_predicted_outcome"] == "highway"
    assert cf["counterfactual_outcome"] == "city_center"


def test_causal_chain_tracing(world_model):
    wm = world_model
    wm.add_causal_relation("spark", "flame")
    wm.add_causal_relation("flame", "smoke")
    wm.add_causal_relation("smoke", "alarm")

    chain = wm.trace_causal_chain("spark", "alarm")
    assert chain == ["spark", "flame", "smoke", "alarm"]
