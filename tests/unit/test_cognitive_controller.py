"""Unit tests for Unified Cognitive Controller and 9-stage Core Learning Cycle."""

import pytest
import shutil
from pathlib import Path

from genesis.core.cognitive_controller import (
    CognitiveController,
    CognitivePhase,
)
from genesis.memory.unified_coordinator import UnifiedMemoryCoordinator


@pytest.fixture
def temp_cognitive_controller(tmp_path: Path):
    mem_dir = tmp_path / "memory"
    mem = UnifiedMemoryCoordinator(persistence_dir=mem_dir)
    ctrl_dir = tmp_path / "ctrl"
    controller = CognitiveController(memory=mem, persistence_dir=ctrl_dir)
    yield controller
    shutil.rmtree(tmp_path, ignore_errors=True)


def test_cognitive_phase_enum():
    phases = list(CognitivePhase)
    assert len(phases) == 9
    assert CognitivePhase.OBSERVE == "OBSERVE"
    assert CognitivePhase.IMPROVE == "IMPROVE"


def test_perception_engine(temp_cognitive_controller):
    ctrl = temp_cognitive_controller
    engine = ctrl.perception
    obs = engine.process("Vector embeddings project tokens into continuous semantic spaces.")
    assert obs.observation_id.startswith("obs_")
    assert obs.metadata["word_count"] > 5
    assert not obs.metadata["has_code"]


def test_curiosity_and_goal_generation(temp_cognitive_controller):
    ctrl = temp_cognitive_controller
    gaps = ctrl.curiosity.detect_knowledge_gaps("Mathematics")
    assert len(gaps) >= 1
    goal = ctrl.goals.formulate_goal(domain="Mathematics")
    assert "target_concept" in goal
    assert goal["expected_information_gain"] > 0


def test_hypothesis_manager_competing_pairs(temp_cognitive_controller):
    mgr = temp_cognitive_controller.hypotheses
    hyps = mgr.form_competing_hypotheses("Bayesian Optimization", "Active search over objective functions")
    assert len(hyps) == 2
    assert hyps[0].hypothesis_id.endswith("_A")
    assert hyps[1].hypothesis_id.endswith("_B")

    updated = mgr.update_beliefs("Bayesian Optimization", "Empirical confirmation", favors_hypothesis_index=0)
    assert updated[0].status == "confirmed"
    assert updated[0].posterior_probability > 0.80
    assert updated[1].status == "refuted"


def test_decision_engine(temp_cognitive_controller):
    dec = temp_cognitive_controller.decisions
    goal = {"target_concept": "Linear Algebra"}
    action1 = dec.decide_action(goal, [])
    assert action1 == "FORMULATE_HYPOTHESIS"


def test_full_9_stage_learning_cycle(temp_cognitive_controller):
    ctrl = temp_cognitive_controller
    result = ctrl.execute_learning_cycle(
        target_concept="Backpropagation",
        domain="Machine Learning",
        source_evidence="Backpropagation computes gradients using the chain rule across network layers.",
    )
    assert result["status"] == "COMPLETED"
    assert result["concept"] == "Backpropagation"
    assert result["confidence"] > 0.80
    assert result["applied_success"] is True
    assert len(result["cycle_logs"]) >= 9
    assert ctrl.state.completed_cycles_count == 1
