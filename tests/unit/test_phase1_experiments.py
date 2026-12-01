"""Integration tests verifying all Phase 1 Minimal Falsification Experiments execute and evaluate gates."""

from experiments.exp001_active_inference.runner import run_experiment_1
from experiments.exp002_dual_memory.runner import run_experiment_2
from experiments.exp003_synthesis.runner import run_experiment_3
from experiments.exp004_dgm.runner import run_experiment_4


def test_experiment_1_active_inference(tmp_path):
    out = tmp_path / "exp1_res.json"
    res = run_experiment_1(seeds=[42, 101], output_path=str(out))
    assert "falsification_gate_passed" in res
    assert res["reduction_vs_random"] > 0


def test_experiment_2_dual_memory(tmp_path):
    out = tmp_path / "exp2_res.json"
    res = run_experiment_2(output_path=str(out))
    assert res["falsification_gate_passed"] is True
    assert res["dual_memory_task1_retention"] == 1.0


def test_experiment_3_program_synthesis(tmp_path):
    out = tmp_path / "exp3_res.json"
    res = run_experiment_3(output_path=str(out))
    assert res["falsification_gate_passed"] is True
    assert res["avg_synthesized_ood_accuracy"] == 1.0


def test_experiment_4_dgm_evolution(tmp_path):
    out = tmp_path / "exp4_res.json"
    res = run_experiment_4(generations=10, seed=42, output_path=str(out))
    assert "total_improvement" in res
    assert res["final_evals"] <= res["baseline_evals"]
