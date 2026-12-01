"""Experiment 1: Epistemic Active Inference vs. Random/Heuristic Exploration.

Hypothesis: An exploration agent driven by Epistemic Information Gain discovers complete
state transitions in an unknown discrete causal environment in >= 30% fewer queries
than random or heuristic exploration.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from genesis.learning.active_inference import (
    CausalAutomatonEnvironment,
    EpistemicActiveInferenceAgent,
)


def run_exploration_trial(
    policy: str,
    num_states: int = 6,
    num_actions: int = 4,
    seed: int = 42,
    max_steps: int = 500,
) -> dict[str, Any]:
    """Execute a single exploration run under the given policy."""
    env = CausalAutomatonEnvironment(num_states=num_states, num_actions=num_actions, seed=seed)
    agent = EpistemicActiveInferenceAgent(num_states=num_states, num_actions=num_actions)
    total_possible_transitions = num_states * num_actions

    state = env.reset()
    steps_taken = 0

    while steps_taken < max_steps and agent.total_discovered_transitions < total_possible_transitions:
        action = agent.select_action(state, policy=policy)
        next_s, obs = env.step(action)
        agent.observe_and_update(state, action, obs)
        state = next_s
        steps_taken += 1

    discovered = agent.total_discovered_transitions
    completed = discovered == total_possible_transitions

    return {
        "policy": policy,
        "seed": seed,
        "steps_taken": steps_taken,
        "discovered_transitions": discovered,
        "total_transitions": total_possible_transitions,
        "fully_discovered": completed,
    }


def run_experiment_1(
    seeds: list[int] | None = None,
    output_path: str = "experiments/exp001_active_inference/results.json",
) -> dict[str, Any]:
    """Run full benchmark across seeds comparing Epistemic, Heuristic, and Random policies."""
    if seeds is None:
        seeds = [42, 101, 2024, 999, 1337]

    results: list[dict[str, Any]] = []

    for seed in seeds:
        # 1. Epistemic Active Inference
        epistemic = run_exploration_trial("epistemic", seed=seed)
        results.append(epistemic)

        # 2. Heuristic policy
        heuristic = run_exploration_trial("heuristic", seed=seed)
        results.append(heuristic)

        # 3. Random exploration
        random_pol = run_exploration_trial("random", seed=seed)
        results.append(random_pol)

    epistemic_runs = [r for r in results if r["policy"] == "epistemic"]
    heuristic_runs = [r for r in results if r["policy"] == "heuristic"]
    random_runs = [r for r in results if r["policy"] == "random"]

    avg_epistemic_steps = sum(r["steps_taken"] for r in epistemic_runs) / len(epistemic_runs)
    avg_heuristic_steps = sum(r["steps_taken"] for r in heuristic_runs) / len(heuristic_runs)
    avg_random_steps = sum(r["steps_taken"] for r in random_runs) / len(random_runs)

    # Reduction vs Random baseline
    reduction_vs_random = (avg_random_steps - avg_epistemic_steps) / avg_random_steps
    reduction_vs_heuristic = (avg_heuristic_steps - avg_epistemic_steps) / avg_heuristic_steps

    # Falsification gate: at least 30% reduction over baseline
    passed_gate = reduction_vs_random >= 0.30

    summary = {
        "avg_epistemic_steps": avg_epistemic_steps,
        "avg_heuristic_steps": avg_heuristic_steps,
        "avg_random_steps": avg_random_steps,
        "reduction_vs_random": reduction_vs_random,
        "reduction_vs_heuristic": reduction_vs_heuristic,
        "falsification_gate_passed": passed_gate,
        "runs": results,
    }

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    res = run_experiment_1()
    print("Experiment 1 Complete:")
    print(f"Epistemic Steps: {res['avg_epistemic_steps']:.1f}")
    print(f"Random Steps:    {res['avg_random_steps']:.1f}")
    print(f"Reduction:       {res['reduction_vs_random'] * 100:.1f}%")
    print(f"Gate Passed:     {res['falsification_gate_passed']}")
