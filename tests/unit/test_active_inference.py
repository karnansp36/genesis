"""Unit tests for Active Inference exploration engine."""

from genesis.learning.active_inference import (
    CausalAutomatonEnvironment,
    EpistemicActiveInferenceAgent,
)


def test_epistemic_agent_exploration():
    env = CausalAutomatonEnvironment(num_states=4, num_actions=2, seed=123)
    agent = EpistemicActiveInferenceAgent(num_states=4, num_actions=2)

    state = env.reset()
    for _ in range(10):
        action = agent.select_action(state, policy="epistemic")
        next_s, obs = env.step(action)
        agent.observe_and_update(state, action, obs)
        state = next_s

    assert agent.total_discovered_transitions > 0
