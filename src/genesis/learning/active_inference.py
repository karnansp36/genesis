"""Active Inference and Epistemic Curiosity Engine over Discrete Causal Environments."""

from __future__ import annotations

import math
from pydantic import BaseModel, Field


class DiscreteStateBelief(BaseModel):
    """Categorical probability distribution over possible discrete outcomes."""

    counts: dict[str, float] = Field(default_factory=dict)
    prior_pseudo_count: float = 1.0

    def total_count(self) -> float:
        return sum(self.counts.values())

    def probability(self, outcome: str) -> float:
        total = self.total_count()
        if total == 0:
            return 1.0 / max(1, len(self.counts))
        return self.counts.get(outcome, self.prior_pseudo_count) / (
            total + self.prior_pseudo_count * len(self.counts)
        )

    def entropy(self) -> float:
        """Shannon entropy of the predictive distribution: H(O)."""
        total = sum(self.counts.values())
        if total == 0:
            return 1.0
        ent = 0.0
        for cnt in self.counts.values():
            if cnt > 0:
                p = cnt / total
                ent -= p * math.log2(p)
        return ent

    def update(self, outcome: str) -> None:
        self.counts[outcome] = self.counts.get(outcome, 0.0) + 1.0


class CausalAutomatonEnvironment:
    """Discrete causal environment with hidden states and deterministic transition rules."""

    def __init__(self, num_states: int = 6, num_actions: int = 4, seed: int = 42) -> None:
        self.num_states = num_states
        self.num_actions = num_actions
        self.seed = seed
        self.current_state = 0

        # Deterministic hidden transition matrix: (state, action) -> (next_state, observation)
        self.transitions: dict[tuple[int, int], tuple[int, str]] = {}
        self._init_transitions()

    def _init_transitions(self) -> None:
        import random
        rng = random.Random(self.seed)
        obs_symbols = ["alpha", "beta", "gamma", "delta", "epsilon"]
        for s in range(self.num_states):
            for a in range(self.num_actions):
                next_s = (s + a + rng.randint(0, 1)) % self.num_states
                obs = rng.choice(obs_symbols)
                self.transitions[(s, a)] = (next_s, obs)

    def reset(self) -> int:
        self.current_state = 0
        return self.current_state

    def step(self, action: int) -> tuple[int, str]:
        """Execute action, transition state, return (next_state, observation)."""
        if (self.current_state, action) not in self.transitions:
            raise ValueError(f"Invalid transition for state={self.current_state}, action={action}")
        next_s, obs = self.transitions[(self.current_state, action)]
        self.current_state = next_s
        return next_s, obs


class EpistemicActiveInferenceAgent:
    """Active Inference agent choosing actions to maximize Epistemic Information Gain."""

    def __init__(self, num_states: int, num_actions: int) -> None:
        self.num_states = num_states
        self.num_actions = num_actions
        # Model beliefs: for each (s, a), maintain distribution over observed outcomes
        self.beliefs: dict[tuple[int, int], DiscreteStateBelief] = {}
        for s in range(num_states):
            for a in range(num_actions):
                self.beliefs[(s, a)] = DiscreteStateBelief(
                    counts={"alpha": 1.0, "beta": 1.0, "gamma": 1.0, "delta": 1.0, "epsilon": 1.0}
                )
        self.visited_transitions: set[tuple[int, int]] = set()

    def calculate_epistemic_value(self, state: int, action: int) -> float:
        """Calculate Epistemic Information Gain (Expected Free Energy component).

        High epistemic value corresponds to states with high predictive entropy
        or unvisited state-action pairs.
        """
        pair = (state, action)
        if pair not in self.visited_transitions:
            # Unexplored transitions have maximum epistemic value
            return 10.0 + self.beliefs[pair].entropy()
        return self.beliefs[pair].entropy()

    def select_action(self, current_state: int, policy: str = "epistemic") -> int:
        """Select action according to specified policy: epistemic, random, or heuristic."""
        if policy == "random":
            import random
            return random.randint(0, self.num_actions - 1)

        if policy == "heuristic":
            # Fixed cyclic heuristic
            return current_state % self.num_actions

        # Epistemic Active Inference: argmax_a [ Epistemic_Value(s, a) ]
        best_a = 0
        max_info_gain = -1.0
        for a in range(self.num_actions):
            gain = self.calculate_epistemic_value(current_state, a)
            if gain > max_info_gain:
                max_info_gain = gain
                best_a = a
        return best_a

    def observe_and_update(self, state: int, action: int, observation: str) -> None:
        self.visited_transitions.add((state, action))
        self.beliefs[(state, action)].update(observation)

    @property
    def total_discovered_transitions(self) -> int:
        return len(self.visited_transitions)
