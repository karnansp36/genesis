"""Predictive Conceptual World Model for Genesis (Section 5.2 & Priority 4).

Models environmental and conceptual dynamics:
- Causal transitions: (state, action/intervention) -> predicted_next_state.
- Empirical outcome tracking & surprise/prediction error calculation.
- Counterfactual inference: 'What would happen if action X was taken instead?'
- Causal chain discovery: finding transitive explanations from causes to effects.
- Dynamic uncertainty calibration based on empirical prediction accuracy.
"""

from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path
import time
from typing import Any

from pydantic import BaseModel, Field


class CausalEdge(BaseModel):
    """A directed causal relation connecting cause to effect."""

    cause: str
    effect: str
    weight: float = 1.0
    context: str = "general"
    observation_count: int = 1
    last_observed: float = Field(default_factory=time.time)


class TransitionBelief(BaseModel):
    """Predictive probability distribution over subsequent states given (state, action)."""

    state: str
    action: str
    outcomes: dict[str, int] = Field(default_factory=dict)
    total_trials: int = 0

    def record_outcome(self, outcome: str) -> None:
        self.outcomes[outcome] = self.outcomes.get(outcome, 0) + 1
        self.total_trials += 1

    def predict(self) -> tuple[str, float]:
        """Return the most probable next state and its calibrated likelihood."""
        if not self.outcomes or self.total_trials == 0:
            return ("unknown", 0.0)
        best_state, count = max(self.outcomes.items(), key=lambda kv: kv[1])
        likelihood = count / self.total_trials
        return (best_state, likelihood)

    def entropy(self) -> float:
        """Shannon entropy representing uncertainty over next states."""
        if self.total_trials == 0:
            return 1.0
        ent = 0.0
        for cnt in self.outcomes.values():
            if cnt > 0:
                p = cnt / self.total_trials
                ent -= p * math.log2(p)
        return ent


class PredictiveWorldModel:
    """Dynamic conceptual world model tracking transitions, causality, and counterfactuals."""

    def __init__(self, persistence_path: Path | str | None = None) -> None:
        self.persistence_path = Path(persistence_path) if persistence_path else None
        self.transitions: dict[tuple[str, str], TransitionBelief] = {}
        self.causal_graph: dict[str, list[CausalEdge]] = defaultdict(list)
        self.total_predictions: int = 0
        self.total_surprises: int = 0  # times prediction differed from reality
        self.cumulative_prediction_error: float = 0.0

    def register_transition(
        self,
        current_state: str,
        action: str,
        observed_next_state: str,
        causal_context: str = "general",
    ) -> float:
        """Record an observed state transition and update surprise/prediction error.

        Returns the instant surprise / cross-entropy error for this transition.
        """
        key = (current_state.lower().strip(), action.lower().strip())
        next_s = observed_next_state.lower().strip()

        if key not in self.transitions:
            self.transitions[key] = TransitionBelief(state=key[0], action=key[1])

        belief = self.transitions[key]
        pred_state, likelihood = belief.predict()

        # Compute surprise before updating counts: -log2(p(outcome))
        prior_p = belief.outcomes.get(next_s, 0.5) / max(1, belief.total_trials + 1)
        prior_p = max(0.01, min(0.99, prior_p))
        surprise = -math.log2(prior_p)

        self.total_predictions += 1
        if pred_state != "unknown" and pred_state != next_s:
            self.total_surprises += 1
        self.cumulative_prediction_error += surprise

        # Update belief
        belief.record_outcome(next_s)

        # Update causal edge
        self.add_causal_relation(
            cause=f"{key[0]}+{key[1]}",
            effect=next_s,
            context=causal_context,
        )

        return surprise

    def predict_outcome(self, current_state: str, action: str) -> tuple[str, float]:
        """Predict the next state given a state and intervention."""
        key = (current_state.lower().strip(), action.lower().strip())
        if key not in self.transitions:
            return ("unknown_state", 0.0)
        return self.transitions[key].predict()

    def add_causal_relation(
        self,
        cause: str,
        effect: str,
        weight: float = 1.0,
        context: str = "general",
    ) -> None:
        """Add or reinforce a directed causal dependency."""
        c = cause.lower().strip()
        e = effect.lower().strip()

        # Check existing edge
        for edge in self.causal_graph[c]:
            if edge.effect == e and edge.context == context:
                edge.observation_count += 1
                edge.weight = min(1.0, edge.weight + 0.1)
                edge.last_observed = time.time()
                return

        new_edge = CausalEdge(cause=c, effect=e, weight=weight, context=context)
        self.causal_graph[c].append(new_edge)

    def counterfactual_query(
        self,
        actual_state: str,
        actual_action: str,
        counterfactual_action: str,
    ) -> dict[str, Any]:
        """Infer what would have occurred under an alternative intervention."""
        actual_pred, actual_conf = self.predict_outcome(actual_state, actual_action)
        cf_pred, cf_conf = self.predict_outcome(actual_state, counterfactual_action)

        differs = actual_pred != cf_pred
        return {
            "initial_state": actual_state,
            "actual_action": actual_action,
            "actual_predicted_outcome": actual_pred,
            "actual_confidence": actual_conf,
            "counterfactual_action": counterfactual_action,
            "counterfactual_outcome": cf_pred,
            "counterfactual_confidence": cf_conf,
            "diverges": differs,
        }

    def trace_causal_chain(self, start_cause: str, target_effect: str, max_depth: int = 5) -> list[str]:
        """Breadth-first search for a causal path from cause to effect."""
        start = start_cause.lower().strip()
        target = target_effect.lower().strip()

        queue: list[tuple[str, list[str]]] = [(start, [start])]
        visited: set[str] = {start}

        while queue:
            curr, path = queue.pop(0)
            if curr == target:
                return path

            if len(path) >= max_depth:
                continue

            for edge in self.causal_graph.get(curr, []):
                nxt = edge.effect
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append((nxt, path + [nxt]))

        return []

    def get_average_prediction_error(self) -> float:
        """Return mean surprise per prediction."""
        if self.total_predictions == 0:
            return 0.0
        return self.cumulative_prediction_error / self.total_predictions

    def save_state(self) -> None:
        if not self.persistence_path:
            return
        self.persistence_path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "total_predictions": self.total_predictions,
            "total_surprises": self.total_surprises,
            "cumulative_prediction_error": self.cumulative_prediction_error,
            "transitions": [
                {
                    "state": b.state,
                    "action": b.action,
                    "outcomes": b.outcomes,
                    "total_trials": b.total_trials,
                }
                for b in self.transitions.values()
            ],
            "causal_edges": [
                edge.model_dump()
                for edges in self.causal_graph.values()
                for edge in edges
            ],
        }
        with open(self.persistence_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)


global_world_model = PredictiveWorldModel(persistence_path="data/genesis_memory/world_model.json")
