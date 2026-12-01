"""Minimal Learning Loop: Pattern discovery, hypothesis induction, and active experimentation."""

from __future__ import annotations

import itertools
from typing import Any

from pydantic import BaseModel, Field

from genesis.domains.base import Action, DomainAdapter
from genesis.domains.symbol_world import PRIMITIVE_REGISTRY
from genesis.learning.dsl import Hypothesis, Program


class LearningResult(BaseModel):
    """Outcome report from the learning engine."""

    success: bool
    best_hypothesis: Hypothesis | None
    experiments_used: int
    total_candidates_evaluated: int
    history: list[dict[str, Any]] = Field(default_factory=list)


class LearningEngine:
    """Autonomous learner driving the Minimal Learning Loop."""

    def __init__(
        self,
        max_depth: int = 3,
        use_active_selection: bool = True,
        confidence_threshold: float = 0.95,
    ) -> None:
        self.max_depth = max_depth
        self.use_active_selection = use_active_selection
        self.confidence_threshold = confidence_threshold

    def generate_candidate_programs(self) -> list[Program]:
        """Systematically enumerate candidate programs up to max_depth."""
        primitives = list(PRIMITIVE_REGISTRY.keys())
        candidates: list[Program] = []

        # Depth 1 to max_depth
        for depth in range(1, self.max_depth + 1):
            for combo in itertools.product(primitives, repeat=depth):
                candidates.append(Program(primitives=list(combo)))

        return candidates

    def run(self, adapter: DomainAdapter, max_experiments: int = 25) -> LearningResult:
        """Execute the minimal learning loop on the given domain adapter."""
        # Step 1: Initial observations
        initial_obs = adapter.observe()
        observed_pairs = [(list(o.input_data), list(o.output_data)) for o in initial_obs]

        # Step 2: Generate and filter candidate hypotheses
        all_candidates = self.generate_candidate_programs()
        surviving_candidates: list[Program] = []

        for prog in all_candidates:
            if prog.evaluate_on(observed_pairs) == 1.0:
                surviving_candidates.append(prog)

        history: list[dict[str, Any]] = [
            {
                "step": 0,
                "type": "initial_filter",
                "observations": len(observed_pairs),
                "surviving_hypotheses": len(surviving_candidates),
            }
        ]

        experiments_used = 0

        # Step 3: Active learning loop
        while experiments_used < max_experiments and len(surviving_candidates) > 1:
            available_actions = adapter.available_actions()
            if not available_actions:
                break

            # Choose experiment: Active Disagreement vs. Passive Random
            chosen_action: Action
            if self.use_active_selection and len(surviving_candidates) > 1:
                chosen_action = self._select_max_disagreement_action(
                    available_actions, surviving_candidates
                )
            else:
                chosen_action = available_actions[0]

            # Run experiment
            outcome = adapter.run_experiment(chosen_action)
            experiments_used += 1

            new_pair = (list(outcome.query_input), list(outcome.result_output))
            observed_pairs.append(new_pair)

            # Refute and filter hypotheses
            surviving_candidates = [
                prog for prog in surviving_candidates if prog.evaluate_on([new_pair]) == 1.0
            ]

            history.append(
                {
                    "step": experiments_used,
                    "type": "experiment",
                    "query": outcome.query_input,
                    "surviving_hypotheses": len(surviving_candidates),
                }
            )

        # Step 4: Final Selection
        if surviving_candidates:
            # Pick simplest program (Minimum Description Length)
            best_prog = min(surviving_candidates, key=lambda p: p.complexity)
            best_hyp = Hypothesis(
                program=best_prog,
                confidence=1.0 if len(surviving_candidates) == 1 else 0.8,
                evidence_count=len(observed_pairs),
                status="verified" if len(surviving_candidates) == 1 else "supported",
            )
            return LearningResult(
                success=True,
                best_hypothesis=best_hyp,
                experiments_used=experiments_used,
                total_candidates_evaluated=len(all_candidates),
                history=history,
            )

        return LearningResult(
            success=False,
            best_hypothesis=None,
            experiments_used=experiments_used,
            total_candidates_evaluated=len(all_candidates),
            history=history,
        )

    def _select_max_disagreement_action(
        self, actions: list[Action], candidates: list[Program]
    ) -> Action:
        """Select action where candidate hypotheses disagree the most."""
        best_action = actions[0]
        max_unique_outputs = -1

        for act in actions:
            query = list(act.query_input)
            distinct_outputs: set[tuple[str, ...]] = set()

            for prog in candidates[:15]:  # Evaluate top candidate sample for speed
                try:
                    res = prog.execute(query)
                    distinct_outputs.add(tuple(res))
                except Exception:
                    pass

            if len(distinct_outputs) > max_unique_outputs:
                max_unique_outputs = len(distinct_outputs)
                best_action = act

        return best_action
