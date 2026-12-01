"""Symbol Sequence Transformation World for Experiment 001.

Implements compositional hidden rule generation, deterministic train/held-out partitions,
and strict query budgeting.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Callable, Iterator
from typing import Any

from genesis.domains.base import Action, DomainAdapter, Handle, Observation, Outcome, Score, TestCase


# Primitive transformations over sequence of symbols
def prim_reverse(seq: list[str]) -> list[str]:
    return list(reversed(seq))


def prim_shift_1(seq: list[str]) -> list[str]:
    if not seq:
        return []
    return seq[1:] + seq[:1]


def prim_shift_2(seq: list[str]) -> list[str]:
    if len(seq) <= 1:
        return seq
    return seq[2:] + seq[:2]


def prim_swap_pairs(seq: list[str]) -> list[str]:
    out = list(seq)
    for i in range(0, len(out) - 1, 2):
        out[i], out[i + 1] = out[i + 1], out[i]
    return out


def prim_repeat_2(seq: list[str]) -> list[str]:
    out: list[str] = []
    for s in seq:
        out.extend([s, s])
    return out


def prim_mirror(seq: list[str]) -> list[str]:
    return seq + list(reversed(seq))


PRIMITIVE_REGISTRY: dict[str, Callable[[list[str]], list[str]]] = {
    "reverse": prim_reverse,
    "shift_1": prim_shift_1,
    "shift_2": prim_shift_2,
    "swap_pairs": prim_swap_pairs,
    "repeat_2": prim_repeat_2,
    "mirror": prim_mirror,
}

DEFAULT_ALPHABET = ["A", "B", "C", "D", "E", "F", "G", "H"]


class SymbolWorldTask:
    """Represents a specific compositional task with hidden primitive sequence."""

    def __init__(
        self,
        task_id: str,
        primitives: list[str],
        seed: int = 42,
        alphabet: list[str] | None = None,
    ) -> None:
        self.task_id = task_id
        self.primitives = primitives
        self.seed = seed
        self.alphabet = alphabet or DEFAULT_ALPHABET

    def apply(self, seq: list[str]) -> list[str]:
        curr = list(seq)
        for prim_name in self.primitives:
            fn = PRIMITIVE_REGISTRY[prim_name]
            curr = fn(curr)
        return curr


class SymbolWorldAdapter(DomainAdapter):
    """Domain adapter providing observations, active experimentation, and held-out tests."""

    def __init__(
        self,
        task: SymbolWorldTask,
        initial_obs_count: int = 5,
        max_experiment_budget: int = 50,
        held_out_count: int = 20,
    ) -> None:
        self.task = task
        self.initial_obs_count = initial_obs_count
        self.max_experiment_budget = max_experiment_budget
        self.held_out_count = held_out_count
        self.experiments_used = 0

        # Deterministic generation of initial and held-out datasets
        rng = random.Random(task.seed)
        all_inputs: set[tuple[str, ...]] = set()

        while len(all_inputs) < initial_obs_count + held_out_count:
            seq_len = rng.randint(3, 5)
            seq = tuple(rng.choices(task.alphabet, k=seq_len))
            all_inputs.add(seq)

        input_list = sorted(all_inputs)
        rng.shuffle(input_list)

        self._train_inputs = input_list[:initial_obs_count]
        self._held_out_inputs = input_list[initial_obs_count:]

        # Integrity hash to prevent tampering or test leakage
        split_manifest = {
            "task_id": task.task_id,
            "train": [list(x) for x in self._train_inputs],
            "held_out": [list(x) for x in self._held_out_inputs],
        }
        raw_bytes = json.dumps(split_manifest, sort_keys=True).encode("utf-8")
        self.integrity_hash = hashlib.sha256(raw_bytes).hexdigest()

    def observe(self) -> list[Observation]:
        """Return the initial small batch of observed training examples."""
        observations: list[Observation] = []
        for inp in self._train_inputs:
            in_list = list(inp)
            out_list = self.task.apply(in_list)
            observations.append(Observation(input_data=in_list, output_data=out_list))
        return observations

    def available_actions(self) -> list[Action]:
        """Propose candidate query sequences that the learner can test."""
        # Candidate pool for active query selection
        rng = random.Random(self.task.seed + 999)
        candidates: list[Action] = []
        for _ in range(15):
            length = rng.randint(3, 5)
            seq = rng.choices(self.task.alphabet, k=length)
            # Ensure it was not in the initial training set
            if tuple(seq) not in self._train_inputs:
                candidates.append(Action(query_input=seq))
        return candidates

    def run_experiment(self, action: Action) -> Outcome:
        """Query the environment on a chosen sequence, consuming budget."""
        if self.experiments_used >= self.max_experiment_budget:
            msg = f"Budget exhausted ({self.experiments_used}/{self.max_experiment_budget})"
            raise RuntimeError(msg)

        self.experiments_used += 1
        query = list(action.query_input)
        result = self.task.apply(query)
        return Outcome(
            query_input=query,
            result_output=result,
            cost=1,
            metadata={"experiments_used": self.experiments_used},
        )

    def evaluate(self, prediction: Any, truth_handle: Handle) -> Score:
        """Evaluate a prediction against ground truth."""
        is_correct = bool(prediction == truth_handle.token)
        return Score(is_correct=is_correct, accuracy=1.0 if is_correct else 0.0)

    def hidden_test(self, split: str = "held_out") -> Iterator[TestCase]:
        """Yield held-out test cases for final unblinded evaluation."""
        for inp in self._held_out_inputs:
            in_list = list(inp)
            expected = self.task.apply(in_list)
            yield TestCase(
                input_data=in_list,
                expected_output=expected,
                split=split,
            )
