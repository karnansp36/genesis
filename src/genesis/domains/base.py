"""Universal domain interface specification for AURA domain adapters."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field


class Observation(BaseModel):
    """An observed input/output example from the environment."""

    input_data: Any
    output_data: Any
    metadata: dict[str, Any] = Field(default_factory=dict)


class Action(BaseModel):
    """An action or experimental query sent to the environment."""

    query_input: Any
    metadata: dict[str, Any] = Field(default_factory=dict)


class Outcome(BaseModel):
    """The observed result of an action/experiment."""

    query_input: Any
    result_output: Any
    cost: int = 1
    metadata: dict[str, Any] = Field(default_factory=dict)


class TestCase(BaseModel):
    """A held-out evaluation test instance."""

    input_data: Any
    expected_output: Any
    split: str = "held_out"


class Score(BaseModel):
    """Evaluation score for a prediction."""

    is_correct: bool
    accuracy: float
    detail: dict[str, Any] = Field(default_factory=dict)


class Handle(BaseModel):
    """Opaque handle for evaluator ground-truth resolution."""

    task_id: str
    token: str


@runtime_checkable
class DomainAdapter(Protocol):
    """Universal contract that every environment must implement."""

    def observe(self) -> list[Observation]:
        """Return the initial small batch of observed training examples."""
        ...

    def available_actions(self) -> list[Action]:
        """Return candidate experimental queries available to the learner."""
        ...

    def run_experiment(self, action: Action) -> Outcome:
        """Execute an experimental query against the environment, consuming budget."""
        ...

    def evaluate(self, prediction: Any, truth_handle: Handle) -> Score:
        """Evaluate a prediction against the ground truth (evaluator only)."""
        ...

    def hidden_test(self, split: str = "held_out") -> Iterator[TestCase]:
        """Yield hidden test cases for unblinded evaluation."""
        ...
