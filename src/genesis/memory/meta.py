"""Meta-Memory: Epistemic uncertainty, calibration, and knowledge gaps."""

from __future__ import annotations

from typing import Any
from pydantic import BaseModel


class CalibrationRecord(BaseModel):
    task_id: str
    stated_confidence: float
    actual_success: bool
    brier_loss: float


class MetaMemory:
    """Tracks calibration, prediction error history, and identified knowledge gaps."""

    def __init__(self) -> None:
        self.calibration_history: list[CalibrationRecord] = []
        self.prediction_errors: list[float] = []
        self.knowledge_gaps: list[dict[str, Any]] = []

    def record_prediction(self, task_id: str, stated_confidence: float, actual_success: bool) -> None:
        actual_val = 1.0 if actual_success else 0.0
        brier = (stated_confidence - actual_val) ** 2
        record = CalibrationRecord(
            task_id=task_id,
            stated_confidence=stated_confidence,
            actual_success=actual_success,
            brier_loss=brier,
        )
        self.calibration_history.append(record)

    def record_prediction_error(self, error_magnitude: float) -> None:
        self.prediction_errors.append(error_magnitude)

    def register_knowledge_gap(self, domain: str, description: str, priority: float = 1.0) -> None:
        self.knowledge_gaps.append(
            {"domain": domain, "description": description, "priority": priority, "resolved": False}
        )

    @property
    def mean_brier_score(self) -> float:
        if not self.calibration_history:
            return 0.0
        return sum(r.brier_loss for r in self.calibration_history) / len(self.calibration_history)

    @property
    def recent_mean_prediction_error(self) -> float:
        if not self.prediction_errors:
            return 0.0
        window = self.prediction_errors[-20:]
        return sum(window) / len(window)
