"""Project Genesis // Cognitive AI
Module 13: Adaptive Self-Learning and Evaluation Engine

Responsibility:
Captures conversational feedback, logs evaluation metrics, computes Brier calibration
scores for intent confidence, adapts per-intent confidence calibration from past
outcomes, detects recurring failure modes, drafts improvement proposals, and
optionally persists learned calibration state across restarts.
"""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional


class LearningEvaluationEngine:
    def __init__(self, persistence_path: Optional[str | Path] = None) -> None:
        self.persistence_path: Optional[Path] = Path(persistence_path) if persistence_path else None
        self.evaluations: List[Dict[str, Any]] = []
        self.failure_events: List[Dict[str, Any]] = []
        self.proposals: List[Dict[str, Any]] = []
        self.intent_stats: Dict[str, Dict[str, float]] = {}
        self.learned_lessons: List[Dict[str, Any]] = []
        if self.persistence_path and self.persistence_path.exists():
            self.load_state()

    def calibrate_confidence(self, intent_id: str, raw_confidence: float) -> float:
        """Adjust raw intent confidence using historical per-intent calibration bias."""
        stats = self.intent_stats.get(intent_id)
        if not stats or stats.get("total", 0) < 2:
            return round(max(0.05, min(0.99, raw_confidence)), 3)

        empirical_acc = stats["correct"] / max(1.0, stats["total"])
        # Blend raw confidence with empirical accuracy (weight grows up to 0.35 with experience)
        weight = min(0.35, stats["total"] / 20.0)
        calibrated = ((1.0 - weight) * raw_confidence) + (weight * empirical_acc)
        return round(max(0.05, min(0.99, calibrated)), 3)

    def record_evaluation(
        self,
        turn_id: str,
        predicted_intent: str,
        confidence: float,
        is_correct: bool,
        clarification_needed: bool = False,
        clarification_triggered: bool = False,
        feedback: Optional[str] = None,
    ) -> Dict[str, Any]:
        outcome = 1.0 if is_correct else 0.0
        brier_error = (confidence - outcome) ** 2

        record = {
            "turn_id": turn_id,
            "predicted_intent": predicted_intent,
            "confidence": confidence,
            "is_correct": is_correct,
            "outcome": outcome,
            "brier_error": brier_error,
            "clarification_needed": clarification_needed,
            "clarification_triggered": clarification_triggered,
            "clarification_precision": (1.0 if clarification_triggered else 0.0) if clarification_needed else 1.0,
            "feedback": feedback,
            "timestamp": datetime.now().isoformat(),
        }

        self.evaluations.append(record)

        # Update per-intent adaptive calibration stats
        stats = self.intent_stats.setdefault(
            predicted_intent,
            {"total": 0.0, "correct": 0.0, "failures": 0.0, "sum_brier": 0.0},
        )
        stats["total"] += 1.0
        stats["correct"] += outcome
        stats["sum_brier"] += brier_error

        if not is_correct:
            stats["failures"] += 1.0
            self.failure_events.append({
                "turn_id": turn_id,
                "type": "intent_misclassification",
                "predicted_intent": predicted_intent,
                "confidence": confidence,
                "timestamp": record["timestamp"],
            })
            # Auto-distill recurring failure (>= 2 failures for same intent) into a proposal
            if int(stats["failures"]) >= 2 and not any(
                p.get("module_target") == f"intent:{predicted_intent}" for p in self.proposals
            ):
                self.draft_proposal(
                    title=f"Improve calibration & routing for '{predicted_intent}'",
                    description=(
                        f"Detected {int(stats['failures'])} failures on intent '{predicted_intent}' "
                        f"(mean brier={stats['sum_brier'] / stats['total']:.3f})."
                    ),
                    module_target=f"intent:{predicted_intent}",
                )

        if self.persistence_path:
            self.save_state()

        return record

    def record_user_feedback(
        self,
        turn_id: str,
        predicted_intent: str,
        is_helpful: bool,
        correction: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Incorporate explicit human feedback into self-learning lessons & calibration."""
        lesson = {
            "turn_id": turn_id,
            "intent": predicted_intent,
            "is_helpful": is_helpful,
            "correction": correction,
            "timestamp": datetime.now().isoformat(),
        }
        self.learned_lessons.append(lesson)
        self.record_evaluation(
            turn_id=f"{turn_id}_fb",
            predicted_intent=predicted_intent,
            confidence=0.8 if is_helpful else 0.9,
            is_correct=is_helpful,
            feedback=correction,
        )
        return lesson

    def generate_report(self) -> Dict[str, Any]:
        if not self.evaluations:
            return {
                "total_turns": 0,
                "accuracy": 0.0,
                "mean_brier_score": 0.0,
                "calibration_assessment": "no_data",
                "failures_count": 0,
                "intent_stats": {},
                "proposals_count": len(self.proposals),
            }

        total = len(self.evaluations)
        correct_count = sum(1 for e in self.evaluations if e["is_correct"])
        accuracy = correct_count / total

        sum_brier = sum(e["brier_error"] for e in self.evaluations)
        mean_brier = sum_brier / total

        calibration = "well_calibrated"
        if mean_brier > 0.25:
            calibration = "poorly_calibrated"
        elif mean_brier > 0.15:
            calibration = "moderately_calibrated"

        return {
            "total_turns": total,
            "accuracy": round(accuracy, 3),
            "mean_brier_score": round(mean_brier, 3),
            "calibration_assessment": calibration,
            "failures_count": len(self.failure_events),
            "recent_failures": self.failure_events[-5:],
            "intent_stats": self.intent_stats,
            "proposals_count": len(self.proposals),
            "learned_lessons_count": len(self.learned_lessons),
        }

    def draft_proposal(self, title: str, description: str, module_target: str) -> Dict[str, Any]:
        prop_id = f"prop_{int(time.time() * 1000)}_{hashlib.md5(title.encode()).hexdigest()[:5]}"
        proposal = {
            "id": prop_id,
            "title": title,
            "description": description,
            "module_target": module_target,
            "status": "pending_human_review",  # Rule 13 compliance
            "created_at": datetime.now().isoformat(),
        }
        self.proposals.append(proposal)
        return proposal

    def save_state(self) -> None:
        if not self.persistence_path:
            return
        self.persistence_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "intent_stats": self.intent_stats,
            "learned_lessons": self.learned_lessons[-100:],
            "proposals": self.proposals[-50:],
            "evaluations": self.evaluations[-200:],
            "failure_events": self.failure_events[-100:],
        }
        self.persistence_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load_state(self) -> None:
        if not self.persistence_path or not self.persistence_path.exists():
            return
        try:
            data = json.loads(self.persistence_path.read_text(encoding="utf-8"))
            self.intent_stats = data.get("intent_stats", {})
            self.learned_lessons = data.get("learned_lessons", [])
            self.proposals = data.get("proposals", [])
            self.evaluations = data.get("evaluations", [])
            self.failure_events = data.get("failure_events", [])
        except Exception:
            pass
