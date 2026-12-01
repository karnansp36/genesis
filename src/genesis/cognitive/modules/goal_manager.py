"""Project Genesis // Cognitive AI
Module 9: Goal Manager

Responsibility:
Manages user goals and subgoals through a deterministic lifecycle state machine:
hypothesized -> confirming -> confirmed -> active -> achieved / blocked.

NON-NEGOTIABLE RULE 10:
Inferred intentions produce HYPOTHESIZED goals.
A goal NEVER enters 'confirmed' or 'active' without direct user confirmation.
"""

import hashlib
import time
from typing import Dict, List, Literal, Optional
from ..contracts.models import Goal

VALID_TRANSITIONS: Dict[str, List[str]] = {
    "hypothesized": ["confirming", "blocked"],
    "confirming": ["confirmed", "blocked", "hypothesized"],
    "confirmed": ["active", "blocked"],
    "active": ["achieved", "blocked"],
    "blocked": ["active", "hypothesized"],
    "achieved": [],
}


class GoalManager:
    def __init__(self) -> None:
        self.goals: Dict[str, Goal] = {}

    def propose_goal(
        self,
        description: str,
        confidence: float = 0.8,
        sub_goals: Optional[List[str]] = None,
    ) -> Goal:
        if not description or not isinstance(description, str):
            raise ValueError("GoalManager.propose_goal requires a description string.")

        goal_id = f"goal_{int(time.time() * 1000)}_{hashlib.md5(description.encode()).hexdigest()[:5]}"
        goal = Goal(
            goal_id=goal_id,
            description=description,
            status="hypothesized",  # Strict compliance with Rule 10
            confidence=confidence,
            sub_goals=sub_goals or [],
        )

        self.goals[goal_id] = goal
        return goal

    def transition(
        self,
        goal_id: str,
        next_status: Literal["hypothesized", "confirming", "confirmed", "active", "blocked", "achieved"],
    ) -> Goal:
        current = self.goals.get(goal_id)
        if not current:
            raise KeyError(f"Goal with ID '{goal_id}' not found.")

        allowed = VALID_TRANSITIONS.get(current.status, [])
        if next_status not in allowed:
            raise ValueError(
                f"Invalid goal transition from '{current.status}' to '{next_status}'. Allowed: {allowed}"
            )

        updated = Goal(
            goal_id=current.goal_id,
            description=current.description,
            status=next_status,
            confidence=current.confidence,
            sub_goals=current.sub_goals,
        )

        self.goals[goal_id] = updated
        return updated

    def request_confirmation(self, goal_id: str) -> Goal:
        return self.transition(goal_id, "confirming")

    def confirm_goal(self, goal_id: str) -> Goal:
        current = self.goals.get(goal_id)
        if not current:
            raise KeyError(f"Goal '{goal_id}' not found.")

        if current.status == "hypothesized":
            self.transition(goal_id, "confirming")

        return self.transition(goal_id, "confirmed")

    def activate_goal(self, goal_id: str) -> Goal:
        return self.transition(goal_id, "active")

    def update_progress(self, goal_id: str, progress: float) -> Goal:
        current = self.goals.get(goal_id)
        if not current:
            raise KeyError(f"Goal '{goal_id}' not found.")

        if progress >= 1.0 and current.status == "active":
            return self.transition(goal_id, "achieved")
        return current

    def get_active_goals(self) -> List[Goal]:
        return [g for g in self.goals.values() if g.status == "active"]

    def get_pending_confirmation_goals(self) -> List[Goal]:
        return [g for g in self.goals.values() if g.status in ("confirming", "hypothesized")]

    def get_goal(self, goal_id: str) -> Optional[Goal]:
        return self.goals.get(goal_id)
