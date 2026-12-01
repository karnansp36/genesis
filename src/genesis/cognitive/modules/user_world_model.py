"""Project Genesis // Cognitive AI
Module 8: User and World Model

Responsibility:
Tracks user preferences, capabilities, environment/tool states.
Strictly separates confirmed facts from assumed inferences (Rule 10).
"""

from datetime import datetime
from typing import Any, Dict, Literal, Optional


class UserWorldModel:
    def __init__(self, user_id: str = "default-user") -> None:
        self.user_id = user_id
        self.facts: Dict[str, Dict[str, Any]] = {}
        self.tool_states: Dict[str, Dict[str, Any]] = {}
        self.preferences: Dict[str, Any] = {}

    def set_fact(
        self,
        key: str,
        value: Any,
        status: Literal["confirmed", "assumed"] = "assumed",
        confidence: float = 0.7,
        source: str = "inference",
    ) -> None:
        if status not in ("confirmed", "assumed"):
            raise ValueError(f"Invalid status '{status}'. Must be 'confirmed' or 'assumed'.")

        self.facts[key] = {
            "value": value,
            "status": status,
            "confidence": max(0.0, min(1.0, confidence)),
            "source": source,
            "updated_at": datetime.now().isoformat(),
        }

    def get_fact(self, key: str) -> Optional[Dict[str, Any]]:
        return self.facts.get(key)

    def confirm_fact(self, key: str) -> None:
        if key not in self.facts:
            raise KeyError(f"Cannot confirm non-existent fact: {key}")
        self.facts[key]["status"] = "confirmed"
        self.facts[key]["confidence"] = 1.0
        self.facts[key]["source"] = "user_explicit_confirmation"
        self.facts[key]["updated_at"] = datetime.now().isoformat()

    def set_preference(self, key: str, value: Any) -> None:
        self.preferences[key] = value
        self.set_fact(f"pref:{key}", value, "confirmed", 1.0, "user_preference")

    def get_preference(self, key: str, default: Any = None) -> Any:
        return self.preferences.get(key, default)

    def set_tool_state(self, tool_name: str, available: bool, state: Optional[Dict[str, Any]] = None) -> None:
        self.tool_states[tool_name] = {
            "available": bool(available),
            "state": state or {},
            "updated_at": datetime.now().isoformat(),
        }

    def get_tool_state(self, tool_name: str) -> Dict[str, Any]:
        return self.tool_states.get(tool_name, {"available": False, "state": {}})

    def get_snapshot(self) -> Dict[str, Any]:
        confirmed = sum(1 for f in self.facts.values() if f["status"] == "confirmed")
        assumed = sum(1 for f in self.facts.values() if f["status"] == "assumed")
        return {
            "user_id": self.user_id,
            "confirmed_facts_count": confirmed,
            "assumed_facts_count": assumed,
            "active_preferences": dict(self.preferences),
            "tool_states": dict(self.tool_states),
        }
