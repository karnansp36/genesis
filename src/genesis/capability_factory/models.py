"""Data models and schemas for Dynamic Capability Synthesis in Genesis / Ziya."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class SafetyTier(str, Enum):
    """Operational permission risk level for dynamic capabilities."""
    AUTONOMOUS = "autonomous"                 # Read-only, research, drafting, local computations
    AUDIT_LOGGED = "audit_logged"             # Staging files, local updates, authenticated read queries
    REQUIRES_APPROVAL = "requires_approval"   # Public publishing, deletion, billing, external mutations


class SkillStatus(str, Enum):
    """Lifecycle status of a synthesized capability."""
    SANDBOX_TESTING = "sandbox_testing"
    VALIDATED_REUSABLE = "validated_reusable"
    DEPRECATED = "deprecated"
    FAILED_VALIDATION = "failed_validation"


@dataclass
class SkillManifest:
    """Standardized manifest contract for dynamically created skills."""
    name: str
    version: str = "1.0.0"
    description: str = ""
    capabilities: list[str] = field(default_factory=list)
    permissions: list[str] = field(default_factory=list)
    safety_tier: SafetyTier = SafetyTier.AUTONOMOUS
    inputs: dict[str, str] = field(default_factory=dict)
    outputs: dict[str, str] = field(default_factory=dict)
    status: SkillStatus = SkillStatus.SANDBOX_TESTING
    tests: list[str] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["safety_tier"] = self.safety_tier.value
        d["status"] = self.status.value
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SkillManifest:
        data_copy = dict(data)
        if isinstance(data_copy.get("safety_tier"), str):
            data_copy["safety_tier"] = SafetyTier(data_copy["safety_tier"])
        if isinstance(data_copy.get("status"), str):
            data_copy["status"] = SkillStatus(data_copy["status"])
        return cls(**data_copy)


@dataclass
class EphemeralAgentSpec:
    """Specification for task-tailored, dynamically spawned ephemeral agents."""
    agent_id: str
    role_name: str
    purpose: str
    instructions: str
    assigned_skills: list[str] = field(default_factory=list)
    sandbox_permissions: list[str] = field(default_factory=list)
    success_metric: str = ""
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EphemeralAgentSpec:
        return cls(**data)
