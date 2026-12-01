"""Tool models and permission specifications for autonomous tool integration."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class ToolPermissionTier(str, Enum):
    """Graduated permission tiers for tool execution safety."""

    PURE_COMPUTATION = "pure_computation"  # Math, algorithms, pure transformations (Zero IO)
    READ_ONLY_INTROSPECTION = "read_only"  # Text parsing, doc parsing, schema inspection
    RESTRICTED_SANDBOX = "restricted_sandbox"  # Subprocess execution with strict time/memory limits
    ISOLATED_EXPERIMENT = "isolated_experiment"  # Simulated environments, test runners


class ToolParameter(BaseModel):
    """Specification of an individual parameter for a tool interface."""

    name: str
    param_type: str = "Any"
    default_value: Any = None
    is_required: bool = True
    description: str = ""


class ToolInterface(BaseModel):
    """Extracted schema and contract of a discovered tool interface."""

    tool_id: str
    name: str
    module_name: str
    description: str = ""
    parameters: list[ToolParameter] = Field(default_factory=list)
    return_type: str = "Any"
    permission_tier: ToolPermissionTier = ToolPermissionTier.PURE_COMPUTATION
    docstring: str = ""
    version: str = "1.0.0"


class ToolValidationContract(BaseModel):
    """Empirical validation contract verifying a tool before promotion."""

    tool_id: str
    test_cases: list[dict[str, Any]] = Field(default_factory=list)  # {"args": [...], "kwargs": {...}, "expected": ...}
    max_execution_time_ms: float = 200.0


class DiscoveredTool(BaseModel):
    """A verified, sandboxed tool integrated into the autonomous toolbelt."""

    interface: ToolInterface
    adapter_code: str
    contract: ToolValidationContract
    reliability_score: float = 1.0
    total_invocations: int = 0
    total_failures: int = 0
    is_verified: bool = False
    registered_at: float = 0.0
