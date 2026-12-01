"""Autonomous Tool Discovery and Documentation Interpretation for Genesis."""

from __future__ import annotations

import importlib
import inspect
from typing import Any

from .models import ToolInterface, ToolParameter, ToolPermissionTier, ToolValidationContract


class AutonomousToolDiscoverer:
    """Discovers, introspects, and generates interface specifications for candidate tools."""

    SAFE_TARGET_MODULES = [
        "math",
        "statistics",
        "difflib",
        "re",
        "json",
        "hashlib",
        "collections",
    ]

    def discover_module_tools(self, module_name: str) -> list[ToolInterface]:
        """Inspect a Python module to extract callable interfaces."""
        if module_name not in self.SAFE_TARGET_MODULES:
            raise ValueError(f"Module '{module_name}' is not in the safe tool discovery manifest.")

        mod = importlib.import_module(module_name)
        discovered: list[ToolInterface] = []

        for attr_name in dir(mod):
            if attr_name.startswith("_"):
                continue

            obj = getattr(mod, attr_name)
            if inspect.isbuiltin(obj) or inspect.isfunction(obj):
                tool_id = f"{module_name}.{attr_name}"
                doc = inspect.getdoc(obj) or ""

                # Extract parameters
                params: list[ToolParameter] = []
                try:
                    sig = inspect.signature(obj)
                    for p_name, param in sig.parameters.items():
                        p_type = "Any"
                        if param.annotation != inspect.Parameter.empty:
                            p_type = getattr(param.annotation, "__name__", str(param.annotation))
                        params.append(
                            ToolParameter(
                                name=p_name,
                                param_type=p_type,
                                default_value=None if param.default == inspect.Parameter.empty else str(param.default),
                                is_required=(param.default == inspect.Parameter.empty),
                            )
                        )
                    ret_type = "Any"
                    if sig.return_annotation != inspect.Signature.empty:
                        ret_type = getattr(sig.return_annotation, "__name__", str(sig.return_annotation))
                except (ValueError, TypeError):
                    params = [ToolParameter(name="args", param_type="Any", is_required=True)]
                    ret_type = "Any"

                interface = ToolInterface(
                    tool_id=tool_id,
                    name=attr_name,
                    module_name=module_name,
                    description=doc.split("\n")[0] if doc else f"Callable {attr_name} from {module_name}",
                    parameters=params,
                    return_type=ret_type,
                    permission_tier=ToolPermissionTier.PURE_COMPUTATION,
                    docstring=doc[:400],
                )
                discovered.append(interface)

        return discovered

    def synthesize_contract_for_tool(self, interface: ToolInterface) -> ToolValidationContract:
        """Derive standard validation test cases based on tool type and parameter schemas."""
        cases: list[dict[str, Any]] = []

        # Domain-aware synthetic contract generator
        if interface.module_name == "math":
            if interface.name in ("sqrt", "log", "exp", "floor", "ceil", "sin", "cos"):
                cases.append({"args": [4], "expected_type": "float_or_int"})
                cases.append({"args": [9], "expected_type": "float_or_int"})
            elif interface.name in ("gcd", "lcm"):
                cases.append({"args": [12, 18], "expected": 6 if interface.name == "gcd" else 36})
            elif interface.name == "pow":
                cases.append({"args": [2, 3], "expected": 8})
            else:
                cases.append({"args": [1], "expected_type": "float_or_int"})

        elif interface.module_name == "statistics":
            if interface.name in ("mean", "median", "mode"):
                cases.append({"args": [[1, 2, 3, 4, 5]], "expected": 3})
            elif interface.name in ("stdev", "variance"):
                cases.append({"args": [[1, 2, 3, 4, 5]], "expected_type": "float"})
            else:
                cases.append({"args": [[2, 4, 6]], "expected_type": "float_or_int"})

        elif interface.module_name == "difflib":
            if interface.name == "get_close_matches":
                cases.append({"args": ["appel", ["ape", "apple", "peach", "puppy"]], "expected": ["apple", "ape"]})
            else:
                cases.append({"args": ["test"], "expected_type": "any"})

        else:
            cases.append({"args": [], "expected_type": "any"})

        return ToolValidationContract(
            tool_id=interface.tool_id,
            test_cases=cases,
            max_execution_time_ms=250.0,
        )
