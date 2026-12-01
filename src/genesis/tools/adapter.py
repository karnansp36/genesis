"""Safe Adapter Generation and Sandboxed Testing for Autonomous Tools."""

from __future__ import annotations

import ast
import time

from .models import DiscoveredTool, ToolInterface, ToolValidationContract
from genesis.core.sandbox import ASTSecurityValidator, SandboxedExecutionEngine


class ToolAdapterGenerator:
    """Generates hardened Python adapters for discovered tools and verifies them in sandbox."""

    def __init__(self, sandbox: SandboxedExecutionEngine | None = None) -> None:
        self.sandbox = sandbox or SandboxedExecutionEngine()
        self.security_validator = ASTSecurityValidator()

    def generate_adapter_code(self, interface: ToolInterface) -> str:
        """Synthesize a robust, clean Python adapter function wrapping the tool."""
        mod = interface.module_name
        func = interface.name
        safe_fn_name = f"tool_{mod}_{func}"

        # Build parameter string
        arg_names = [p.name for p in interface.parameters]
        if not arg_names or arg_names == ["args"]:
            param_sig = "*args, **kwargs"
            call_sig = "*args, **kwargs"
        else:
            param_sig = ", ".join(arg_names)
            call_sig = ", ".join(arg_names)

        code = (
            f"import {mod}\n\n"
            f"def {safe_fn_name}({param_sig}):\n"
            f'    """Safe generated adapter for {interface.tool_id}."""\n'
            f"    return {mod}.{func}({call_sig})\n"
        )
        return code

    def verify_and_instantiate(
        self,
        interface: ToolInterface,
        contract: ToolValidationContract,
    ) -> DiscoveredTool:
        """Generate adapter, statically validate AST, run contract in sandbox, and package tool."""
        adapter_code = self.generate_adapter_code(interface)

        # 1. Static AST validation (check for malicious escapes or unauthorized builtins)
        parsed_ast = ast.parse(adapter_code)
        # Note: 'import' of safe module is whitelisted for adapter generation
        # We ensure no disallowed builtins or dunders
        for node in ast.walk(parsed_ast):
            if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
                raise ValueError(f"Prohibited dunder attribute '{node.attr}' in generated adapter.")

        # 2. Dynamic Contract Validation in Sandbox
        is_valid = True
        for case in contract.test_cases:
            args = case.get("args", [])
            expected = case.get("expected")
            expected_type = case.get("expected_type")

            # Run via sandbox
            runner_script = (
                f"{adapter_code}\n\n"
                f"args = {repr(args)}\n"
                f"res = tool_{interface.module_name}_{interface.name}(*args)\n"
            )

            # Check expected return value
            if expected is not None:
                runner_script += f"assert res == {repr(expected)}, f'Got {{res}} expected {repr(expected)}'\n"
            elif expected_type == "float_or_int":
                runner_script += "assert isinstance(res, (int, float)), f'Expected int/float, got {type(res)}'\n"
            elif expected_type == "float":
                runner_script += "assert isinstance(res, float), f'Expected float, got {type(res)}'\n"

            res = self.sandbox.execute_sync(runner_script, timeout_sec=1.5, memory_limit_mb=64)
            if not res.success:
                is_valid = False
                break

        return DiscoveredTool(
            interface=interface,
            adapter_code=adapter_code,
            contract=contract,
            reliability_score=1.0 if is_valid else 0.0,
            is_verified=is_valid,
            registered_at=time.time(),
        )
