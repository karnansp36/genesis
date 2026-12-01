"""Autonomous Tool Registry and Execution Gateway for Genesis."""

from __future__ import annotations

from typing import Any, Callable

from .adapter import ToolAdapterGenerator
from .discovery import AutonomousToolDiscoverer
from .models import DiscoveredTool, ToolPermissionTier
from genesis.core.sandbox import SandboxedExecutionEngine


class AutonomousToolRegistry:
    """Manages verified tools, permissions, execution metrics, and dynamic discovery."""

    def __init__(
        self,
        sandbox: SandboxedExecutionEngine | None = None,
        auto_seed_essentials: bool = True,
    ) -> None:
        self.sandbox = sandbox or SandboxedExecutionEngine()
        self.discoverer = AutonomousToolDiscoverer()
        self.adapter_gen = ToolAdapterGenerator(self.sandbox)
        self._tools: dict[str, DiscoveredTool] = {}
        self._compiled_callables: dict[str, Callable[..., Any]] = {}

        if auto_seed_essentials:
            self._seed_essential_tools()

    def _seed_essential_tools(self) -> None:
        """Seed foundational computational tools from standard libraries."""
        essentials = [
            ("math", ["sqrt", "pow", "gcd", "floor", "ceil"]),
            ("statistics", ["mean", "median"]),
            ("difflib", ["get_close_matches"]),
        ]
        for mod, funcs in essentials:
            try:
                mod_tools = self.discoverer.discover_module_tools(mod)
                for tool_iface in mod_tools:
                    if tool_iface.name in funcs:
                        contract = self.discoverer.synthesize_contract_for_tool(tool_iface)
                        d_tool = self.adapter_gen.verify_and_instantiate(tool_iface, contract)
                        if d_tool.is_verified:
                            self.register_tool(d_tool)
            except Exception:
                continue

    def register_tool(self, tool: DiscoveredTool) -> None:
        """Register a verified tool into the active registry."""
        self._tools[tool.interface.tool_id] = tool

        # Compile callable into scope
        scope: dict[str, Any] = {}
        exec(tool.adapter_code, scope, scope)
        fn_name = f"tool_{tool.interface.module_name}_{tool.interface.name}"
        if fn_name in scope and callable(scope[fn_name]):
            self._compiled_callables[tool.interface.tool_id] = scope[fn_name]

    def get_tool(self, tool_id: str) -> DiscoveredTool | None:
        """Retrieve tool metadata by tool_id."""
        return self._tools.get(tool_id)

    def list_tools(self, permission_tier: ToolPermissionTier | None = None) -> list[DiscoveredTool]:
        """List all registered tools, optionally filtered by permission tier."""
        tools = list(self._tools.values())
        if permission_tier:
            tools = [t for t in tools if t.interface.permission_tier == permission_tier]
        return tools

    def execute_tool(self, tool_id: str, *args: Any, **kwargs: Any) -> Any:
        """Execute a tool with reliability tracking and safety isolation."""
        tool = self._tools.get(tool_id)
        if not tool:
            raise KeyError(f"Tool '{tool_id}' is not registered in the autonomous toolbelt.")

        fn = self._compiled_callables.get(tool_id)
        if not fn:
            raise RuntimeError(f"Executable callable not compiled for tool '{tool_id}'.")

        tool.total_invocations += 1
        try:
            res = fn(*args, **kwargs)
            # Update reliability score with moving average
            tool.reliability_score = min(1.0, tool.reliability_score * 0.98 + 0.02)
            return res
        except Exception as e:
            tool.total_failures += 1
            tool.reliability_score = max(0.0, tool.reliability_score * 0.90)
            raise RuntimeError(f"Tool {tool_id} failed execution: {e}") from e

    def discover_and_register_capability_tools(self, required_tool_names: list[str]) -> list[str]:
        """Dynamically discover, adapt, and register tools needed for a domain capability."""
        registered_ids: list[str] = []
        for name in required_tool_names:
            if "." in name:
                mod_name, func_name = name.split(".", 1)
            else:
                mod_name = "math"
                func_name = name

            if mod_name in self.discoverer.SAFE_TARGET_MODULES:
                tool_id = f"{mod_name}.{func_name}"
                if tool_id in self._tools:
                    registered_ids.append(tool_id)
                    continue

                try:
                    tools = self.discoverer.discover_module_tools(mod_name)
                    for iface in tools:
                        if iface.name == func_name:
                            contract = self.discoverer.synthesize_contract_for_tool(iface)
                            d_tool = self.adapter_gen.verify_and_instantiate(iface, contract)
                            if d_tool.is_verified:
                                self.register_tool(d_tool)
                                registered_ids.append(d_tool.interface.tool_id)
                except Exception:
                    continue

        return registered_ids

    def scrape_url(
        self,
        url: str,
        *,
        mode: str = "auto",
        extract_fields: list[str] | None = None,
    ) -> dict[str, Any]:
        """Scrape any URL into Markdown and structured JSON using UniversalWebScraper."""
        from genesis.research.scraper import global_web_scraper

        result = global_web_scraper.scrape_url_sync(
            url, mode=mode, extract_fields=extract_fields
        )
        return result.model_dump()

    def scrape_for_query(
        self,
        query: str,
        *,
        max_urls: int = 3,
        mode: str = "auto",
    ) -> list[dict[str, Any]]:
        """Discover and scrape pages relevant to a user question or research task."""
        import asyncio
        from genesis.research.scraper import global_web_scraper

        results = asyncio.run(
            global_web_scraper.scrape_for_query(query, max_urls=max_urls, mode=mode)
        )
        return [r.model_dump() for r in results]
