"""Procedural Memory: Verified, immutable executable skills and primitives."""

from __future__ import annotations

import inspect
from typing import Any, Callable

from pydantic import BaseModel, Field


class PrimitiveContract(BaseModel):
    """Validation test contract for a procedural primitive."""

    test_cases: list[tuple[Any, Any]] = Field(default_factory=list)  # (input, expected)

    def verify(self, fn: Callable[[Any], Any]) -> bool:
        """Verify the callable strictly satisfies all contract test cases."""
        for inp, expected in self.test_cases:
            try:
                res = fn(inp)
                if res != expected:
                    return False
            except Exception:
                return False
        return True


class ExecutablePrimitive(BaseModel):
    """A verified, immutable procedural primitive."""

    name: str
    description: str = ""
    complexity: int = 1
    input_type: str = "list[str]"
    output_type: str = "list[str]"
    code_body: str = ""
    contract: PrimitiveContract = Field(default_factory=PrimitiveContract)
    provenance_task: str = ""

    def execute(self, arg: Any) -> Any:
        """Execute primitive dynamically using evaluated code body or registered callable."""
        local_scope: dict[str, Any] = {}
        exec(self.code_body, {}, local_scope)
        fn = local_scope.get(self.name)
        if not fn or not callable(fn):
            raise RuntimeError(f"Primitive {self.name} body did not define a callable of that name.")
        return fn(arg)


class ProceduralMemory:
    """Immutable registry of verified executable procedural primitives."""

    def __init__(self, preload_core_primitives: bool = True) -> None:
        self._primitives: dict[str, ExecutablePrimitive] = {}
        self._callables: dict[str, Callable[[Any], Any]] = {}

        if preload_core_primitives:
            self._preload_core_primitives()

    def _preload_core_primitives(self) -> None:
        from genesis.domains.symbol_world import PRIMITIVE_REGISTRY
        for name, fn in PRIMITIVE_REGISTRY.items():
            self.register(
                name=name,
                fn=fn,
                description=f"Core built-in primitive {name}",
                complexity=1,
            )

    @property
    def primitive_names(self) -> list[str]:
        return list(self._primitives.keys())

    def register(
        self,
        name: str,
        fn: Callable[[Any], Any],
        description: str = "",
        contract: PrimitiveContract | None = None,
        code_body: str | None = None,
        provenance_task: str = "",
        complexity: int = 1,
    ) -> ExecutablePrimitive:
        """Register a new primitive after verifying its contracts."""
        if name in self._primitives:
            raise ValueError(f"Primitive '{name}' already registered. Primitives are immutable.")

        if contract and not contract.verify(fn):
            raise ValueError(f"Primitive '{name}' failed its validation contract.")

        # Extract code body if not provided
        if not code_body:
            try:
                code_body = inspect.getsource(fn)
            except Exception:
                code_body = f"# Compiled primitive: {name}\n"

        primitive = ExecutablePrimitive(
            name=name,
            description=description,
            complexity=complexity,
            code_body=code_body,
            contract=contract or PrimitiveContract(),
            provenance_task=provenance_task,
        )

        self._primitives[name] = primitive
        self._callables[name] = fn
        return primitive

    def get_primitive(self, name: str) -> ExecutablePrimitive:
        if name not in self._primitives:
            raise KeyError(f"Unknown primitive '{name}'")
        return self._primitives[name]

    def get_callable(self, name: str) -> Callable[[Any], Any]:
        if name not in self._callables:
            raise KeyError(f"Unknown primitive '{name}'")
        return self._callables[name]

    def execute(self, name: str, arg: Any) -> Any:
        return self.get_callable(name)(arg)

    def verify_all_contracts(self) -> bool:
        """Run all registered primitives against their contracts (regression test)."""
        for name, prim in self._primitives.items():
            fn = self._callables[name]
            if not prim.contract.verify(fn):
                return False
        return True
