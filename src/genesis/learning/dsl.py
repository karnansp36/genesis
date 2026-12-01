"""Domain-Specific Language (DSL) for Symbol Sequence Transformations."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from genesis.domains.symbol_world import PRIMITIVE_REGISTRY


class Program(BaseModel):
    """An executable program composed of sequential primitive operations."""

    primitives: list[str] = Field(default_factory=list)

    def execute(self, seq: list[str]) -> list[str]:
        curr = list(seq)
        for prim_name in self.primitives:
            fn = PRIMITIVE_REGISTRY.get(prim_name)
            if fn is None:
                raise ValueError(f"Unknown primitive: {prim_name}")
            curr = fn(curr)
        return curr

    @property
    def complexity(self) -> int:
        """Description length (MDL proxy): number of primitive operations."""
        return len(self.primitives)

    def evaluate_on(self, examples: list[tuple[list[str], list[str]]]) -> float:
        """Calculate prediction accuracy over a list of (input, expected) pairs."""
        if not examples:
            return 0.0
        correct = 0
        for inp, expected in examples:
            try:
                res = self.execute(inp)
                if res == expected:
                    correct += 1
            except Exception:
                pass
        return correct / len(examples)

    def to_python_code(self, function_name: str = "transform") -> str:
        """Generate safe Python code representing this program."""
        lines = [f"def {function_name}(seq):", "    res = list(seq)"]
        for p in self.primitives:
            if p == "reverse":
                lines.append("    res = list(reversed(res))")
            elif p == "shift_1":
                lines.append("    res = res[1:] + res[:1] if res else []")
            elif p == "shift_2":
                lines.append("    res = res[2:] + res[:2] if len(res) > 1 else res")
            elif p == "swap_pairs":
                lines.append(
                    "    for i in range(0, len(res) - 1, 2): res[i], res[i+1] = res[i+1], res[i]"
                )
            elif p == "repeat_2":
                lines.append("    res = [x for item in res for x in (item, item)]")
            elif p == "mirror":
                lines.append("    res = res + list(reversed(res))")
        lines.append("    return res")
        return "\n".join(lines)


class Hypothesis(BaseModel):
    """A scored hypothesis pairing a candidate Program with epistemic metadata."""

    program: Program
    confidence: float = 0.0
    evidence_count: int = 0
    contradiction_count: int = 0
    status: str = "open"  # open, supported, refuted, verified
    metadata: dict[str, Any] = Field(default_factory=dict)
