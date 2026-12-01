"""Offline Wake-Sleep Consolidation Engine."""

from __future__ import annotations

from typing import Any, Callable

from genesis.memory.dual_memory import DualMemorySystem
from genesis.memory.events import EventType
from genesis.memory.procedural import PrimitiveContract


class DreamConsolidator:
    """Consolidation engine that mines episodic memories and validates procedural invariants."""

    def __init__(self, memory: DualMemorySystem) -> None:
        self.memory = memory

    def compress_frequent_sequence(
        self,
        new_primitive_name: str,
        sequence: list[str],
        test_cases: list[tuple[Any, Any]],
        description: str = "",
        provenance_task: str = "",
    ) -> bool:
        """Compose a sequence of existing primitives into a single new atomic primitive.

        Validates against test_cases and registers into ProceduralMemory,
        ensuring replay and consolidation without catastrophic forgetting.
        """
        # Compose callables
        callables: list[Callable[[Any], Any]] = []
        for name in sequence:
            callables.append(self.memory.procedural.get_callable(name))

        def composed_fn(x: Any) -> Any:
            curr = x
            for fn in callables:
                curr = fn(curr)
            return curr

        contract = PrimitiveContract(test_cases=test_cases)
        if not contract.verify(composed_fn):
            return False

        # Code body representation
        code_body = (
            f"def {new_primitive_name}(seq):\n"
            f"    # Composed from: {sequence}\n"
            f"    res = seq\n"
        )
        for prim in sequence:
            code_body += f"    res = execute_primitive('{prim}', res)\n"
        code_body += "    return res\n"

        self.memory.procedural.register(
            name=new_primitive_name,
            fn=composed_fn,
            description=description or f"Macro composite of {sequence}",
            contract=contract,
            code_body=code_body,
            provenance_task=provenance_task,
            complexity=len(sequence),
        )

        self.memory.record_experience(
            event_type=EventType.PRIMITIVE_REGISTERED,
            payload={
                "name": new_primitive_name,
                "sequence": sequence,
                "complexity": len(sequence),
            },
            actor="dream_consolidator",
        )
        return True

    def run_sleep_cycle(self) -> dict[str, Any]:
        """Execute a full sleep cycle: verify all procedural skills and replay episodic conversations."""
        report = self.memory.consolidate(replay_all_contracts=True)

        # Replay episodic conversation interactions
        events = self.memory.episodic.get_events(EventType.OBSERVATION)
        chat_events = [ev for ev in events if ev.payload.get("type") == "chat_exchange"]
        replayed_conversations = len(chat_events)

        report["replayed_conversations"] = replayed_conversations
        return report
