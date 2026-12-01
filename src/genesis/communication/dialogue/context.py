"""CCS Context Manager. (Stub — C3)"""
from __future__ import annotations


class ContextManager:
    """Manages conversational context across turns.
    TODO C3: Implement context window and relevance scoring.
    """

    def __init__(self, window_size: int = 5) -> None:
        self._window_size = window_size
        self._context: list[dict] = []

    def push(self, turn: dict) -> None:
        self._context.append(turn)
        if len(self._context) > self._window_size:
            self._context = self._context[-self._window_size:]

    def get_context(self) -> list[dict]:
        return self._context
