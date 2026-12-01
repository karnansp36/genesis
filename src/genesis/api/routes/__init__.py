"""Modular FastAPI route packages for Genesis / AURA."""

from .artifacts import router as artifacts_router
from .chat_ws import router as chat_ws_router
from .live import router as live_router

__all__ = ["artifacts_router", "chat_ws_router", "live_router"]
