"""Universal Environment Understanding and Inspection Engine for Genesis / Ziya.

Inspects target software environments and selects the optimal interaction tier:
1. Native API (REST / GraphQL / SDK) — preferred when available
2. Browser DOM (Playwright headless / web inspection) — for web applications
3. Computer Interaction (Screen / OS input) — for desktop/graphical workflows
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

logger = logging.getLogger("genesis.execution.environment_discovery")


class InteractionTier(str, Enum):
    """Hierarchy of interaction technologies."""
    NATIVE_API = "native_api"
    BROWSER_DOM = "browser_dom"
    COMPUTER_USE = "computer_use"


@dataclass
class InteractionStrategy:
    """Selected strategy and protocol for operating an application."""
    target_app: str
    selected_tier: InteractionTier
    endpoint: str | None = None
    auth_mechanism: str = "none"
    confidence: float = 0.95
    capabilities_supported: list[str] = field(default_factory=list)


class EnvironmentInspector:
    """Detects available interfaces and constructs safe interaction strategies."""

    SUPPORTED_KNOWN_APPS = {
        "wordpress": {
            "tier": InteractionTier.NATIVE_API,
            "endpoint": "/wp-json/wp/v2",
            "auth": "bearer_or_app_password",
            "capabilities": ["create_post", "upload_media", "schedule_post", "verify_post"],
        },
        "medium": {
            "tier": InteractionTier.NATIVE_API,
            "endpoint": "https://api.medium.com/v1",
            "auth": "integration_token",
            "capabilities": ["create_post", "publish_content"],
        },
        "ghost": {
            "tier": InteractionTier.NATIVE_API,
            "endpoint": "/ghost/api/v4/admin",
            "auth": "jwt_token",
            "capabilities": ["create_post", "schedule_post"],
        },
        "generic_blog_engine": {
            "tier": InteractionTier.BROWSER_DOM,
            "endpoint": None,
            "auth": "session_cookie",
            "capabilities": ["stage_post", "preview_post", "publish_post"],
        },
    }

    def inspect(
        self, target_app: str | None, context: dict[str, Any] | None = None
    ) -> InteractionStrategy:
        """Evaluate target application and choose the optimal interaction strategy."""
        app_name = (target_app or "generic_blog_engine").lower()
        logger.info("Inspecting environment for target application: '%s'", app_name)

        if app_name in self.SUPPORTED_KNOWN_APPS:
            spec = self.SUPPORTED_KNOWN_APPS[app_name]
            return InteractionStrategy(
                target_app=app_name,
                selected_tier=spec["tier"],
                endpoint=spec.get("endpoint"),
                auth_mechanism=spec.get("auth", "none"),
                capabilities_supported=spec.get("capabilities", []),
            )

        # Fallback hierarchy: check if API credentials exist in context
        ctx = context or {}
        if ctx.get("api_key") or ctx.get("endpoint"):
            return InteractionStrategy(
                target_app=app_name,
                selected_tier=InteractionTier.NATIVE_API,
                endpoint=ctx.get("endpoint"),
                auth_mechanism="api_key",
                capabilities_supported=["custom_api_execution"],
            )

        # Web / DOM fallback
        return InteractionStrategy(
            target_app=app_name,
            selected_tier=InteractionTier.BROWSER_DOM,
            endpoint=ctx.get("url"),
            auth_mechanism="browser_session",
            capabilities_supported=["web_navigation", "form_submission"],
        )
