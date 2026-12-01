"""Task-based Ollama Model Orchestrator for Genesis / Ziya.

Routes cognitive tasks to appropriately sized local Ollama models (e.g. mini
models like `qwen2.5:0.5b` for fast conversational turns, `qwen3.5:4b` for
reasoning/QA/multi-agent writing), caches installed tags, and triggers
non-blocking background pulls when a target mini model is not yet installed.
"""

from __future__ import annotations

import logging
import os
import subprocess
import threading
import time
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import httpx

from genesis.cognitive.modules.live_tracker import global_live_tracker

logger = logging.getLogger("genesis.cognitive.model_orchestrator")


class TaskComplexity(StrEnum):
    """Task routing tiers for local LLM selection."""

    FAST_CHAT = "fast_chat"
    REASONING_QA = "reasoning_qa"
    CREATIVE_AGENT = "creative_agent"


@dataclass(frozen=True)
class ModelProfile:
    """Configuration for a routed Ollama model."""

    name: str
    num_predict: int
    temperature: float
    timeout_s: float
    num_ctx: int = 1024
    keep_alive: str = "10m"


DEFAULT_TASK_MODELS: dict[TaskComplexity, ModelProfile] = {
    TaskComplexity.FAST_CHAT: ModelProfile(
        name=os.environ.get("COGNITIVE_MINI_LLM_MODEL", "qwen2.5:0.5b"),
        num_predict=110,
        temperature=0.4,
        timeout_s=10.0,
        num_ctx=1024,
    ),
    TaskComplexity.REASONING_QA: ModelProfile(
        name=os.environ.get("COGNITIVE_COMM_LLM_MODEL", "qwen2.5:0.5b"),
        num_predict=400,
        temperature=0.35,
        timeout_s=20.0,
        num_ctx=2048,
    ),
    TaskComplexity.CREATIVE_AGENT: ModelProfile(
        name=os.environ.get("COGNITIVE_CREATIVE_LLM_MODEL", "qwen3.5:4b"),
        num_predict=1024,
        temperature=0.45,
        timeout_s=35.0,
        num_ctx=4096,
    ),
}

FAST_INTENTS = frozenset({
    "social_greeting",
    "express_gratitude",
    "acknowledgment_positive",
    "social_playful_banter",
    "farewell",
})


class ModelOrchestrator:
    """Selects, caches, and auto-pulls local Ollama models based on task type."""

    def __init__(
        self,
        ollama_url: str = "http://127.0.0.1:11434",
        profiles: dict[TaskComplexity, ModelProfile] | None = None,
        auto_pull: bool = True,
    ) -> None:
        self.ollama_url = os.environ.get("OLLAMA_HOST", ollama_url).rstrip("/")
        self.profiles = profiles or dict(DEFAULT_TASK_MODELS)
        self.auto_pull = auto_pull
        self._installed_cache: set[str] = set()
        self._cache_ts: float = 0.0
        self._cache_ttl_s: float = 60.0
        self._offline_until: float = 0.0
        self._offline_ttl_s: float = 30.0
        self._pulling: set[str] = set()
        self._lock = threading.Lock()
        self._async_client: httpx.AsyncClient | None = None

    def _get_async_client(self) -> httpx.AsyncClient:
        if self._async_client is None or self._async_client.is_closed:
            self._async_client = httpx.AsyncClient(timeout=1.5)
        return self._async_client

    def classify_task(
        self,
        intent_id: str,
        raw_query: str,
        has_verified_facts: bool = False,
        is_delegated_task: bool = False,
    ) -> TaskComplexity:
        """Determine which model tier best fits the current turn."""
        if is_delegated_task:
            return TaskComplexity.CREATIVE_AGENT
        if has_verified_facts:
            return TaskComplexity.REASONING_QA
        word_count = len((raw_query or "").split())
        if intent_id in FAST_INTENTS or (word_count <= 5 and "?" not in raw_query):
            return TaskComplexity.FAST_CHAT
        return TaskComplexity.REASONING_QA

    def _parse_and_cache_tags(self, data: dict[str, Any], now: float) -> set[str]:
        models = {
            m.get("name", "")
            for m in data.get("models", [])
            if isinstance(m, dict) and m.get("name")
        }
        with self._lock:
            self._installed_cache = models
            self._cache_ts = now
        return set(models)

    def get_installed_models(self, force_refresh: bool = False) -> set[str]:
        """Return installed Ollama model names with a 60s cache."""
        now = time.time()
        if not force_refresh and self._installed_cache and (now - self._cache_ts) < self._cache_ttl_s:
            return set(self._installed_cache)

        try:
            resp = httpx.get(f"{self.ollama_url}/api/tags", timeout=1.5)
            if resp.status_code == 200:
                return self._parse_and_cache_tags(resp.json(), now)
        except Exception:
            pass
        return set(self._installed_cache)

    async def get_installed_models_async(self, force_refresh: bool = False) -> set[str]:
        """Async version of get_installed_models using a pooled httpx.AsyncClient."""
        now = time.time()
        if not force_refresh and self._installed_cache and (now - self._cache_ts) < self._cache_ttl_s:
            return set(self._installed_cache)
        if not force_refresh and now < self._offline_until:
            return set(self._installed_cache)

        try:
            client = self._get_async_client()
            resp = await client.get(f"{self.ollama_url}/api/tags", timeout=0.6)
            if resp.status_code == 200:
                self._offline_until = 0.0
                return self._parse_and_cache_tags(resp.json(), now)
        except Exception:
            self._offline_until = now + self._offline_ttl_s
        return set(self._installed_cache)

    def _trigger_background_pull(self, model_name: str) -> None:
        """Pull a missing mini model asynchronously so chat latency is never blocked."""
        with self._lock:
            if model_name in self._pulling:
                return
            self._pulling.add(model_name)

        def _worker() -> None:
            job_id = f"ollama_pull_{model_name}"
            global_live_tracker.emit(
                event_type="job_started",
                entity_type="job",
                entity_id=job_id,
                title=f"Ollama pull {model_name}",
                status="running",
                detail=f"Pulling local mini model {model_name} in background",
            )
            try:
                logger.info("Background-pulling Ollama mini model: %s", model_name)
                proc = subprocess.run(
                    ["ollama", "pull", model_name],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=300,
                    check=False,
                )
                if proc.returncode == 0:
                    self.get_installed_models(force_refresh=True)
                    logger.info("Successfully pulled Ollama model: %s", model_name)
                    global_live_tracker.emit(
                        event_type="job_completed",
                        entity_type="job",
                        entity_id=job_id,
                        title=f"Ollama pull {model_name}",
                        status="completed",
                        detail=f"Model {model_name} is ready",
                    )
                else:
                    global_live_tracker.emit(
                        event_type="job_failed",
                        entity_type="job",
                        entity_id=job_id,
                        title=f"Ollama pull {model_name}",
                        status="failed",
                        detail=f"Exit code {proc.returncode}",
                    )
            except Exception as exc:
                logger.debug("Background pull skipped/failed for %s: %s", model_name, exc)
                global_live_tracker.emit(
                    event_type="job_failed",
                    entity_type="job",
                    entity_id=job_id,
                    title=f"Ollama pull {model_name}",
                    status="failed",
                    detail=str(exc),
                )
            finally:
                with self._lock:
                    self._pulling.discard(model_name)

        threading.Thread(target=_worker, daemon=True, name=f"ollama-pull-{model_name}").start()

    def _resolve_profile(self, preferred: ModelProfile, installed: set[str]) -> ModelProfile:
        if not installed or preferred.name in installed:
            return preferred

        if self.auto_pull:
            self._trigger_background_pull(preferred.name)

        fallback_order = [
            self.profiles[TaskComplexity.FAST_CHAT].name,
            self.profiles[TaskComplexity.REASONING_QA].name,
            *sorted(installed),
        ]
        for candidate in fallback_order:
            if candidate in installed:
                return ModelProfile(
                    name=candidate,
                    num_predict=preferred.num_predict,
                    temperature=preferred.temperature,
                    timeout_s=preferred.timeout_s,
                    num_ctx=preferred.num_ctx,
                    keep_alive=preferred.keep_alive,
                )

        return preferred

    def select_model(
        self,
        intent_id: str,
        raw_query: str,
        has_verified_facts: bool = False,
        is_delegated_task: bool = False,
    ) -> ModelProfile:
        """Pick the optimal installed model for the task, triggering a pull if missing."""
        complexity = self.classify_task(
            intent_id=intent_id,
            raw_query=raw_query,
            has_verified_facts=has_verified_facts,
            is_delegated_task=is_delegated_task,
        )
        return self._resolve_profile(self.profiles[complexity], self.get_installed_models())

    async def select_model_async(
        self,
        intent_id: str,
        raw_query: str,
        has_verified_facts: bool = False,
        is_delegated_task: bool = False,
    ) -> ModelProfile:
        """Async version of select_model using non-blocking Ollama tag lookup."""
        complexity = self.classify_task(
            intent_id=intent_id,
            raw_query=raw_query,
            has_verified_facts=has_verified_facts,
            is_delegated_task=is_delegated_task,
        )
        installed = await self.get_installed_models_async()
        return self._resolve_profile(self.profiles[complexity], installed)

    def status(self) -> dict[str, Any]:
        """Return current orchestrator state for diagnostics/telemetry."""
        return {
            "ollama_url": self.ollama_url,
            "installed_models": sorted(self.get_installed_models()),
            "pulling_models": sorted(self._pulling),
            "routing_table": {k.value: v.name for k, v in self.profiles.items()},
        }
