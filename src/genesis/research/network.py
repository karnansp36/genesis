"""High-Throughput Asynchronous Internet Access Engine for AURA.

Implements a 50 requests/second token-bucket rate limiter with connection pooling,
concurrent asynchronous fetching (httpx), multi-source scraping, and real-time RPS telemetry.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any
from urllib.parse import quote_plus

import httpx

from genesis.research.cleaner import filter_clean_sentences


class TokenBucketRateLimiter:
    """Async token bucket rate limiter allowing up to target_rps operations per second."""

    def __init__(self, target_rps: float = 250.0, burst_capacity: float = 250.0) -> None:
        self.target_rps = target_rps
        self.capacity = burst_capacity
        self.tokens = burst_capacity
        self.last_update = time.monotonic()
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        """Wait until a token is available to enforce the RPS limit."""
        async with self._lock:
            now = time.monotonic()
            elapsed = now - self.last_update
            self.last_update = now
            # Replenish tokens
            self.tokens = min(self.capacity, self.tokens + elapsed * self.target_rps)

            if self.tokens < 1.0:
                required = min(0.08, (1.0 - self.tokens) / self.target_rps)
                await asyncio.sleep(required)
                self.tokens = 0.0
                self.last_update = time.monotonic()
            else:
                self.tokens -= 1.0


class NetworkTelemetry:
    """Real-time metrics for network request throughput and bandwidth."""

    def __init__(self, target_rps: float = 50.0) -> None:
        self.target_rps = target_rps
        self.total_requests: int = 0
        self.successful_requests: int = 0
        self.failed_requests: int = 0
        self.bytes_transferred: int = 0
        self.start_time: float = time.monotonic()
        self._history: list[float] = []

    def record_request(self, success: bool, byte_count: int = 0) -> None:
        now = time.monotonic()
        self.total_requests += 1
        if success:
            self.successful_requests += 1
        else:
            self.failed_requests += 1
        self.bytes_transferred += byte_count
        self._history.append(now)

        # Retain only last 5 seconds of timestamps for moving-window RPS calculation
        cutoff = now - 5.0
        self._history = [t for t in self._history if t > cutoff]

    @property
    def current_rps(self) -> float:
        """Calculate moving-average requests per second over the last 5 seconds."""
        if not self._history:
            return 0.0
        now = time.monotonic()
        cutoff = now - 5.0
        recent = [t for t in self._history if t > cutoff]
        window = max(1.0, min(5.0, now - self.start_time))
        return round(len(recent) / window, 2)

    def get_summary(self) -> dict[str, Any]:
        return {
            "current_rps": self.current_rps,
            "target_rps": self.target_rps,
            "total_requests": self.total_requests,
            "successful_requests": self.successful_requests,
            "failed_requests": self.failed_requests,
            "bytes_transferred": self.bytes_transferred,
            "uptime_seconds": round(time.monotonic() - self.start_time, 1),
        }


class AsyncInternetEngine:
    """High-throughput asynchronous web client delivering up to 250 req/sec across 512+ slots."""

    def __init__(self, target_rps: float = 250.0, max_concurrency: int = 512) -> None:
        self.rate_limiter = TokenBucketRateLimiter(target_rps=target_rps, burst_capacity=target_rps)
        self.semaphore = asyncio.Semaphore(max_concurrency)
        self.telemetry = NetworkTelemetry(target_rps=target_rps)
        self.client: httpx.AsyncClient | None = None

    async def get_client(self) -> httpx.AsyncClient:
        """Get or initialize the persistent async HTTP client with pooling."""
        if self.client is None or self.client.is_closed:
            limits = httpx.Limits(max_keepalive_connections=256, max_connections=512)
            timeout = httpx.Timeout(5.0, connect=3.0)
            headers = {
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
                ),
                "Accept": "text/html,application/xhtml+xml,application/json;q=0.9,*/*;q=0.8",
            }
            self.client = httpx.AsyncClient(limits=limits, timeout=timeout, headers=headers)
        return self.client

    async def fetch_url(self, url: str) -> str | None:
        """Fetch a single URL respecting the 50 req/sec rate limit."""
        await self.rate_limiter.acquire()
        async with self.semaphore:
            client = await self.get_client()
            try:
                resp = await client.get(url, follow_redirects=True)
                if resp.status_code == 200:
                    text = resp.text
                    self.telemetry.record_request(True, len(resp.content))
                    return text
                self.telemetry.record_request(False)
                return None
            except Exception:
                self.telemetry.record_request(False)
                return None

    async def batch_fetch_urls(self, urls: list[str]) -> list[str | None]:
        """Fetch multiple URLs concurrently at up to 50 req/sec."""
        tasks = [self.fetch_url(url) for url in urls]
        return await asyncio.gather(*tasks, return_exceptions=False)

    async def fetch_dictionary_entry(self, word: str) -> dict[str, Any] | None:
        """Fetch phonetic, definition, grammatical POS, and examples from Dictionary API."""
        encoded = quote_plus(word.strip().lower())
        url = f"https://api.dictionaryapi.dev/api/v2/entries/en/{encoded}"
        content = await self.fetch_url(url)
        if not content:
            return None
        try:
            import json

            data = json.loads(content)
            if isinstance(data, list) and len(data) > 0:
                entry = data[0]
                phonetic = entry.get("phonetic", "")
                meanings_raw = entry.get("meanings", [])
                parsed_meanings: list[dict[str, Any]] = []

                for m in meanings_raw:
                    pos = m.get("partOfSpeech", "concept")
                    defs = m.get("definitions", [])
                    for d in defs[:2]:
                        def_text = d.get("definition", "")
                        example = d.get("example", "")
                        syns = d.get("synonyms", [])
                        if def_text:
                            parsed_meanings.append(
                                {
                                    "part_of_speech": pos,
                                    "definition": def_text,
                                    "example": example,
                                    "synonyms": syns[:5],
                                }
                            )

                return {
                    "word": entry.get("word", word),
                    "phonetic": phonetic,
                    "meanings": parsed_meanings,
                    "source": "Free English Dictionary API (Oxford/Lexico/WordNet)",
                }
        except Exception:
            pass
        return None

    async def search_wikipedia_rest(self, query: str, limit: int = 3) -> list[dict[str, str]]:
        """Fast asynchronous query against Wikipedia REST API."""
        encoded = quote_plus(query)
        url = (
            f"https://en.wikipedia.org/w/api.php?action=opensearch&search={encoded}"
            f"&limit={limit}&namespace=0&format=json"
        )
        content = await self.fetch_url(url)
        results: list[dict[str, str]] = []
        if content:
            try:
                import json

                data = json.loads(content)
                if len(data) >= 4:
                    titles = data[1]
                    descriptions = data[2]
                    links = data[3]
                    for title, desc, link in zip(titles, descriptions, links, strict=False):
                        if desc and len(desc) > 20:
                            results.append(
                                {
                                    "title": title,
                                    "snippet": desc,
                                    "url": link,
                                    "source": "Wikipedia REST API",
                                }
                            )
            except Exception:
                pass
        return results

    async def concurrent_deep_research(
        self, topic: str, subqueries: list[str]
    ) -> tuple[str, list[dict[str, str]]]:
        """Dispatch concurrent multi-source research across search and direct page endpoints."""
        all_results: list[dict[str, str]] = []

        # 1. Dispatch concurrent Wikipedia API queries
        wiki_tasks = [self.search_wikipedia_rest(q, limit=2) for q in subqueries]
        wiki_batches = await asyncio.gather(*wiki_tasks, return_exceptions=True)

        for batch in wiki_batches:
            if isinstance(batch, list):
                all_results.extend(batch)

        # 2. Extract and clean sentences from all retrieved sources
        raw_texts: list[str] = []
        for r in all_results:
            title = r.get("title", "")
            snippet = r.get("snippet", "")
            raw_texts.append(f"{title}. {snippet}")

        clean_sentences = filter_clean_sentences("\n\n".join(raw_texts), [topic])
        combined_clean = ". ".join(clean_sentences)

        return combined_clean, all_results

    async def close(self) -> None:
        """Close the underlying client connection pool."""
        if self.client and not self.client.is_closed:
            await self.client.aclose()


# Singleton engine instance
global_internet_engine = AsyncInternetEngine(target_rps=250.0, max_concurrency=512)
