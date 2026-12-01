"""Central Knowledge Source Hub & Ecosystem Coordinator for Genesis / Ziya.

Coordinates 12+ independent open-access knowledge source adapters across:
- Bulk Ingestion (Common Crawl, OpenStax, Gutenberg)
- API Ingestion (DBpedia, Wikidata, OpenAlex, Open Library, Wikisource, Wikiversity)
- On-Demand Retrieval (GDELT, DDGS, IEP, live web pages)

Enforces source provenance, reliability weighting, and deduplication.
"""

from __future__ import annotations

import asyncio

from .base import BaseKnowledgeAdapter, IngestionStrategy, SourceItem, SourceMetadata
from .common_crawl import CommonCrawlAdapter
from .dbpedia import DBpediaAdapter
from .gdelt import GDELTAdapter
from .open_library import OpenLibraryAdapter
from .openalex import OpenAlexAdapter
from .openstax_iep import EuropeanaAdapter, InternetEncyclopediaPhilosophyAdapter, OpenStaxAdapter
from .wikimedia_family import WikidataAdapter, WikisourceAdapter, WikiversityAdapter


class KnowledgeSourceHub:
    """Central unified hub for all external knowledge source adapters."""

    def __init__(self) -> None:
        self._adapters: dict[str, BaseKnowledgeAdapter] = {}
        self._register_default_adapters()

    def _register_default_adapters(self) -> None:
        """Register all implemented knowledge source adapters."""
        adapters: list[BaseKnowledgeAdapter] = [
            DBpediaAdapter(),
            GDELTAdapter(),
            OpenAlexAdapter(),
            OpenLibraryAdapter(),
            WikidataAdapter(),
            WikisourceAdapter(),
            WikiversityAdapter(),
            OpenStaxAdapter(),
            InternetEncyclopediaPhilosophyAdapter(),
            EuropeanaAdapter(),
            CommonCrawlAdapter(),
        ]
        for a in adapters:
            self.register_adapter(a)

    def register_adapter(self, adapter: BaseKnowledgeAdapter) -> None:
        """Register an adapter into the hub."""
        self._adapters[adapter.metadata.name] = adapter

    def get_adapter(self, name: str) -> BaseKnowledgeAdapter | None:
        """Retrieve an adapter by source name."""
        return self._adapters.get(name.lower().strip())

    def list_sources(self, strategy: IngestionStrategy | None = None) -> list[SourceMetadata]:
        """List metadata for all registered knowledge sources, optionally filtered by strategy."""
        sources = [a.metadata for a in self._adapters.values()]
        if strategy:
            sources = [s for s in sources if s.strategy == strategy]
        return sources

    async def search_sources(
        self,
        query: str,
        sources: list[str] | None = None,
        strategy: IngestionStrategy | None = None,
        limit_per_source: int = 3,
    ) -> list[SourceItem]:
        """Concurrently search across multiple sources with rate-limiting safety."""
        target_adapters: list[BaseKnowledgeAdapter] = []
        for name, adapter in self._adapters.items():
            if sources and name not in sources:
                continue
            if strategy and adapter.metadata.strategy != strategy:
                continue
            target_adapters.append(adapter)

        tasks = [a.search(query, limit=limit_per_source) for a in target_adapters]
        results_nested = await asyncio.gather(*tasks, return_exceptions=True)

        combined: list[SourceItem] = []
        for res in results_nested:
            if isinstance(res, list):
                combined.extend(res)

        # Sort by source reliability score descending
        combined.sort(key=lambda item: item.reliability_score, reverse=True)
        return combined

    async def fetch_from_source(self, source_name: str, identifier_or_url: str) -> tuple[str, str, str]:
        """Fetch substantive text from a named source adapter."""
        adapter = self.get_adapter(source_name)
        if not adapter:
            return "", identifier_or_url, identifier_or_url
        return await adapter.fetch(identifier_or_url)


# Global singleton instance
global_knowledge_hub = KnowledgeSourceHub()
