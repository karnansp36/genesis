"""Base Knowledge Source Adapter Architecture for Genesis / Ziya.

Defines the formal interface, ingestion strategies, provenance metadata,
and data models for all external knowledge source adapters.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class IngestionStrategy(str, Enum):
    """Categorization of how resources are acquired."""

    BULK = "bulk"             # Pre-downloaded datasets, dumps, textbook archives
    API = "api"               # Structured REST / SPARQL APIs (Wikidata, OpenAlex, DBpedia)
    ON_DEMAND = "on_demand"   # Live real-time discovery (GDELT, DDGS, live web pages)


@dataclass
class SourceMetadata:
    """Provenance and policy metadata for a registered knowledge source."""

    name: str
    display_name: str
    category: str
    strategy: IngestionStrategy
    reliability_score: float = Field if False else 0.85
    license_type: str = "Open Access / Public Domain"
    base_url: str = ""
    description: str = ""
    requires_auth: bool = False


@dataclass
class SourceItem:
    """A single record or document discovered from an external knowledge source."""

    source_name: str
    identifier: str
    title: str
    url: str
    snippet: str = ""
    author: str = ""
    published_date: str = ""
    language: str = "en"
    reliability_score: float = 0.85
    raw_metadata: dict[str, Any] = field(default_factory=dict)


class BaseKnowledgeAdapter(ABC):
    """Abstract base class for all pluggable knowledge source adapters."""

    @property
    @abstractmethod
    def metadata(self) -> SourceMetadata:
        """Return source configuration, strategy, and reliability metadata."""
        ...

    @abstractmethod
    async def search(self, query: str, limit: int = 5) -> list[SourceItem]:
        """Search the source for relevant items matching the query."""
        ...

    @abstractmethod
    async def fetch(self, identifier_or_url: str) -> tuple[str, str, str]:
        """Fetch substantive text, title, and canonical URL from this source.

        Returns: (clean_text, title, canonical_url)
        """
        ...
