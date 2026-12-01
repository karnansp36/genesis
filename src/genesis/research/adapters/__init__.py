"""Knowledge Source Adapters Package for Project Genesis / Ziya."""

from .base import BaseKnowledgeAdapter, IngestionStrategy, SourceItem, SourceMetadata
from .common_crawl import CommonCrawlAdapter
from .dbpedia import DBpediaAdapter
from .gdelt import GDELTAdapter
from .hub import KnowledgeSourceHub, global_knowledge_hub
from .open_library import OpenLibraryAdapter
from .openalex import OpenAlexAdapter
from .openstax_iep import EuropeanaAdapter, InternetEncyclopediaPhilosophyAdapter, OpenStaxAdapter
from .wikimedia_family import WikidataAdapter, WikisourceAdapter, WikiversityAdapter

__all__ = [
    "BaseKnowledgeAdapter",
    "IngestionStrategy",
    "SourceItem",
    "SourceMetadata",
    "KnowledgeSourceHub",
    "global_knowledge_hub",
    "DBpediaAdapter",
    "GDELTAdapter",
    "OpenAlexAdapter",
    "OpenLibraryAdapter",
    "WikidataAdapter",
    "WikisourceAdapter",
    "WikiversityAdapter",
    "OpenStaxAdapter",
    "InternetEncyclopediaPhilosophyAdapter",
    "EuropeanaAdapter",
    "CommonCrawlAdapter",
]
