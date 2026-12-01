"""Unit tests for Pluggable Knowledge Source Adapters in Project Genesis / Kavya."""

import asyncio
from genesis.research.adapters.base import IngestionStrategy
from genesis.research.adapters.hub import KnowledgeSourceHub, global_knowledge_hub


def test_knowledge_hub_registration():
    """Verify all 11 knowledge source adapters are registered in the hub."""
    hub = KnowledgeSourceHub()
    sources = hub.list_sources()
    names = {s.name for s in sources}

    expected = {
        "dbpedia",
        "gdelt",
        "openalex",
        "open_library",
        "wikidata",
        "wikisource",
        "wikiversity",
        "openstax",
        "iep",
        "europeana",
        "common_crawl",
    }
    assert expected.issubset(names)


def test_source_metadata_and_strategies():
    """Verify metadata reliability scores, licenses, and ingestion strategy classification."""
    # Bulk strategy sources
    bulk_sources = {s.name for s in global_knowledge_hub.list_sources(strategy=IngestionStrategy.BULK)}
    assert "openstax" in bulk_sources
    assert "common_crawl" in bulk_sources

    # API strategy sources
    api_sources = {s.name for s in global_knowledge_hub.list_sources(strategy=IngestionStrategy.API)}
    assert "dbpedia" in api_sources
    assert "openalex" in api_sources
    assert "wikidata" in api_sources
    assert "open_library" in api_sources

    # On-demand strategy sources
    ondemand_sources = {s.name for s in global_knowledge_hub.list_sources(strategy=IngestionStrategy.ON_DEMAND)}
    assert "gdelt" in ondemand_sources
    assert "iep" in ondemand_sources

    # Reliability scores check
    dbpedia = global_knowledge_hub.get_adapter("dbpedia")
    assert dbpedia.metadata.reliability_score >= 0.90


def test_iep_adapter_structure():
    """Verify IEP adapter constructs valid philosophical queries."""
    async def _run():
        iep = global_knowledge_hub.get_adapter("iep")
        items = await iep.search("epistemology", limit=1)
        assert len(items) == 1
        assert "iep.utm.edu/epistemology" in items[0].url
        assert items[0].reliability_score == 0.95

    asyncio.run(_run())


def test_openstax_adapter_structure():
    """Verify OpenStax adapter constructs textbook targets."""
    async def _run():
        openstax = global_knowledge_hub.get_adapter("openstax")
        text, title, url = await openstax.fetch("college-physics")
        assert "college physics" in title.lower()
        assert "openstax.org" in url

    asyncio.run(_run())
