"""Wikimedia Family Knowledge Adapter for Genesis / Ziya.

Expands Wikimedia knowledge ingestion across:
1. Wikisource: Historical original sources, speeches, essays, and public domain literature.
2. Wikiversity: Educational course outlines, tutorials, and learning modules.
3. Wikidata: Structured multilingual entities, identifiers, and cross-ontology links.
"""

from __future__ import annotations

from urllib.parse import quote_plus

import httpx

from .base import BaseKnowledgeAdapter, IngestionStrategy, SourceItem, SourceMetadata

BOT_USER_AGENT = "Genesis-Cognitive-Bot/2.0 (Academic Research; https://github.com/aura-genesis)"
DEFAULT_TIMEOUT = 8.0


class WikisourceAdapter(BaseKnowledgeAdapter):
    """Adapter for Wikisource original historical documents and literature."""

    @property
    def metadata(self) -> SourceMetadata:
        return SourceMetadata(
            name="wikisource",
            display_name="Wikisource Historical Documents",
            category="historical_documents",
            strategy=IngestionStrategy.API,
            reliability_score=0.94,
            license_type="CC BY-SA / Public Domain",
            base_url="https://en.wikisource.org",
            description="Free library of source texts, historical documents, speeches, philosophical essays, and translations.",
        )

    async def search(self, query: str, limit: int = 5) -> list[SourceItem]:
        encoded = quote_plus(query.strip())
        url = f"https://en.wikisource.org/w/api.php?action=opensearch&search={encoded}&limit={limit}&format=json"
        headers = {"User-Agent": BOT_USER_AGENT}

        items: list[SourceItem] = []
        try:
            async with httpx.AsyncClient(timeout=DEFAULT_TIMEOUT, headers=headers) as client:
                res = await client.get(url)
                if res.status_code == 200:
                    data = res.json()
                    titles = data[1] if len(data) > 1 else []
                    snippets = data[2] if len(data) > 2 else []
                    urls = data[3] if len(data) > 3 else []
                    for t, s, u in zip(titles, snippets, urls):
                        items.append(
                            SourceItem(
                                source_name="wikisource",
                                identifier=t,
                                title=t,
                                url=u,
                                snippet=s[:300] if s else f"Wikisource historical document: {t}",
                                reliability_score=0.94,
                            )
                        )
        except Exception:
            pass
        return items

    async def fetch(self, identifier_or_url: str) -> tuple[str, str, str]:
        title = identifier_or_url.strip()
        if "wikisource.org/wiki/" in title:
            title = title.split("wikisource.org/wiki/")[1].split("?")[0].replace("_", " ")

        encoded = quote_plus(title)
        url = f"https://en.wikisource.org/w/api.php?action=query&prop=extracts&exintro=1&explaintext=1&titles={encoded}&format=json"
        headers = {"User-Agent": BOT_USER_AGENT}

        try:
            async with httpx.AsyncClient(timeout=DEFAULT_TIMEOUT, headers=headers) as client:
                res = await client.get(url)
                if res.status_code == 200:
                    data = res.json()
                    pages = data.get("query", {}).get("pages", {})
                    for _, page in pages.items():
                        extract = page.get("extract", "")
                        p_title = page.get("title", title)
                        if extract:
                            return extract, p_title, f"https://en.wikisource.org/wiki/{encoded}"
        except Exception:
            pass
        return "", title, f"https://en.wikisource.org/wiki/{encoded}"


class WikiversityAdapter(BaseKnowledgeAdapter):
    """Adapter for Wikiversity educational curricula and learning resources."""

    @property
    def metadata(self) -> SourceMetadata:
        return SourceMetadata(
            name="wikiversity",
            display_name="Wikiversity Educational Resources",
            category="educational_materials",
            strategy=IngestionStrategy.API,
            reliability_score=0.91,
            license_type="CC BY-SA 3.0",
            base_url="https://en.wikiversity.org",
            description="Open educational learning projects, tutorials, study guides, and research courses.",
        )

    async def search(self, query: str, limit: int = 5) -> list[SourceItem]:
        encoded = quote_plus(query.strip())
        url = f"https://en.wikiversity.org/w/api.php?action=opensearch&search={encoded}&limit={limit}&format=json"
        headers = {"User-Agent": BOT_USER_AGENT}

        items: list[SourceItem] = []
        try:
            async with httpx.AsyncClient(timeout=DEFAULT_TIMEOUT, headers=headers) as client:
                res = await client.get(url)
                if res.status_code == 200:
                    data = res.json()
                    titles = data[1] if len(data) > 1 else []
                    snippets = data[2] if len(data) > 2 else []
                    urls = data[3] if len(data) > 3 else []
                    for t, s, u in zip(titles, snippets, urls):
                        items.append(
                            SourceItem(
                                source_name="wikiversity",
                                identifier=t,
                                title=t,
                                url=u,
                                snippet=s[:300] if s else f"Wikiversity learning course: {t}",
                                reliability_score=0.91,
                            )
                        )
        except Exception:
            pass
        return items

    async def fetch(self, identifier_or_url: str) -> tuple[str, str, str]:
        title = identifier_or_url.strip()
        if "wikiversity.org/wiki/" in title:
            title = title.split("wikiversity.org/wiki/")[1].split("?")[0].replace("_", " ")

        encoded = quote_plus(title)
        url = f"https://en.wikiversity.org/w/api.php?action=query&prop=extracts&exintro=1&explaintext=1&titles={encoded}&format=json"
        headers = {"User-Agent": BOT_USER_AGENT}

        try:
            async with httpx.AsyncClient(timeout=DEFAULT_TIMEOUT, headers=headers) as client:
                res = await client.get(url)
                if res.status_code == 200:
                    data = res.json()
                    pages = data.get("query", {}).get("pages", {})
                    for _, page in pages.items():
                        extract = page.get("extract", "")
                        p_title = page.get("title", title)
                        if extract:
                            return extract, p_title, f"https://en.wikiversity.org/wiki/{encoded}"
        except Exception:
            pass
        return "", title, f"https://en.wikiversity.org/wiki/{encoded}"


class WikidataAdapter(BaseKnowledgeAdapter):
    """Adapter for Wikidata linked open data knowledge graph."""

    @property
    def metadata(self) -> SourceMetadata:
        return SourceMetadata(
            name="wikidata",
            display_name="Wikidata Knowledge Graph",
            category="structured_knowledge",
            strategy=IngestionStrategy.API,
            reliability_score=0.97,
            license_type="CC0 Public Domain",
            base_url="https://www.wikidata.org",
            description="Collaborative linked knowledge base structured as entities, claims, identifiers, and factual relationships.",
        )

    async def search(self, query: str, limit: int = 5) -> list[SourceItem]:
        encoded = quote_plus(query.strip())
        url = f"https://www.wikidata.org/w/api.php?action=wbsearchentities&search={encoded}&language=en&limit={limit}&format=json"
        headers = {"User-Agent": BOT_USER_AGENT}

        items: list[SourceItem] = []
        try:
            async with httpx.AsyncClient(timeout=DEFAULT_TIMEOUT, headers=headers) as client:
                res = await client.get(url)
                if res.status_code == 200:
                    data = res.json()
                    for r in data.get("search", []):
                        qid = r.get("id", "")
                        label = r.get("label", qid)
                        desc = r.get("description", "")
                        items.append(
                            SourceItem(
                                source_name="wikidata",
                                identifier=qid,
                                title=label,
                                url=f"https://www.wikidata.org/wiki/{qid}",
                                snippet=f"{label}: {desc}" if desc else label,
                                reliability_score=0.97,
                                raw_metadata={"qid": qid, "description": desc},
                            )
                        )
        except Exception:
            pass
        return items

    async def fetch(self, identifier_or_url: str) -> tuple[str, str, str]:
        qid = identifier_or_url.strip()
        if "wikidata.org/wiki/" in qid:
            qid = qid.split("wikidata.org/wiki/")[1].split("?")[0]

        url = f"https://www.wikidata.org/wiki/Special:EntityData/{qid}.json"
        headers = {"User-Agent": BOT_USER_AGENT}

        try:
            async with httpx.AsyncClient(timeout=DEFAULT_TIMEOUT, headers=headers) as client:
                res = await client.get(url)
                if res.status_code == 200:
                    data = res.json()
                    entity = data.get("entities", {}).get(qid, {})
                    labels = entity.get("labels", {}).get("en", {}).get("value", qid)
                    desc = entity.get("descriptions", {}).get("en", {}).get("value", "")
                    aliases = [a.get("value") for a in entity.get("aliases", {}).get("en", [])[:4]]
                    alias_str = f" (also known as {', '.join(aliases)})" if aliases else ""
                    text = f"{labels}{alias_str}: {desc}."
                    return text, labels, f"https://www.wikidata.org/wiki/{qid}"
        except Exception:
            pass
        return "", qid, f"https://www.wikidata.org/wiki/{qid}"
