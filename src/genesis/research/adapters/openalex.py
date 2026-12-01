"""OpenAlex Scholarly Literature Adapter for Genesis / Ziya.

Connects to the OpenAlex public catalog API to search and retrieve
scientific research papers, concepts, citations, and authors across all disciplines.
Free, open-access, zero API key required.
"""

from __future__ import annotations

from urllib.parse import quote_plus

import httpx

from .base import BaseKnowledgeAdapter, IngestionStrategy, SourceItem, SourceMetadata

BOT_USER_AGENT = "Genesis-Cognitive-Bot/2.0 (mailto:bot-admin@aura.local; Academic Research)"
DEFAULT_TIMEOUT = 8.0


class OpenAlexAdapter(BaseKnowledgeAdapter):
    """Adapter for OpenAlex open scholarly literature and research concepts."""

    @property
    def metadata(self) -> SourceMetadata:
        return SourceMetadata(
            name="openalex",
            display_name="OpenAlex Scholarly Catalog",
            category="academic_literature",
            strategy=IngestionStrategy.API,
            reliability_score=0.96,
            license_type="CC0 / Open Data",
            base_url="https://api.openalex.org",
            description="Open and complete catalog of the global research system: 250M+ scientific papers, authors, citations, and concepts.",
        )

    def _reconstruct_abstract(self, inverted_index: dict[str, list[int]]) -> str:
        """Reconstruct plain-text abstract from OpenAlex word inverted index."""
        if not inverted_index:
            return ""
        words_positions: list[tuple[int, str]] = []
        for word, positions in inverted_index.items():
            for pos in positions:
                words_positions.append((pos, word))
        words_positions.sort(key=lambda x: x[0])
        return " ".join(w for _, w in words_positions)

    async def search(self, query: str, limit: int = 5) -> list[SourceItem]:
        """Search academic papers using OpenAlex works endpoint."""
        encoded = quote_plus(query.strip())
        url = f"https://api.openalex.org/works?search={encoded}&per_page={limit}"
        headers = {"User-Agent": BOT_USER_AGENT, "Accept": "application/json"}

        items: list[SourceItem] = []
        try:
            async with httpx.AsyncClient(timeout=DEFAULT_TIMEOUT, headers=headers) as client:
                res = await client.get(url)
                if res.status_code == 200:
                    data = res.json()
                    results = data.get("results", [])
                    for r in results:
                        alex_id = r.get("id", "").split("/")[-1]
                        title = r.get("title") or r.get("display_name", "Scholarly Paper")
                        doi = r.get("doi") or r.get("id", "")
                        year = str(r.get("publication_year", ""))
                        cites = r.get("cited_by_count", 0)

                        authorships = r.get("authorships", [])
                        authors = ", ".join(
                            a.get("author", {}).get("display_name", "") for a in authorships[:3]
                        )

                        abstract_idx = r.get("abstract_inverted_index")
                        abstract = self._reconstruct_abstract(abstract_idx) if abstract_idx else ""

                        concepts = [c.get("display_name", "") for c in r.get("concepts", [])[:4]]

                        items.append(
                            SourceItem(
                                source_name="openalex",
                                identifier=alex_id,
                                title=title,
                                url=doi or f"https://openalex.org/{alex_id}",
                                snippet=abstract[:300] if abstract else f"Concepts: {', '.join(concepts)}. Published {year}.",
                                author=authors,
                                published_date=year,
                                reliability_score=0.96,
                                raw_metadata={"concepts": concepts, "cited_by_count": cites, "doi": doi},
                            )
                        )
        except Exception:
            pass
        return items

    async def fetch(self, identifier_or_url: str) -> tuple[str, str, str]:
        """Fetch title and substantive abstract with concepts from OpenAlex."""
        ident = identifier_or_url.strip()
        if "openalex.org/" in ident:
            ident = ident.split("openalex.org/")[-1].split("?")[0]

        url = f"https://api.openalex.org/works/{ident}"
        headers = {"User-Agent": BOT_USER_AGENT, "Accept": "application/json"}

        try:
            async with httpx.AsyncClient(timeout=DEFAULT_TIMEOUT, headers=headers) as client:
                res = await client.get(url)
                if res.status_code == 200:
                    r = res.json()
                    title = r.get("title") or r.get("display_name", ident)
                    abstract_idx = r.get("abstract_inverted_index")
                    abstract = self._reconstruct_abstract(abstract_idx) if abstract_idx else ""
                    concepts = [c.get("display_name", "") for c in r.get("concepts", [])[:5]]
                    concept_str = f" Core concepts: {', '.join(concepts)}." if concepts else ""
                    substantive_text = f"{title}. {abstract}{concept_str}".strip()
                    canonical_url = r.get("doi") or f"https://openalex.org/{ident}"
                    return substantive_text, title, canonical_url
        except Exception:
            pass

        return "", ident, f"https://openalex.org/{ident}"
