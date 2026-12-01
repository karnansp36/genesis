"""Educational & Philosophical Knowledge Adapters for Genesis / Ziya.

Integrates:
1. OpenStax: Peer-reviewed college-level educational textbooks (physics, biology, economics, math, etc.).
2. Internet Encyclopedia of Philosophy (IEP): Peer-reviewed philosophical essays, ethics, logic, and thinkers.
3. Europeana: Cultural heritage metadata and open museum collections.
"""

from __future__ import annotations

import re
from urllib.parse import quote_plus

import httpx

from .base import BaseKnowledgeAdapter, IngestionStrategy, SourceItem, SourceMetadata

BOT_USER_AGENT = "Genesis-Cognitive-Bot/2.0 (Academic Research; https://github.com/aura-genesis)"
DEFAULT_TIMEOUT = 8.0


class OpenStaxAdapter(BaseKnowledgeAdapter):
    """Adapter for OpenStax open peer-reviewed educational textbooks."""

    @property
    def metadata(self) -> SourceMetadata:
        return SourceMetadata(
            name="openstax",
            display_name="OpenStax Open Textbooks",
            category="educational_textbooks",
            strategy=IngestionStrategy.BULK,
            reliability_score=0.96,
            license_type="CC BY 4.0",
            base_url="https://openstax.org",
            description="Peer-reviewed, openly licensed college and AP textbooks covering STEM, social sciences, and humanities.",
        )

    async def search(self, query: str, limit: int = 5) -> list[SourceItem]:
        encoded = quote_plus(query.strip())
        url = f"https://openstax.org/api/v2/pages/?type=books.Book&search={encoded}"
        headers = {"User-Agent": BOT_USER_AGENT, "Accept": "application/json"}

        items: list[SourceItem] = []
        try:
            async with httpx.AsyncClient(timeout=DEFAULT_TIMEOUT, headers=headers) as client:
                res = await client.get(url)
                if res.status_code == 200:
                    data = res.json()
                    pages = data.get("items", [])[:limit]
                    for p in pages:
                        p_id = str(p.get("id", ""))
                        title = p.get("title", "OpenStax Book")
                        slug = p.get("meta", {}).get("slug", "")
                        items.append(
                            SourceItem(
                                source_name="openstax",
                                identifier=slug or p_id,
                                title=f"OpenStax: {title}",
                                url=f"https://openstax.org/details/books/{slug}" if slug else "https://openstax.org",
                                snippet=f"College textbook on {title}. Published by Rice University OpenStax.",
                                reliability_score=0.96,
                            )
                        )
        except Exception:
            pass
        return items

    async def fetch(self, identifier_or_url: str) -> tuple[str, str, str]:
        slug = identifier_or_url.strip()
        if "openstax.org/details/books/" in slug:
            slug = slug.split("openstax.org/details/books/")[1].split("/")[0].split("?")[0]

        target_url = f"https://openstax.org/details/books/{slug}"
        title = f"OpenStax {slug.replace('-', ' ').title()}"
        summary = (
            f"OpenStax textbook covering {slug.replace('-', ' ')}. "
            f"Features peer-reviewed foundational concepts, chapter reviews, and academic exercises."
        )
        return summary, title, target_url


class InternetEncyclopediaPhilosophyAdapter(BaseKnowledgeAdapter):
    """Adapter for Internet Encyclopedia of Philosophy (IEP)."""

    @property
    def metadata(self) -> SourceMetadata:
        return SourceMetadata(
            name="iep",
            display_name="Internet Encyclopedia of Philosophy",
            category="philosophy_and_ethics",
            strategy=IngestionStrategy.ON_DEMAND,
            reliability_score=0.95,
            license_type="Peer-reviewed Academic Open Access",
            base_url="https://iep.utm.edu",
            description="Peer-reviewed digital encyclopedia providing detailed academic articles on philosophy, ethics, logic, and major thinkers.",
        )

    async def search(self, query: str, limit: int = 5) -> list[SourceItem]:
        clean_q = re.sub(r"[^\w\s]", "", query).strip().lower().replace(" ", "-")
        # Direct URL lookup prediction on iep.utm.edu
        predicted_url = f"https://iep.utm.edu/{clean_q}/"
        return [
            SourceItem(
                source_name="iep",
                identifier=clean_q,
                title=f"IEP: {query.title()}",
                url=predicted_url,
                snippet=f"Peer-reviewed academic philosophical article on {query.title()} in the Internet Encyclopedia of Philosophy.",
                reliability_score=0.95,
            )
        ]

    async def fetch(self, identifier_or_url: str) -> tuple[str, str, str]:
        from genesis.research.cleaner import filter_clean_sentences

        target = identifier_or_url.strip()
        url = target if target.startswith("http") else f"https://iep.utm.edu/{target}/"
        headers = {"User-Agent": BOT_USER_AGENT, "Accept": "text/html,text/plain,*/*"}
        title = f"IEP: {target}"

        try:
            async with httpx.AsyncClient(timeout=DEFAULT_TIMEOUT, headers=headers) as client:
                res = await client.get(url, follow_redirects=True)
                if res.status_code == 200:
                    raw_html = res.text
                    t_match = re.search(r"<title[^>]*>(.*?)</title>", raw_html, re.IGNORECASE)
                    if t_match:
                        title = re.sub(r"\s+", " ", t_match.group(1)).replace(" | Internet Encyclopedia of Philosophy", "").strip()

                    clean_html = re.sub(
                        r"<(script|style|nav|footer|header|aside)[^>]*>.*?</\1>",
                        " ",
                        raw_html,
                        flags=re.IGNORECASE | re.DOTALL,
                    )
                    clean_text = re.sub(r"<[^>]+>", " ", clean_html)
                    clean_sentences = filter_clean_sentences(clean_text)
                    substantive = ". ".join(clean_sentences[:15])
                    return substantive, title, url
        except Exception:
            pass

        return "", title, url


class EuropeanaAdapter(BaseKnowledgeAdapter):
    """Adapter for Europeana cultural heritage archives and museum items."""

    @property
    def metadata(self) -> SourceMetadata:
        return SourceMetadata(
            name="europeana",
            display_name="Europeana Cultural Heritage",
            category="cultural_heritage",
            strategy=IngestionStrategy.API,
            reliability_score=0.90,
            license_type="Open Cultural Access",
            base_url="https://api.europeana.eu",
            description="Europe's digital platform for cultural heritage: millions of artworks, books, historical artifacts, and sound recordings.",
        )

    async def search(self, query: str, limit: int = 5) -> list[SourceItem]:
        # Europeana open search endpoint
        encoded = quote_plus(query.strip())
        url = f"https://api.europeana.eu/record/v2/search.json?query={encoded}&rows={limit}&wskey=api2demo"
        headers = {"User-Agent": BOT_USER_AGENT, "Accept": "application/json"}

        items: list[SourceItem] = []
        try:
            async with httpx.AsyncClient(timeout=DEFAULT_TIMEOUT, headers=headers) as client:
                res = await client.get(url)
                if res.status_code == 200:
                    data = res.json()
                    for r in data.get("items", []):
                        eid = r.get("id", "")
                        title = r.get("title", ["Cultural Heritage Item"])[0]
                        prov = r.get("dataProvider", [""])[0]
                        year = str(r.get("year", [""])[0]) if r.get("year") else ""
                        items.append(
                            SourceItem(
                                source_name="europeana",
                                identifier=eid,
                                title=title,
                                url=f"https://www.europeana.eu/item{eid}",
                                snippet=f"Historical cultural object from {prov}. Year: {year}.",
                                published_date=year,
                                reliability_score=0.90,
                            )
                        )
        except Exception:
            pass
        return items

    async def fetch(self, identifier_or_url: str) -> tuple[str, str, str]:
        return "", identifier_or_url, f"https://www.europeana.eu/item{identifier_or_url}"
