"""Open Library Knowledge Adapter for Genesis / Ziya.

Connects to the Open Library REST API to query millions of book records,
authors, subjects, and links to full readable texts.
"""

from __future__ import annotations

from urllib.parse import quote_plus

import httpx

from .base import BaseKnowledgeAdapter, IngestionStrategy, SourceItem, SourceMetadata

BOT_USER_AGENT = "Genesis-Cognitive-Bot/2.0 (Academic Research; https://github.com/aura-genesis)"
DEFAULT_TIMEOUT = 8.0


class OpenLibraryAdapter(BaseKnowledgeAdapter):
    """Adapter for Open Library books, editions, and author bibliographies."""

    @property
    def metadata(self) -> SourceMetadata:
        return SourceMetadata(
            name="open_library",
            display_name="Open Library Book Catalog",
            category="books_literature",
            strategy=IngestionStrategy.API,
            reliability_score=0.92,
            license_type="CC0 / Open Data",
            base_url="https://openlibrary.org",
            description="Open, editable library catalog with millions of book records, author bios, and links to open texts.",
        )

    async def search(self, query: str, limit: int = 5) -> list[SourceItem]:
        """Search books and subjects using Open Library search API."""
        encoded = quote_plus(query.strip())
        url = f"https://openlibrary.org/search.json?q={encoded}&limit={limit}"
        headers = {"User-Agent": BOT_USER_AGENT, "Accept": "application/json"}

        items: list[SourceItem] = []
        try:
            async with httpx.AsyncClient(timeout=DEFAULT_TIMEOUT, headers=headers) as client:
                res = await client.get(url)
                if res.status_code == 200:
                    data = res.json()
                    docs = data.get("docs", [])
                    for d in docs:
                        work_key = d.get("key", "")  # e.g. /works/OL123W
                        title = d.get("title", "Untitled Book")
                        authors = ", ".join(d.get("author_name", [])[:3])
                        year = str(d.get("first_publish_year", ""))
                        subjects = d.get("subject", [])[:4]
                        first_sentence = d.get("first_sentence", [])
                        sentence_str = first_sentence[0] if first_sentence else ""

                        snippet = sentence_str or f"Subjects: {', '.join(subjects)}. Published {year}."

                        items.append(
                            SourceItem(
                                source_name="open_library",
                                identifier=work_key,
                                title=title,
                                url=f"https://openlibrary.org{work_key}",
                                snippet=snippet[:300],
                                author=authors,
                                published_date=year,
                                reliability_score=0.92,
                                raw_metadata={"subjects": subjects, "work_key": work_key},
                            )
                        )
        except Exception:
            pass
        return items

    async def fetch(self, identifier_or_url: str) -> tuple[str, str, str]:
        """Fetch book details and description from Open Library work endpoint."""
        work_key = identifier_or_url.strip()
        if "openlibrary.org" in work_key:
            work_key = work_key.split("openlibrary.org")[-1].split("?")[0]
        if not work_key.startswith("/works/"):
            work_key = f"/works/{work_key}"

        url = f"https://openlibrary.org{work_key}.json"
        headers = {"User-Agent": BOT_USER_AGENT, "Accept": "application/json"}

        try:
            async with httpx.AsyncClient(timeout=DEFAULT_TIMEOUT, headers=headers) as client:
                res = await client.get(url)
                if res.status_code == 200:
                    data = res.json()
                    title = data.get("title", work_key)
                    desc = data.get("description", "")
                    if isinstance(desc, dict):
                        desc = desc.get("value", "")
                    subjects = data.get("subjects", [])[:5]
                    sub_str = f" Subjects: {', '.join(subjects)}." if subjects else ""
                    text = f"{title}. {desc}{sub_str}".strip()
                    return text, title, f"https://openlibrary.org{work_key}"
        except Exception:
            pass

        return "", work_key, f"https://openlibrary.org{work_key}"
