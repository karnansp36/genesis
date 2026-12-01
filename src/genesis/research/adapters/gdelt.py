"""GDELT Project Knowledge Adapter for Genesis / Ziya.

Connects to the GDELT 2.0 DOC API to monitor global news, events,
multilingual discourse, and real-time happenings worldwide.
"""

from __future__ import annotations

import re
from urllib.parse import quote_plus

import httpx

from .base import BaseKnowledgeAdapter, IngestionStrategy, SourceItem, SourceMetadata

BOT_USER_AGENT = "Genesis-Cognitive-Bot/2.0 (Academic Research; https://github.com/aura-genesis)"
DEFAULT_TIMEOUT = 8.0


class GDELTAdapter(BaseKnowledgeAdapter):
    """Adapter for GDELT (Global Database of Events, Language, and Tone)."""

    @property
    def metadata(self) -> SourceMetadata:
        return SourceMetadata(
            name="gdelt",
            display_name="GDELT Project Global News & Events",
            category="global_events_news",
            strategy=IngestionStrategy.ON_DEMAND,
            reliability_score=0.85,
            license_type="Open Data / Public Domain",
            base_url="https://api.gdeltproject.org",
            description="Real-time and historical global event monitoring across 100+ languages, people, organizations, and news.",
        )

    async def search(self, query: str, limit: int = 5) -> list[SourceItem]:
        """Search global events and articles using GDELT 2.0 DOC API."""
        encoded = quote_plus(query.strip())
        url = (
            f"https://api.gdeltproject.org/api/v2/doc/doc?"
            f"query={encoded}&mode=artlist&maxrecords={limit}&format=json&sort=DateDesc"
        )
        headers = {"User-Agent": BOT_USER_AGENT, "Accept": "application/json"}

        items: list[SourceItem] = []
        try:
            async with httpx.AsyncClient(timeout=DEFAULT_TIMEOUT, headers=headers) as client:
                res = await client.get(url)
                if res.status_code == 200:
                    data = res.json()
                    articles = data.get("articles", [])
                    for a in articles:
                        art_url = a.get("url", "")
                        title = a.get("title", "")
                        date_str = a.get("seendate", "")
                        domain = a.get("domain", "")
                        lang = a.get("language", "English")

                        items.append(
                            SourceItem(
                                source_name="gdelt",
                                identifier=art_url,
                                title=title,
                                url=art_url,
                                snippet=f"Reported by {domain} on {date_str}. Topic: {query}.",
                                published_date=date_str,
                                language=lang,
                                reliability_score=0.85,
                                raw_metadata={"source_domain": domain, "language": lang},
                            )
                        )
        except Exception:
            pass
        return items

    async def fetch(self, identifier_or_url: str) -> tuple[str, str, str]:
        """Fetch article content directly from target news URL."""
        from genesis.research.cleaner import filter_clean_sentences

        target_url = identifier_or_url.strip()
        headers = {"User-Agent": BOT_USER_AGENT, "Accept": "text/html,text/plain,*/*"}
        title = "GDELT Event Report"

        try:
            async with httpx.AsyncClient(timeout=DEFAULT_TIMEOUT, headers=headers) as client:
                res = await client.get(target_url, follow_redirects=True)
                if res.status_code == 200:
                    raw_html = res.text
                    t_match = re.search(r"<title[^>]*>(.*?)</title>", raw_html, re.IGNORECASE | re.DOTALL)
                    if t_match:
                        title = re.sub(r"\s+", " ", t_match.group(1)).strip()

                    clean_html = re.sub(
                        r"<(script|style|nav|footer|header|aside)[^>]*>.*?</\1>",
                        " ",
                        raw_html,
                        flags=re.IGNORECASE | re.DOTALL,
                    )
                    clean_text = re.sub(r"<[^>]+>", " ", clean_html)
                    clean_sentences = filter_clean_sentences(clean_text)
                    substantive_text = ". ".join(clean_sentences[:15])
                    return substantive_text, title, target_url
        except Exception:
            pass

        return "", title, target_url
