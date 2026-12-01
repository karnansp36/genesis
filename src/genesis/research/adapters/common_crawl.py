"""Common Crawl Knowledge Adapter for Genesis / Ziya.

Provides targeted access to Common Crawl web crawl indices (CDX API)
and open WET (extracted plain text) corpus slices.
"""

from __future__ import annotations

import re

import httpx

from .base import BaseKnowledgeAdapter, IngestionStrategy, SourceItem, SourceMetadata

BOT_USER_AGENT = "Genesis-Cognitive-Bot/2.0 (Academic Research; https://github.com/aura-genesis)"
DEFAULT_TIMEOUT = 10.0


class CommonCrawlAdapter(BaseKnowledgeAdapter):
    """Adapter for Common Crawl open public web archives and WET extracts."""

    @property
    def metadata(self) -> SourceMetadata:
        return SourceMetadata(
            name="common_crawl",
            display_name="Common Crawl Web Archive",
            category="web_crawl_corpus",
            strategy=IngestionStrategy.BULK,
            reliability_score=0.78,
            license_type="Public Open Web Archive",
            base_url="https://commoncrawl.org",
            description="Petabyte-scale public web crawl archives containing billions of web pages and extracted text documents.",
        )

    async def search(self, query: str, limit: int = 5) -> list[SourceItem]:
        """Search recent Common Crawl index (CDX API) for crawled domain pages."""
        clean_domain = query.strip().lower()
        if " " in clean_domain:
            clean_domain = clean_domain.split()[0]
        if not clean_domain.endswith((".org", ".edu", ".gov", ".com", ".net", ".io")):
            clean_domain = f"*.{clean_domain}.org"

        # Query latest CDX index
        cdx_url = (
            f"https://index.commoncrawl.org/CC-MAIN-2024-10-index?"
            f"url={clean_domain}&output=json&limit={limit}"
        )
        headers = {"User-Agent": BOT_USER_AGENT, "Accept": "application/json"}

        items: list[SourceItem] = []
        try:
            async with httpx.AsyncClient(timeout=DEFAULT_TIMEOUT, headers=headers) as client:
                res = await client.get(cdx_url)
                if res.status_code == 200:
                    lines = res.text.strip().split("\n")
                    import json
                    for line in lines:
                        if not line:
                            continue
                        record = json.loads(line)
                        page_url = record.get("url", "")
                        timestamp = record.get("timestamp", "")
                        filename = record.get("filename", "")
                        items.append(
                            SourceItem(
                                source_name="common_crawl",
                                identifier=page_url,
                                title=f"Common Crawl Snapshot: {page_url}",
                                url=page_url,
                                snippet=f"Crawled web snapshot from {timestamp} in archive chunk {filename[:40]}...",
                                published_date=timestamp[:8],
                                reliability_score=0.78,
                                raw_metadata={"archive_chunk": filename, "timestamp": timestamp},
                            )
                        )
        except Exception:
            pass
        return items

    async def fetch(self, identifier_or_url: str) -> tuple[str, str, str]:
        """Fetch substantive text from the snapshot URL directly using our polite cleaner."""
        from genesis.research.cleaner import filter_clean_sentences

        target_url = identifier_or_url.strip()
        headers = {"User-Agent": BOT_USER_AGENT, "Accept": "text/html,text/plain,*/*"}
        title = "Common Crawl Snapshot"

        try:
            async with httpx.AsyncClient(timeout=DEFAULT_TIMEOUT, headers=headers) as client:
                res = await client.get(target_url, follow_redirects=True)
                if res.status_code == 200:
                    raw_html = res.text
                    t_match = re.search(r"<title[^>]*>(.*?)</title>", raw_html, re.IGNORECASE)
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
                    substantive = ". ".join(clean_sentences[:15])
                    return substantive, title, target_url
        except Exception:
            pass

        return "", title, target_url
