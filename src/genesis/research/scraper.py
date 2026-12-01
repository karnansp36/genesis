"""Universal Web Scraper for Genesis / Ziya.

Provides a unified, multi-backend scraping interface that converts any web page
into clean Markdown, plain text, links, and structured JSON based on user
questions, research queries, or autonomous task requirements.

Backends (selected automatically or via ``mode``):
- ``crawl4ai``: Self-hosted JS-rendered crawling & Markdown (if installed).
- ``playwright``: Headless browser automation for dynamic SPAs (if installed).
- ``firecrawl``: Firecrawl REST API (if ``FIRECRAWL_API_KEY`` is set).
- ``httpx``: Fast async HTTP + pure-Python HTML-to-Markdown fallback (always available).
"""

from __future__ import annotations

import asyncio
from html.parser import HTMLParser
import json
import logging
import os
import re
import time
from typing import Any
from urllib.parse import urljoin, urlparse

import httpx
from pydantic import BaseModel, Field

from genesis.research.cleaner import filter_clean_sentences

logger = logging.getLogger("genesis.research.scraper")

DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (compatible; Genesis-Cognitive-Scraper/2.0; +https://github.com/aura-genesis)"
)
URL_PATTERN = re.compile(r"https?://[^\s<>\"'\)\]]+", re.IGNORECASE)
_SKIP_TAGS = {"script", "style", "noscript", "svg", "iframe", "template"}


class ScrapeResult(BaseModel):
    """Structured output of a single web scrape operation."""

    url: str
    title: str = ""
    markdown: str = ""
    text: str = ""
    clean_sentences: list[str] = Field(default_factory=list)
    links: list[str] = Field(default_factory=list)
    structured_data: dict[str, Any] = Field(default_factory=dict)
    backend_used: str = "httpx"
    status_code: int = 0
    success: bool = False
    error: str | None = None
    elapsed_ms: float = 0.0


class _HTMLToMarkdownParser(HTMLParser):
    """Zero-dependency HTML -> Markdown & metadata extractor."""

    def __init__(self, base_url: str) -> None:
        super().__init__(convert_charrefs=True)
        self.base_url = base_url
        self._skip_depth = 0
        self._chunks: list[str] = []
        self._in_title = False
        self._title_parts: list[str] = []
        self._in_link_href: str | None = None
        self._link_text: list[str] = []
        self._in_code = False
        self.links: list[str] = []
        self.meta: dict[str, str] = {}
        self.json_ld: list[Any] = []
        self._in_json_ld = False
        self._json_ld_parts: list[str] = []
        self.headings: list[str] = []
        self._in_heading = False
        self._heading_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}

        if tag == "script" and attr_map.get("type", "").lower() == "application/ld+json":
            self._in_json_ld = True
            self._json_ld_parts = []
            return

        if tag in _SKIP_TAGS:
            self._skip_depth += 1
            return

        if tag == "meta":
            key = attr_map.get("name") or attr_map.get("property") or ""
            val = attr_map.get("content", "").strip()
            if key and val:
                self.meta[key.lower()] = val
            return

        if self._skip_depth > 0:
            return

        if tag == "title":
            self._in_title = True
        elif tag in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            level = int(tag[1])
            self._chunks.append(f"\n\n{'#' * level} ")
            self._in_heading = True
            self._heading_parts = []
        elif tag in {"p", "div", "section", "article", "blockquote"}:
            self._chunks.append("\n\n")
        elif tag == "br":
            self._chunks.append("\n")
        elif tag == "li":
            self._chunks.append("\n- ")
        elif tag == "tr":
            self._chunks.append("\n| ")
        elif tag in {"td", "th"}:
            self._chunks.append(" ")
        elif tag == "pre":
            self._chunks.append("\n```\n")
            self._in_code = True
        elif tag == "code" and not self._in_code:
            self._chunks.append("`")
        elif tag == "a":
            href = attr_map.get("href", "").strip()
            if href and not href.startswith(("#", "javascript:", "mailto:")):
                abs_url = urljoin(self.base_url, href)
                if abs_url not in self.links:
                    self.links.append(abs_url)
                self._in_link_href = abs_url
                self._link_text = []

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag == "script" and self._in_json_ld:
            self._in_json_ld = False
            raw = "".join(self._json_ld_parts).strip()
            if raw:
                try:
                    self.json_ld.append(json.loads(raw))
                except json.JSONDecodeError:
                    pass
            return

        if tag in _SKIP_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
            return

        if self._skip_depth > 0:
            return

        if tag == "title":
            self._in_title = False
        elif tag in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            if self._in_heading:
                h_text = " ".join("".join(self._heading_parts).split())
                if h_text:
                    self.headings.append(h_text)
                self._in_heading = False
            self._chunks.append("\n")
        elif tag in {"td", "th"}:
            self._chunks.append(" |")
        elif tag == "pre":
            self._chunks.append("\n```\n")
            self._in_code = False
        elif tag == "code" and not self._in_code:
            self._chunks.append("`")
        elif tag == "a" and self._in_link_href is not None:
            label = " ".join("".join(self._link_text).split())
            if label:
                self._chunks.append(f"[{label}]({self._in_link_href})")
            self._in_link_href = None
            self._link_text = []

    def handle_data(self, data: str) -> None:
        if self._in_json_ld:
            self._json_ld_parts.append(data)
            return
        if self._skip_depth > 0:
            return
        if self._in_title:
            self._title_parts.append(data)
            return
        if self._in_heading:
            self._heading_parts.append(data)
        if self._in_link_href is not None:
            self._link_text.append(data)
            return
        self._chunks.append(data)

    def get_title(self) -> str:
        return " ".join("".join(self._title_parts).split())

    def get_markdown(self) -> str:
        raw = "".join(self._chunks)
        lines = [line.rstrip() for line in raw.splitlines()]
        collapsed = "\n".join(lines)
        collapsed = re.sub(r"\n{3,}", "\n\n", collapsed)
        return collapsed.strip()


def html_to_markdown(html: str, base_url: str = "") -> tuple[str, str, list[str], dict[str, Any]]:
    """Convert raw HTML into (title, markdown, links, structured_data)."""
    parser = _HTMLToMarkdownParser(base_url=base_url)
    parser.feed(html)
    parser.close()
    title = parser.get_title() or parser.meta.get("og:title", "")
    markdown = parser.get_markdown()
    structured: dict[str, Any] = {}
    if parser.meta:
        structured["meta"] = parser.meta
    if parser.headings:
        structured["headings"] = parser.headings[:30]
    if parser.json_ld:
        structured["json_ld"] = parser.json_ld[:10]
    return title, markdown, parser.links, structured


def extract_urls_from_text(text: str) -> list[str]:
    """Extract unique HTTP(S) URLs from arbitrary user input."""
    seen: list[str] = []
    for match in URL_PATTERN.findall(text or ""):
        clean = match.rstrip(".,;:!?")
        if clean not in seen:
            seen.append(clean)
    return seen


def _markdown_to_plain_text(markdown: str) -> str:
    text = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", markdown)
    text = re.sub(r"^#{1,6}\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"`{1,3}", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


class UniversalWebScraper:
    """Multi-backend web scraper supporting Crawl4AI, Playwright, Firecrawl, and httpx."""

    def __init__(self, timeout: float = 15.0, max_chars: int = 20000) -> None:
        self.timeout = timeout
        self.max_chars = max_chars

    @staticmethod
    def available_backends() -> list[str]:
        """Return list of currently available scraping backends."""
        backends = ["httpx"]
        for pkg in ("crawl4ai", "playwright"):
            try:
                __import__(pkg)
                backends.insert(0, pkg)
            except ImportError:
                pass
        if os.environ.get("FIRECRAWL_API_KEY"):
            backends.insert(0, "firecrawl")
        return backends

    async def scrape_url(
        self,
        url: str,
        *,
        mode: str = "auto",
        extract_fields: list[str] | None = None,
        timeout: float | None = None,
    ) -> ScrapeResult:
        """Scrape a single URL using the selected or best available backend."""
        start = time.perf_counter()
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            return ScrapeResult(
                url=url,
                success=False,
                error="Invalid URL: must start with http:// or https://",
            )

        effective_timeout = timeout or self.timeout
        backends = self._resolve_backend_order(mode)
        last_error = "No scraping backend succeeded"

        for backend in backends:
            try:
                if backend == "firecrawl":
                    res = await self._scrape_firecrawl(url, effective_timeout)
                elif backend == "crawl4ai":
                    res = await self._scrape_crawl4ai(url, effective_timeout)
                elif backend == "playwright":
                    res = await self._scrape_playwright(url, effective_timeout)
                else:
                    res = await self._scrape_httpx(url, effective_timeout)

                if res.success:
                    res.elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
                    if extract_fields:
                        res.structured_data["extracted_fields"] = self._extract_fields(
                            res, extract_fields
                        )
                    return res
                last_error = res.error or last_error
            except Exception as exc:
                last_error = str(exc)
                logger.debug("Backend %s failed for %s: %s", backend, url, exc)

        return ScrapeResult(
            url=url,
            success=False,
            error=last_error,
            elapsed_ms=round((time.perf_counter() - start) * 1000.0, 2),
        )

    def scrape_url_sync(
        self,
        url: str,
        *,
        mode: str = "auto",
        extract_fields: list[str] | None = None,
        timeout: float | None = None,
    ) -> ScrapeResult:
        """Synchronous wrapper around :meth:`scrape_url`."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(
                self.scrape_url(url, mode=mode, extract_fields=extract_fields, timeout=timeout)
            )
        # Fallback if called inside an already-running event loop
        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            fut = pool.submit(
                asyncio.run,
                self.scrape_url(url, mode=mode, extract_fields=extract_fields, timeout=timeout),
            )
            return fut.result(timeout=(timeout or self.timeout) + 5.0)

    async def scrape_for_query(
        self,
        query: str,
        *,
        max_urls: int = 3,
        mode: str = "auto",
        extract_fields: list[str] | None = None,
    ) -> list[ScrapeResult]:
        """Discover URLs for a user query/requirement and scrape their full content."""
        direct_urls = extract_urls_from_text(query)
        target_urls: list[str] = list(direct_urls)

        if len(target_urls) < max_urls:
            discovered = await asyncio.to_thread(self._search_urls, query, max_urls)
            for u in discovered:
                if u not in target_urls:
                    target_urls.append(u)
                if len(target_urls) >= max_urls:
                    break

        if not target_urls:
            return []

        tasks = [
            self.scrape_url(u, mode=mode, extract_fields=extract_fields)
            for u in target_urls[:max_urls]
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        out: list[ScrapeResult] = []
        for u, item in zip(target_urls[:max_urls], results, strict=False):
            if isinstance(item, ScrapeResult):
                out.append(item)
            else:
                out.append(ScrapeResult(url=u, success=False, error=str(item)))
        return out

    async def crawl_site(
        self,
        start_url: str,
        *,
        max_pages: int = 5,
        same_domain: bool = True,
        mode: str = "auto",
    ) -> list[ScrapeResult]:
        """Breadth-first crawl starting from ``start_url`` up to ``max_pages``."""
        root_host = urlparse(start_url).netloc
        visited: set[str] = set()
        queue: list[str] = [start_url]
        results: list[ScrapeResult] = []

        while queue and len(results) < max_pages:
            url = queue.pop(0)
            if url in visited:
                continue
            visited.add(url)

            res = await self.scrape_url(url, mode=mode)
            results.append(res)
            if not res.success:
                continue

            for link in res.links:
                if link in visited or link in queue:
                    continue
                if same_domain and urlparse(link).netloc != root_host:
                    continue
                queue.append(link)

        return results

    def _resolve_backend_order(self, mode: str) -> list[str]:
        mode_norm = (mode or "auto").strip().lower()
        if mode_norm in {"httpx", "crawl4ai", "playwright", "firecrawl"}:
            return [mode_norm] if mode_norm == "httpx" else [mode_norm, "httpx"]
        return self.available_backends()

    def _search_urls(self, query: str, max_urls: int) -> list[str]:
        try:
            from ddgs import DDGS
        except ImportError:
            return []

        urls: list[str] = []
        try:
            results = DDGS().text(query, max_results=max_urls * 2)
            for item in results:
                href = item.get("href") or item.get("link") or ""
                if href.startswith("http") and href not in urls:
                    urls.append(href)
                if len(urls) >= max_urls:
                    break
        except Exception as exc:
            logger.debug("URL discovery failed for %r: %s", query, exc)
        return urls

    def _extract_fields(self, res: ScrapeResult, fields: list[str]) -> dict[str, Any]:
        extracted: dict[str, Any] = {}
        meta = res.structured_data.get("meta", {})
        lines = res.markdown.splitlines()
        for field in fields:
            key = field.strip()
            key_l = key.lower()
            if key_l in meta:
                extracted[key] = meta[key_l]
                continue
            if key_l == "title":
                extracted[key] = res.title
                continue
            if key_l == "links":
                extracted[key] = res.links[:25]
                continue
            matches = [ln for ln in lines if key_l in ln.lower()][:5]
            if matches:
                extracted[key] = matches
        return extracted

    async def _scrape_httpx(self, url: str, timeout: float) -> ScrapeResult:
        headers = {"User-Agent": DEFAULT_USER_AGENT, "Accept": "text/html,application/xhtml+xml,*/*"}
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
            resp = await client.get(url, headers=headers)

        content_type = resp.headers.get("content-type", "").lower()
        raw_body = resp.text

        if "json" in content_type:
            try:
                parsed_json = resp.json()
                pretty = json.dumps(parsed_json, indent=2, ensure_ascii=False)[: self.max_chars]
                return ScrapeResult(
                    url=str(resp.url),
                    title=urlparse(str(resp.url)).netloc,
                    markdown=f"```json\n{pretty}\n```",
                    text=pretty,
                    structured_data={"json": parsed_json},
                    backend_used="httpx",
                    status_code=resp.status_code,
                    success=resp.status_code < 400,
                    error=None if resp.status_code < 400 else f"HTTP {resp.status_code}",
                )
            except Exception:
                pass

        if "html" in content_type or "<html" in raw_body[:500].lower():
            title, markdown, links, structured = html_to_markdown(raw_body, base_url=str(resp.url))
        else:
            title = urlparse(str(resp.url)).netloc
            markdown = raw_body.strip()
            links = []
            structured = {}

        markdown = markdown[: self.max_chars]
        text = _markdown_to_plain_text(markdown)
        clean_sents = filter_clean_sentences(text)[:25]
        return ScrapeResult(
            url=str(resp.url),
            title=title,
            markdown=markdown,
            text=text,
            clean_sentences=clean_sents,
            links=links[:100],
            structured_data=structured,
            backend_used="httpx",
            status_code=resp.status_code,
            success=resp.status_code < 400 and bool(text),
            error=None if resp.status_code < 400 else f"HTTP {resp.status_code}",
        )

    async def _scrape_crawl4ai(self, url: str, timeout: float) -> ScrapeResult:
        from crawl4ai import AsyncWebCrawler  # type: ignore[import-not-found]

        async with AsyncWebCrawler() as crawler:
            result = await asyncio.wait_for(crawler.arun(url=url), timeout=timeout)
        md = (getattr(result, "markdown", None) or "")[: self.max_chars]
        text = _markdown_to_plain_text(md)
        raw_links = getattr(result, "links", {}) or {}
        links: list[str] = []
        if isinstance(raw_links, dict):
            for group in raw_links.values():
                if isinstance(group, list):
                    for item in group:
                        href = item.get("href") if isinstance(item, dict) else str(item)
                        if href and href.startswith("http") and href not in links:
                            links.append(href)
        metadata = getattr(result, "metadata", None) or {}
        title = metadata.get("title", "") if isinstance(metadata, dict) else ""
        return ScrapeResult(
            url=url,
            title=title,
            markdown=md,
            text=text,
            clean_sentences=filter_clean_sentences(text)[:25],
            links=links[:100],
            structured_data={"meta": metadata} if metadata else {},
            backend_used="crawl4ai",
            status_code=200 if getattr(result, "success", True) else 500,
            success=bool(getattr(result, "success", True) and text),
            error=getattr(result, "error_message", None),
        )

    async def _scrape_playwright(self, url: str, timeout: float) -> ScrapeResult:
        from playwright.async_api import async_playwright  # type: ignore[import-not-found]

        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True)
            try:
                page = await browser.new_page(user_agent=DEFAULT_USER_AGENT)
                resp = await page.goto(url, wait_until="domcontentloaded", timeout=int(timeout * 1000))
                html = await page.content()
                status_code = resp.status if resp else 200
            finally:
                await browser.close()

        title, markdown, links, structured = html_to_markdown(html, base_url=url)
        markdown = markdown[: self.max_chars]
        text = _markdown_to_plain_text(markdown)
        return ScrapeResult(
            url=url,
            title=title,
            markdown=markdown,
            text=text,
            clean_sentences=filter_clean_sentences(text)[:25],
            links=links[:100],
            structured_data=structured,
            backend_used="playwright",
            status_code=status_code,
            success=status_code < 400 and bool(text),
            error=None if status_code < 400 else f"HTTP {status_code}",
        )

    async def _scrape_firecrawl(self, url: str, timeout: float) -> ScrapeResult:
        api_key = os.environ.get("FIRECRAWL_API_KEY", "").strip()
        if not api_key:
            return ScrapeResult(
                url=url,
                backend_used="firecrawl",
                success=False,
                error="FIRECRAWL_API_KEY is not set",
            )

        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(
                "https://api.firecrawl.dev/v1/scrape",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={"url": url, "formats": ["markdown", "links"]},
            )
        payload = resp.json() if resp.status_code < 500 else {}
        data = payload.get("data", {}) if isinstance(payload, dict) else {}
        md = (data.get("markdown") or "")[: self.max_chars]
        meta = data.get("metadata", {}) if isinstance(data.get("metadata"), dict) else {}
        links = [u for u in (data.get("links") or []) if isinstance(u, str) and u.startswith("http")]
        text = _markdown_to_plain_text(md)
        return ScrapeResult(
            url=url,
            title=str(meta.get("title", "")),
            markdown=md,
            text=text,
            clean_sentences=filter_clean_sentences(text)[:25],
            links=links[:100],
            structured_data={"meta": meta} if meta else {},
            backend_used="firecrawl",
            status_code=resp.status_code,
            success=resp.status_code < 400 and bool(payload.get("success", True)) and bool(text),
            error=None if resp.status_code < 400 else f"Firecrawl HTTP {resp.status_code}",
        )


global_web_scraper = UniversalWebScraper()
