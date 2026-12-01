"""Unit tests for UniversalWebScraper and its API / reasoning integrations."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient

from genesis.api.auth import create_access_token
from genesis.api.server import app
from genesis.research.scraper import (
    ScrapeResult,
    UniversalWebScraper,
    extract_urls_from_text,
    html_to_markdown,
)


SAMPLE_HTML = """
<!doctype html>
<html>
<head>
  <title>Genesis AI Docs</title>
  <meta name="description" content="Modular cognitive AI platform">
  <script type="application/ld+json">{"@type": "Article", "name": "Genesis"}</script>
  <style>body { color: black; }</style>
</head>
<body>
  <h1>Welcome to Genesis</h1>
  <p>Genesis is a modular cognitive AI system.</p>
  <ul>
    <li>Autonomous learning</li>
    <li>Local Ollama inference</li>
  </ul>
  <a href="/docs/guide">Read the guide</a>
  <script>console.log("ignore me");</script>
</body>
</html>
"""


def test_html_to_markdown_extracts_title_markdown_links_and_structured_data() -> None:
    title, md, links, structured = html_to_markdown(SAMPLE_HTML, base_url="https://example.com")
    assert title == "Genesis AI Docs"
    assert "# Welcome to Genesis" in md
    assert "Genesis is a modular cognitive AI system." in md
    assert "- Autonomous learning" in md
    assert "[Read the guide](https://example.com/docs/guide)" in md
    assert "ignore me" not in md
    assert "color: black" not in md
    assert "https://example.com/docs/guide" in links
    assert structured["meta"]["description"] == "Modular cognitive AI platform"
    assert structured["json_ld"][0]["name"] == "Genesis"


def test_extract_urls_from_text() -> None:
    urls = extract_urls_from_text(
        "Please scrape https://example.com/page, and also check http://docs.test.org/api."
    )
    assert urls == ["https://example.com/page", "http://docs.test.org/api"]


def test_scraper_invalid_url_returns_error() -> None:
    scraper = UniversalWebScraper()
    res = scraper.scrape_url_sync("not-a-valid-url")
    assert res.success is False
    assert "Invalid URL" in (res.error or "")


def test_scraper_httpx_mocked_and_field_extraction() -> None:
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.url = "https://example.com/docs"
    mock_resp.headers = {"content-type": "text/html; charset=utf-8"}
    mock_resp.text = SAMPLE_HTML

    mock_client = AsyncMock()
    mock_client.__aenter__.return_value = mock_client
    mock_client.get.return_value = mock_resp

    scraper = UniversalWebScraper()
    with patch("genesis.research.scraper.httpx.AsyncClient", return_value=mock_client):
        res = asyncio.run(
            scraper.scrape_url(
                "https://example.com/docs",
                mode="httpx",
                extract_fields=["description", "title", "Ollama"],
            )
        )

    assert res.success is True
    assert res.backend_used == "httpx"
    assert res.title == "Genesis AI Docs"
    extracted = res.structured_data["extracted_fields"]
    assert extracted["description"] == "Modular cognitive AI platform"
    assert extracted["title"] == "Genesis AI Docs"
    assert any("Ollama" in line for line in extracted["Ollama"])


def test_scraper_scrape_for_query_uses_discovered_urls() -> None:
    scraper = UniversalWebScraper()
    fake_result = ScrapeResult(
        url="https://example.com/a",
        title="Example A",
        markdown="# Example A\nContent here.",
        text="Example A Content here.",
        backend_used="httpx",
        status_code=200,
        success=True,
    )
    with (
        patch.object(scraper, "_search_urls", return_value=["https://example.com/a"]),
        patch.object(scraper, "scrape_url", new=AsyncMock(return_value=fake_result)),
    ):
        results = asyncio.run(scraper.scrape_for_query("example topic", max_urls=1))

    assert len(results) == 1
    assert results[0].url == "https://example.com/a"
    assert results[0].success is True


def test_api_scrape_endpoints() -> None:
    client = TestClient(app)
    token = create_access_token({"sub": "admin"})
    headers = {"Authorization": f"Bearer {token}"}

    backends_res = client.get("/api/research/scraper/backends", headers=headers)
    assert backends_res.status_code == 200
    assert "httpx" in backends_res.json()["backends"]

    fake_result = ScrapeResult(
        url="https://example.com",
        title="Example",
        markdown="# Example",
        text="Example",
        backend_used="httpx",
        status_code=200,
        success=True,
    )
    with patch(
        "genesis.research.scraper.global_web_scraper.scrape_url",
        new=AsyncMock(return_value=fake_result),
    ):
        res = client.post(
            "/api/research/scrape",
            json={"url": "https://example.com", "mode": "auto"},
            headers=headers,
        )
    assert res.status_code == 200
    data = res.json()
    assert data["results"][0]["title"] == "Example"
    assert data["results"][0]["backend_used"] == "httpx"
