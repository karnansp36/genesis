"""Generalized topic research and web ingestion using DuckDuckGo with sanitization."""

from __future__ import annotations

import asyncio
import re
import threading
import time
import warnings
import requests

# Suppress the renaming warning from upstream duckduckgo_search package
warnings.filterwarnings("ignore", category=RuntimeWarning, module="duckduckgo_search")
warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*renamed to `ddgs`.*")
warnings.filterwarnings("ignore", category=RuntimeWarning)

try:
    from ddgs import DDGS
except ImportError:
    try:
        from duckduckgo_search import DDGS
    except ImportError:
        DDGS = None

# Universal English functional/meta stop-words to isolate substantive semantic keywords
UNIVERSAL_STOP_WORDS = {
    "a",
    "about",
    "all",
    "also",
    "an",
    "and",
    "any",
    "are",
    "as",
    "at",
    "be",
    "been",
    "being",
    "by",
    "can",
    "could",
    "did",
    "do",
    "does",
    "doing",
    "done",
    "etc",
    "explain",
    "for",
    "from",
    "get",
    "had",
    "has",
    "have",
    "having",
    "how",
    "i",
    "if",
    "in",
    "into",
    "is",
    "it",
    "its",
    "just",
    "know",
    "learn",
    "learned",
    "learning",
    "like",
    "make",
    "me",
    "more",
    "my",
    "need",
    "no",
    "not",
    "now",
    "of",
    "on",
    "or",
    "our",
    "out",
    "please",
    "see",
    "should",
    "so",
    "some",
    "such",
    "tell",
    "than",
    "that",
    "the",
    "their",
    "them",
    "then",
    "there",
    "these",
    "they",
    "this",
    "those",
    "through",
    "to",
    "too",
    "understand",
    "us",
    "very",
    "want",
    "was",
    "we",
    "were",
    "what",
    "when",
    "where",
    "which",
    "while",
    "who",
    "whom",
    "why",
    "will",
    "with",
    "would",
    "you",
    "your",
}


def sanitize_query(raw_query: str) -> str:
    """Universally extract core substantive subject keywords from any arbitrary query."""
    # Remove punctuation and special characters
    clean_text = re.sub(r"[^\w\s]", " ", raw_query.lower())
    tokens = clean_text.split()

    # Filter out generic meta and stop words
    substantive_tokens = [t for t in tokens if t not in UNIVERSAL_STOP_WORDS and len(t) > 1]

    # Return filtered semantic subject or fall back to original alphanumeric tokens
    if substantive_tokens:
        return " ".join(substantive_tokens)
    return " ".join(tokens) or raw_query


_SEARCH_CACHE: dict[tuple[str, int], tuple[float, str, list[dict[str, str]]]] = {}
_SEARCH_CACHE_TTL_S = 300.0
_SEARCH_LOCK = threading.Lock()
_CONSECUTIVE_FAILURES = 0
_CIRCUIT_OPEN_UNTIL = 0.0
_CIRCUIT_FAILURE_THRESHOLD = 3
_CIRCUIT_COOLDOWN_S = 30.0


def search_topic(topic: str, max_results: int = 3) -> tuple[str, list[dict[str, str]]]:
    """Search for information on any topic with TTL caching and circuit-breaker protection."""
    global _CONSECUTIVE_FAILURES, _CIRCUIT_OPEN_UNTIL

    clean_q = sanitize_query(topic)
    cache_key = (clean_q.lower(), max_results)
    now = time.monotonic()

    with _SEARCH_LOCK:
        cached = _SEARCH_CACHE.get(cache_key)
        if cached and (now - cached[0]) < _SEARCH_CACHE_TTL_S:
            return cached[1], list(cached[2])
        if now < _CIRCUIT_OPEN_UNTIL:
            return "", []

    collected_text_pieces: list[str] = []
    sources: list[dict[str, str]] = []

    # 1. Primary search with sanitized query
    if DDGS:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                with DDGS() as ddgs:
                    results = list(ddgs.text(clean_q, max_results=max_results))
                    for r in results:
                        title = r.get("title", "")
                        body = r.get("body", "")
                        href = r.get("href", "")
                        if body:
                            collected_text_pieces.append(f"{title}. {body}")
                            sources.append(
                                {
                                    "title": title,
                                    "url": href,
                                    "source_type": "DuckDuckGo Web",
                                }
                            )
        except Exception:
            pass

    # 2. Fallback search with original topic if sanitized yielded nothing
    if DDGS and not collected_text_pieces and clean_q != topic.strip():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                with DDGS() as ddgs:
                    results = list(ddgs.text(topic.strip(), max_results=max_results))
                    for r in results:
                        title = r.get("title", "")
                        body = r.get("body", "")
                        href = r.get("href", "")
                        if body:
                            collected_text_pieces.append(f"{title}. {body}")
                            sources.append(
                                {
                                    "title": title,
                                    "url": href,
                                    "source_type": "DuckDuckGo Web (Direct)",
                                }
                            )
        except Exception:
            pass

    # 3. Authoritative Wikipedia Knowledge Fallback
    if not collected_text_pieces:
        wiki_text, wiki_sources = search_wikipedia_direct(topic, max_results=max_results)
        if wiki_text:
            collected_text_pieces.append(wiki_text)
            sources.extend(wiki_sources)

    combined_text = "\n\n".join(collected_text_pieces)

    with _SEARCH_LOCK:
        if combined_text:
            _CONSECUTIVE_FAILURES = 0
            _SEARCH_CACHE[cache_key] = (time.monotonic(), combined_text, list(sources))
            if len(_SEARCH_CACHE) > 256:
                oldest_key = next(iter(_SEARCH_CACHE))
                _SEARCH_CACHE.pop(oldest_key, None)
        else:
            _CONSECUTIVE_FAILURES += 1
            if _CONSECUTIVE_FAILURES >= _CIRCUIT_FAILURE_THRESHOLD:
                _CIRCUIT_OPEN_UNTIL = time.monotonic() + _CIRCUIT_COOLDOWN_S

    return combined_text, sources


async def search_topic_async(topic: str, max_results: int = 3) -> tuple[str, list[dict[str, str]]]:
    """Non-blocking async wrapper around search_topic for FastAPI/async pipelines."""
    return await asyncio.to_thread(search_topic, topic, max_results)


def search_wikipedia_direct(query: str, max_results: int = 2) -> tuple[str, list[dict[str, str]]]:
    """Authoritative direct Wikipedia search with real-time office incumbent detection."""
    s = query.strip()
    s = re.sub(r"\bwhi\b", "who", s, flags=re.I)
    s = re.sub(r"\bcm\b", "Chief Minister", s, flags=re.I)
    s = re.sub(r"\bpm\b", "Prime Minister", s, flags=re.I)
    s = re.sub(r"\btamilnadu\b", "Tamil Nadu", s, flags=re.I)
    s = re.sub(r"\bandhrapradesh\b", "Andhra Pradesh", s, flags=re.I)
    s = re.sub(r"\buttarakhand\b", "Uttarakhand", s, flags=re.I)
    s = re.sub(r"\bwestbengal\b", "West Bengal", s, flags=re.I)
    s = re.sub(r"^(who|what|where|when|which|how)\s+(is|was|are|were)\s+(the\s+|a\s+|an\s+)?", "", s, flags=re.I).strip()
    s = s.rstrip("?").strip()
    search_term = s if s else query

    headers = {"User-Agent": "Genesis-Cognitive-Bot/2.0 (Academic Research; https://github.com/aura-genesis)"}
    try:
        url = f"https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch={search_term}&format=json&utf8="
        r = requests.get(url, headers=headers, timeout=4.0)
        if r.status_code != 200:
            return "", []

        data = r.json()
        items = data.get("query", {}).get("search", [])[:6]

        incumbent_name = None
        incumbent_since = None

        # Check for office/post pages to detect current incumbent
        for it in items:
            title = it.get("title", "")
            if any(w in title.lower() for w in ["minister of", "president of", "governor of", "mayor of", "leader of", "list of"]):
                parse_url = f"https://en.wikipedia.org/w/api.php?action=parse&page={title.replace(' ', '_')}&prop=wikitext&section=0&format=json"
                pr = requests.get(parse_url, headers=headers, timeout=3.0)
                if pr.status_code == 200:
                    wt = pr.json().get("parse", {}).get("wikitext", {}).get("*", "")
                    inc_m = re.search(r"\|\s*incumbent\s*=\s*(?:\[\[)?([^\]\|\n]+)", wt, re.I)
                    since_m = re.search(r"\|\s*incumbent_since\s*=\s*([^\n\|\}]+)", wt, re.I)
                    if inc_m:
                        incumbent_name = inc_m.group(1).strip()
                        if since_m:
                            incumbent_since = since_m.group(1).strip()
                        break

        text_pieces = []
        sources = []

        if incumbent_name:
            sum_url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{incumbent_name.replace(' ', '_')}"
            sr = requests.get(sum_url, headers=headers, timeout=3.0)
            if sr.status_code == 200:
                sdata = sr.json()
                extract = sdata.get("extract", "")
                if extract:
                    since_info = f" (Current Incumbent in office since {incumbent_since})" if incumbent_since else ""
                    text_pieces.append(f"CURRENT INCUMBENT {incumbent_name}{since_info}: {extract}")
                    sources.append({
                        "title": incumbent_name,
                        "url": sdata.get("content_urls", {}).get("desktop", {}).get("page", f"https://en.wikipedia.org/wiki/{incumbent_name}"),
                        "source_type": "Wikipedia Verified Current Incumbent",
                    })

        for it in items[:max_results]:
            title = it.get("title", "")
            if incumbent_name and title.lower() == incumbent_name.lower():
                continue
            sum_url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{title.replace(' ', '_')}"
            sr = requests.get(sum_url, headers=headers, timeout=3.0)
            if sr.status_code == 200:
                sdata = sr.json()
                extract = sdata.get("extract", "")
                if extract:
                    text_pieces.append(f"{title}: {extract}")
                    sources.append({
                        "title": title,
                        "url": sdata.get("content_urls", {}).get("desktop", {}).get("page", f"https://en.wikipedia.org/wiki/{title}"),
                        "source_type": "Wikipedia Verified Knowledge",
                    })

        if text_pieces:
            return "\n\n".join(text_pieces), sources
    except Exception:
        pass
    return "", []


async def research_and_scrape_async(
    query_or_url: str,
    *,
    max_urls: int = 2,
    mode: str = "auto",
    extract_fields: list[str] | None = None,
) -> tuple[str, list[dict[str, str]]]:
    """Scrape direct URLs or top search results for ``query_or_url`` into Markdown facts."""
    from genesis.research.scraper import extract_urls_from_text, global_web_scraper

    urls = extract_urls_from_text(query_or_url)
    if urls:
        scraped = await asyncio.gather(
            *[
                global_web_scraper.scrape_url(u, mode=mode, extract_fields=extract_fields)
                for u in urls[:max_urls]
            ],
            return_exceptions=True,
        )
    else:
        scraped = await global_web_scraper.scrape_for_query(
            query_or_url,
            max_urls=max_urls,
            mode=mode,
            extract_fields=extract_fields,
        )

    text_pieces: list[str] = []
    sources: list[dict[str, str]] = []
    for item in scraped:
        if isinstance(item, Exception) or not item.success:
            continue
        snippet = item.markdown[:2500].strip() or item.text[:2500].strip()
        if not snippet:
            continue
        heading = item.title or item.url
        text_pieces.append(f"[{heading}]\n{snippet}")
        sources.append(
            {
                "title": heading,
                "url": item.url,
                "source_type": f"Web Scraper ({item.backend_used})",
            }
        )

    return "\n\n".join(text_pieces), sources


def research_and_scrape(
    query_or_url: str,
    *,
    max_urls: int = 2,
    mode: str = "auto",
    extract_fields: list[str] | None = None,
) -> tuple[str, list[dict[str, str]]]:
    """Synchronous wrapper around :func:`research_and_scrape_async`."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(
            research_and_scrape_async(
                query_or_url,
                max_urls=max_urls,
                mode=mode,
                extract_fields=extract_fields,
            )
        )
    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(
            asyncio.run,
            research_and_scrape_async(
                query_or_url,
                max_urls=max_urls,
                mode=mode,
                extract_fields=extract_fields,
            ),
        )
        return fut.result(timeout=20.0)
