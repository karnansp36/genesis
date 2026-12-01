"""DBpedia Structured Knowledge Adapter for Genesis / Ziya.

Connects to DBpedia Lookup & REST API to fetch structured entities,
ontological classifications, and verified factual properties without external LLMs.
"""

from __future__ import annotations

import re
from urllib.parse import quote_plus

import httpx

from .base import BaseKnowledgeAdapter, IngestionStrategy, SourceItem, SourceMetadata

BOT_USER_AGENT = "Genesis-Cognitive-Bot/2.0 (Academic Research; https://github.com/aura-genesis)"
DEFAULT_TIMEOUT = 8.0


class DBpediaAdapter(BaseKnowledgeAdapter):
    """Adapter querying DBpedia structured knowledge and entity properties."""

    @property
    def metadata(self) -> SourceMetadata:
        return SourceMetadata(
            name="dbpedia",
            display_name="DBpedia Knowledge Base",
            category="structured_knowledge",
            strategy=IngestionStrategy.API,
            reliability_score=0.95,
            license_type="CC BY-SA 3.0 / GFDL",
            base_url="https://lookup.dbpedia.org",
            description="Structured ontology, factual relationships, categories, and entity properties extracted from Wikipedia.",
        )

    async def search(self, query: str, limit: int = 5) -> list[SourceItem]:
        """Search DBpedia entities using the DBpedia Lookup API."""
        encoded = quote_plus(query.strip())
        url = f"https://lookup.dbpedia.org/api/search?query={encoded}&maxResults={limit}&format=json"
        headers = {"User-Agent": BOT_USER_AGENT, "Accept": "application/json"}

        items: list[SourceItem] = []
        try:
            async with httpx.AsyncClient(timeout=DEFAULT_TIMEOUT, headers=headers) as client:
                res = await client.get(url)
                if res.status_code == 200:
                    data = res.json()
                    docs = data.get("docs", [])
                    for d in docs:
                        resource_uris = d.get("resource", [])
                        uri = resource_uris[0] if resource_uris else ""
                        ident = uri.split("/resource/")[-1] if "/resource/" in uri else uri
                        label = d.get("label", [ident])[0]
                        comments = d.get("comment", [])
                        snippet = comments[0] if comments else ""
                        types = [t.split("/")[-1].split("#")[-1] for t in d.get("type", [])]

                        items.append(
                            SourceItem(
                                source_name="dbpedia",
                                identifier=ident,
                                title=label,
                                url=uri or f"https://dbpedia.org/resource/{ident}",
                                snippet=re.sub(r"<[^>]+>", "", snippet)[:300],
                                reliability_score=0.95,
                                raw_metadata={"types": types[:5], "categories": d.get("category", [])[:5]},
                            )
                        )
        except Exception:
            pass
        return items

    async def fetch(self, identifier_or_url: str) -> tuple[str, str, str]:
        """Fetch entity properties and abstract summary from DBpedia."""
        target = identifier_or_url.strip()
        if "/resource/" in target:
            target = target.split("/resource/")[1].split("?")[0]

        # Use DBpedia JSON data endpoint
        data_url = f"https://dbpedia.org/data/{target}.json"
        resource_uri = f"http://dbpedia.org/resource/{target}"
        headers = {"User-Agent": BOT_USER_AGENT, "Accept": "application/json"}

        try:
            async with httpx.AsyncClient(timeout=DEFAULT_TIMEOUT, headers=headers) as client:
                res = await client.get(data_url, follow_redirects=True)
                if res.status_code == 200:
                    data = res.json()
                    entity_dict = data.get(resource_uri, {})

                    # Abstract
                    abstract_list = entity_dict.get("http://dbpedia.org/ontology/abstract", [])
                    abstract_en = next((a.get("value") for a in abstract_list if a.get("lang") == "en"), "")
                    if not abstract_en and abstract_list:
                        abstract_en = abstract_list[0].get("value", "")

                    # Properties (is_a / types)
                    types_list = entity_dict.get("http://www.w3.org/1999/02/22-rdf-syntax-ns#type", [])
                    types = [t.get("value", "").split("/")[-1] for t in types_list if "dbpedia.org/ontology" in t.get("value", "")]

                    clean_title = target.replace("_", " ")
                    type_str = f" is a {', '.join(types[:3])}." if types else "."
                    text = f"{clean_title}{type_str} {abstract_en}".strip()
                    return text, clean_title, f"https://dbpedia.org/resource/{target}"
        except Exception:
            pass

        return "", target.replace("_", " "), f"https://dbpedia.org/resource/{target}"
