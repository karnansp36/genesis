"""Unit tests verifying OpenResourceCrawler and Internet Archive compliant ingestion."""

import asyncio
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from genesis.api.server import app
from genesis.research.open_resource_crawler import (
    BOT_USER_AGENT,
    IngestionResult,
    OpenResourceCrawler,
)


def test_bot_user_agent_format():
    """Verify User-Agent satisfies archive.org/developers/bots.html compliance."""
    assert "Genesis-Cognitive-Bot" in BOT_USER_AGENT
    assert "archive.org/developers/bots.html" in BOT_USER_AGENT
    assert "contact:" in BOT_USER_AGENT


def test_strip_gutenberg_boilerplate(tmp_path):
    crawler = OpenResourceCrawler(storage_dir=tmp_path / "resources")
    text = (
        "Project Gutenberg header\n"
        "*** START OF THE PROJECT GUTENBERG EBOOK THE ODYSSEY ***\n"
        "Tell me, O muse, of that ingenious hero.\n"
        "*** END OF THE PROJECT GUTENBERG EBOOK THE ODYSSEY ***\n"
        "Legal disclaimer footer"
    )
    clean = crawler._strip_gutenberg_boilerplate(text)
    assert "Tell me, O muse" in clean
    assert "Legal disclaimer footer" not in clean


def test_download_and_learn_pipeline(tmp_path):
    crawler = OpenResourceCrawler(storage_dir=tmp_path / "resources")
    sample_text = (
        "Computing is a foundational paradigm of modern science. "
        "A qubit is a physical quantum information system. "
        "Entanglement has strong non-local correlation across particles."
    )

    async def _run():
        with patch.object(
            crawler,
            "fetch_archive_org_text",
            new_callable=AsyncMock,
            return_value=(
                sample_text,
                "Foundations of Quantum Computing",
                "https://archive.org/details/test_qc",
            ),
        ):
            result = await crawler.download_and_learn(
                "test_qc", source_type="archive_org", domain="quantum"
            )

            assert result.success is True
            assert result.source_type == "archive_org"
            assert result.title == "Foundations of Quantum Computing"
            assert result.words_learned > 0
            assert result.relations_extracted > 0
            assert any(r["predicate"] == "is_a" for r in result.relations_committed)
            assert any(r["predicate"] == "has_property" for r in result.relations_committed)

            # Check history cataloging
            history = crawler.get_ingestion_history()
            assert len(history) == 1
            assert history[0]["identifier"] == "test_qc"

    asyncio.run(_run())


def test_api_resource_sources_endpoint():
    """Verify GET /api/resources/sources returns compliance and metadata."""
    client = TestClient(app)
    res = client.get("/api/resources/sources")
    assert res.status_code == 200
    data = res.json()
    assert "sources" in data
    assert any(
        s["id"] == "archive_org" and "archive.org/developers/bots.html" in s["guidelines"]
        for s in data["sources"]
    )
    assert any(s["id"] == "gutenberg" for s in data["sources"])
    assert any(s["id"] == "arxiv" for s in data["sources"])
    assert "bot_user_agent" in data


def test_api_resource_ingest_endpoint():
    """Verify POST /api/resources/ingest downloads, extracts, and commits relations."""
    client = TestClient(app)
    mock_result = IngestionResult(
        success=True,
        source_type="archive_org",
        identifier="arxiv-1412.7756",
        title="Improving gate fidelity of spin qubits",
        url="https://archive.org/details/arxiv-1412.7756",
        bytes_downloaded=45000,
        clean_sentences_count=24,
        words_learned=150,
        relations_extracted=8,
        relations_committed=[
            {"subject": "qubit", "predicate": "is_a", "object_val": "system", "confidence": 0.95}
        ],
    )

    with patch(
        "genesis.research.open_resource_crawler.global_resource_crawler.download_and_learn",
        new_callable=AsyncMock,
        return_value=mock_result,
    ):
        res = client.post(
            "/api/resources/ingest",
            json={"identifier": "arxiv-1412.7756", "source_type": "archive_org"},
        )
        assert res.status_code == 200
        data = res.json()
        assert data["success"] is True
        assert data["title"] == "Improving gate fidelity of spin qubits"
        assert data["relations_extracted"] == 8


def test_query_resource_laws_and_author(tmp_path):
    """Verify query_resource accurately extracts laws, author, and grounded topics."""
    crawler = OpenResourceCrawler(storage_dir=tmp_path / "resources")
    book_text = (
        "THE 48 LAWS OF POWER by Robert Greene has a degree in classical studies.\n"
        "LAW 1: NEVER OUTSHINE THE MASTER. Always make those above you feel comfortably superior.\n"
        "LAW 2: NEVER PUT TOO MUCH TRUST IN FRIENDS, LEARN HOW TO USE ENEMIES. "
        "Hire a former enemy and he will be more loyal than a friend.\n"
        "The man of power welcomes conflict, using enemies to enhance his reputation."
    )

    # Cache text
    cache_subdir = crawler.storage_dir / "archive_org"
    cache_subdir.mkdir(parents=True, exist_ok=True)
    cached_file = cache_subdir / "the_48_laws.txt"
    cached_file.write_text(book_text, encoding="utf-8")

    crawler._update_catalog(
        {
            "source_type": "archive_org",
            "identifier": "the_48_laws",
            "title": "The 48 Laws Of Power",
            "url": "https://archive.org/details/the_48_laws",
            "sentences_analyzed": 4,
            "words_learned": 45,
            "relations_extracted": 3,
            "cached_path": str(cached_file),
        }
    )

    # 1. Test Law 1
    res1 = crawler.query_resource("What is law 1?")
    assert res1["found"] is True
    assert "Law 1" in res1["answer_text"]
    assert "NEVER OUTSHINE THE MASTER" in res1["answer_text"]

    # 2. Test Law 2
    res2 = crawler.query_resource("What is law 2?")
    assert res2["found"] is True
    assert "Law 2" in res2["answer_text"]
    assert "NEVER PUT TOO MUCH TRUST IN FRIENDS" in res2["answer_text"]

    # 3. Test Author
    res_author = crawler.query_resource("Who wrote the 48 laws of power?")
    assert res_author["found"] is True
    assert "Robert Greene" in res_author["answer_text"]

    # 4. Test Topical Search (enemies)
    res_topic = crawler.query_resource("What does 48 laws of power say about enemies?")
    assert res_topic["found"] is True
    assert "enemies" in res_topic["answer_text"].lower()


def test_orchestrator_book_qa_integration():
    """Verify ConversationalOrchestrator answers questions about ingested books conversationally."""
    from genesis.communication.orchestrator import ConversationalOrchestrator

    orchestrator = ConversationalOrchestrator()
    mock_book_res = {
        "found": True,
        "answer_text": "LAW 1: NEVER OUTSHINE THE MASTER. Always make those above you feel comfortably superior.",
        "source_title": "The 48 Laws Of Power",
        "source_url": "https://archive.org/details/the_48_laws",
        "source_type": "archive_org",
    }
    with patch(
        "genesis.research.open_resource_crawler.global_resource_crawler.query_resource",
        return_value=mock_book_res,
    ):
        resp = orchestrator.process("What is law 1?", session_id="test_unit")
    assert resp is not None
    assert resp.reply != ""
    assert "Law 1" in resp.reply or "NEVER OUTSHINE THE MASTER" in resp.reply


def test_qa_reasoning_book_integration():
    """Verify qa.answer_question returns grounded answers for ingested resources."""
    from genesis.reasoning.qa import answer_question

    qa_res = answer_question("Who wrote 48 laws of power?", kb={})
    assert qa_res.found is True
    assert "Robert Greene" in qa_res.answer
