"""Tests for dedicated /monitor page, static assets, and /api/artifacts routes."""

from __future__ import annotations

from pathlib import Path
from fastapi.testclient import TestClient

from genesis.api.routes import artifacts as artifacts_module
from genesis.api.server import app


def test_dedicated_monitor_page_and_static_assets(monkeypatch) -> None:
    monkeypatch.setenv("GENESIS_AUTH_ENABLED", "false")
    client = TestClient(app)

    resp = client.get("/monitor")
    assert resp.status_code == 200
    assert "/static/css/monitor.css" in resp.text
    assert "/static/js/monitor_stream.js" in resp.text
    assert "/static/js/monitor_renderer.js" in resp.text

    assert client.get("/static/css/monitor.css").status_code == 200
    assert client.get("/static/js/monitor_stream.js").status_code == 200
    assert client.get("/static/js/monitor_renderer.js").status_code == 200


def test_artifacts_create_list_get_and_validation(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("GENESIS_AUTH_ENABLED", "false")
    monkeypatch.setattr(artifacts_module, "ARTIFACTS_DIR", tmp_path)
    client = TestClient(app)

    create_resp = client.post(
        "/api/artifacts",
        json={
            "filename": "parallel_summary.md",
            "content": "# Parallel Agent Summary\nAll groups succeeded.",
        },
    )
    assert create_resp.status_code == 200
    assert create_resp.json()["filename"] == "parallel_summary.md"

    list_resp = client.get("/api/artifacts")
    assert list_resp.status_code == 200
    assert list_resp.json()["total"] == 1
    assert list_resp.json()["artifacts"][0]["filename"] == "parallel_summary.md"

    get_resp = client.get("/api/artifacts/parallel_summary.md")
    assert get_resp.status_code == 200
    assert "All groups succeeded." in get_resp.text

    bad_resp = client.post(
        "/api/artifacts",
        json={"filename": "../evil.txt", "content": "nope"},
    )
    assert bad_resp.status_code == 400


def test_delegation_saves_clean_structured_document_without_agent_logs(tmp_path: Path, monkeypatch) -> None:
    from genesis.cognitive.modules.autonomous_task_delegator import AutonomousTaskDelegator

    monkeypatch.chdir(tmp_path)
    delegator = AutonomousTaskDelegator(enable_web_research=False)
    result = delegator.delegate("create 3000 words of django tutorial")

    assert result.artifact_filename
    artifact_file = tmp_path / "data" / "artifacts" / result.artifact_filename
    assert artifact_file.exists()
    doc_text = artifact_file.read_text(encoding="utf-8")

    # Document must be structured for the user's request, NOT a monitor/agent log dump
    assert "Django Tutorial" in doc_text
    assert "## Table of Contents" in doc_text
    assert "Prerequisites & Environment Setup" in doc_text
    assert "DjangoTutorialQualityDirector" not in doc_text
    assert "The Architecture of Autonomous Intelligence" not in doc_text

