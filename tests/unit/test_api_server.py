"""Test suite verifying server endpoints and HTML dashboard rendering."""

from fastapi.testclient import TestClient
from genesis.api.server import app


def test_genesis_api_overview():
    client = TestClient(app)
    res = client.get("/api/genesis/overview")
    assert res.status_code == 200
    data = res.json()
    assert "status" in data
    assert "episodic_length" in data
    assert "procedural_count" in data
    assert "integrity_verified" in data


def test_dashboard_html_render():
    client = TestClient(app)
    res = client.get("/")
    assert res.status_code == 200
    assert "PROJECT GENESIS" in res.text
    assert "brainCanvas" in res.text
    assert "Concepts in Brain" in res.text


def test_brain_graph_endpoint():
    client = TestClient(app)
    res = client.get("/api/brain/graph")
    assert res.status_code == 200
    data = res.json()
    assert "nodes" in data
    assert "edges" in data
    assert "stats" in data
    assert "english_vocab_count" in data["stats"]
    assert "last_learned_skill" in data["stats"]
    assert "current_goal" in data["stats"]


def test_universal_goal_set():
    client = TestClient(app)
    res = client.post("/api/goal/set", json={"goal": "Quantum Physics", "auto_start": True})
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "active"
    assert data["goal"] == "Quantum Physics"
    assert data["modules_count"] == 6


def test_controlled_experiment_run():
    client = TestClient(app)
    res = client.post(
        "/api/experiment/run",
        json={
            "domain": "Physics",
            "hypothesis": "Gravitational acceleration in a vacuum is invariant to mass",
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert "status" in data
    assert "confidence" in data
    assert "sha256_hash" in data
    assert data["domain"] == "Physics"


def test_human_chat_endpoint():
    client = TestClient(app)
    # 1. Greeting
    res_greet = client.post("/api/chat", json={"message": "Hello Genesis! How are you?"})
    assert res_greet.status_code == 200
    data_greet = res_greet.json()
    assert "reply" in data_greet
    assert any(w in data_greet["reply"].lower() for w in ["hello", "thank you", "studying", "exploring"])

    # 2. Concept inquiry in human English
    res_concept = client.post("/api/chat", json={"message": "What is communication?"})
    assert res_concept.status_code == 200
    data_concept = res_concept.json()
    assert "reply" in data_concept
    # Assert reply contains natural human sentences and NO debug brackets
    assert "{" not in data_concept["reply"]
    assert "*(source:" not in data_concept["reply"]
    assert len(data_concept["reply"]) > 20
