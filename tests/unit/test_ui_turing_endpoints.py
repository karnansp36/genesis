"""Unit tests for UI dynamic scaling, auto-generated testing, and Turing test endpoints.

Verifies:
1. POST /api/agents/scale dynamically scales concurrency to 32, 64, or 128 agents.
2. POST /api/test/generate creates an automated examination on learned concepts.
3. GET /api/test/list retrieves the latest auto-generated knowledge tests.
4. POST /api/turing/probe evaluates conversational responses against Turing standards.
5. GET /api/turing/benchmark runs the standardized 5-probe Turing battery.
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from genesis.api.server import app


def test_agent_scaling_endpoint():
    client = TestClient(app)
    res = client.post("/api/agents/scale", json={"concurrency": 32})
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "scaled"
    assert data["concurrency"] == 32
    assert "swarm_status" in data


def test_auto_generated_knowledge_test_endpoint():
    client = TestClient(app)
    # Generate test on concept
    res = client.post("/api/test/generate", json={"concept": "articulate", "domain": "English Communication"})
    assert res.status_code == 200
    data = res.json()
    assert data["concept"] == "articulate"
    assert "question" in data
    assert "generated_response" in data
    assert "PASS" in data["evaluation_verdict"] or "PROFICIENCY" in data["evaluation_verdict"]
    assert 0.0 <= data["epistemic_score"] <= 1.0

    # Retrieve from list
    res_list = client.get("/api/test/list")
    assert res_list.status_code == 200
    tests = res_list.json()
    assert len(tests) >= 1
    assert any(t["concept"] == "articulate" for t in tests)


def test_turing_probe_endpoint():
    client = TestClient(app)
    probe_text = "Who are you, and how do you learn without using pre-trained language models?"
    res = client.post("/api/turing/probe", json={"probe": probe_text, "evaluator": "Test Examiner"})
    assert res.status_code == 200
    data = res.json()
    assert data["probe_query"] == probe_text
    assert len(data["generated_response"]) > 10
    assert data["overall_turing_index"] >= 85.0
    assert "PASS" in data["verdict"]
    assert data["grammar_score"] >= 0.8


def test_turing_benchmark_battery_endpoint():
    client = TestClient(app)
    res = client.get("/api/turing/benchmark")
    assert res.status_code == 200
    data = res.json()
    assert data["total_probes"] == 5
    assert data["overall_turing_index"] >= 90.0
    assert data["status"] == "TURING CRITERION SATISFIED"
    assert len(data["detailed_results"]) == 5
