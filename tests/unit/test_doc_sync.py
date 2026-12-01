"""Unit tests for the Living Documentation and System State Synchronizer."""

from __future__ import annotations

from genesis.core.doc_sync import (
    STATUS_DOC_PATH,
    SYSTEM_VERSION,
    get_system_metadata,
    sync_system_documentation,
)


def test_get_system_metadata() -> None:
    """Verify that system metadata correctly inspects components and metrics."""
    meta = get_system_metadata()
    assert meta["version"] == SYSTEM_VERSION
    assert "timestamp" in meta
    assert meta["swarm_concurrency"] == 15
    assert len(meta["swarm_roles"]) == 15
    assert isinstance(meta["modules"], list)
    assert len(meta["modules"]) >= 10

    # Ensure all listed modules are active
    active_count = sum(1 for m in meta["modules"] if m["status"] == "Active")
    assert active_count == len(meta["modules"])


def test_sync_system_documentation() -> None:
    """Verify that sync_system_documentation writes a valid Markdown document."""
    path = sync_system_documentation()
    assert path == STATUS_DOC_PATH
    assert path.exists()

    content = path.read_text(encoding="utf-8")
    assert f"v{SYSTEM_VERSION}" in content
    assert "Paperclip-Inspired 15-Agent Parallel Swarm Pool" in content
    assert "Worker-01" in content
    assert "Worker-15" in content
    assert "Dual Memory & Storage Subsystem" in content
