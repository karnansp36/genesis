"""Unit tests for the Living Documentation and System State Synchronizer."""

from __future__ import annotations

from genesis.core.doc_sync import (
    COMPONENTS,
    STATUS_DOC_PATH,
    get_system_metadata,
    sync_system_documentation,
)


def test_get_system_metadata() -> None:
    """Verify that metadata reports source presence without implying runtime health."""
    meta = get_system_metadata()
    assert "timestamp" in meta
    assert len(meta["components"]) == len(COMPONENTS)
    assert all(
        component["status"] in {"Source directory present", "Source directory missing"}
        for component in meta["components"]
    )


def test_sync_system_documentation() -> None:
    """Verify that sync_system_documentation writes a valid Markdown document."""
    path = sync_system_documentation()
    assert path == STATUS_DOC_PATH
    assert path.exists()

    content = path.read_text(encoding="utf-8")
    assert "# Repository Snapshot" in content
    assert "source-directory inventory only" in content
    assert "not a production" in content
    assert "PROJECT_STATUS_AND_ROADMAP.md" in content
