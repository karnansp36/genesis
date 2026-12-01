"""AI Response Artifacts Storage & Retrieval Routes."""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

ARTIFACTS_DIR = Path("data/artifacts")
SAFE_NAME_RE = re.compile(r"^[a-zA-Z0-9._-]+$")

router = APIRouter(prefix="/api/artifacts", tags=["artifacts"])


class ArtifactCreateRequest(BaseModel):
    filename: str = Field(..., min_length=1, max_length=120)
    content: str = Field(..., min_length=1)
    group_id: str | None = None
    summary: str = ""


def _resolve_artifact_path(filename: str) -> Path:
    if not SAFE_NAME_RE.match(filename) or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid artifact filename.")
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    target = (ARTIFACTS_DIR / filename).resolve()
    if target.parent != ARTIFACTS_DIR.resolve():
        raise HTTPException(status_code=400, detail="Invalid artifact path.")
    return target


@router.get("")
def list_artifacts(limit: int = 50) -> dict[str, Any]:
    """List AI-generated response artifacts stored under data/artifacts/."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    files: list[dict[str, Any]] = []
    for p in ARTIFACTS_DIR.iterdir():
        if p.is_file():
            stat = p.stat()
            files.append(
                {
                    "filename": p.name,
                    "size_bytes": stat.st_size,
                    "modified_at": stat.st_mtime,
                    "extension": p.suffix.lstrip(".").lower() or "txt",
                    "url": f"/api/artifacts/{p.name}",
                }
            )
    files.sort(key=lambda item: item["modified_at"], reverse=True)
    return {
        "storage_dir": str(ARTIFACTS_DIR),
        "total": len(files),
        "artifacts": files[:limit],
    }


@router.post("")
def create_artifact(payload: ArtifactCreateRequest) -> dict[str, Any]:
    """Persist an AI-generated response artifact to data/artifacts/."""
    target = _resolve_artifact_path(payload.filename)
    target.write_text(payload.content, encoding="utf-8")
    stat = target.stat()
    return {
        "status": "saved",
        "filename": target.name,
        "storage_path": str(target),
        "size_bytes": stat.st_size,
        "created_at": time.time(),
        "url": f"/api/artifacts/{target.name}",
    }


@router.get("/{filename}")
def get_artifact(filename: str) -> FileResponse:
    """Serve a stored artifact file."""
    target = _resolve_artifact_path(filename)
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="Artifact not found.")
    return FileResponse(path=target, filename=target.name)
