"""Persisted, sequential evaluations of text-model 3D scene generation."""

import asyncio
import re
import sqlite3
import time
import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

import config
from database import get_job_db
from routes.chat import _chat_with_scene
from scene3d import scene_storage_dir
from schemas import ChatRequest

router = APIRouter(prefix="/scene-evaluations", tags=["3d evaluation"])
_evaluation_lock = asyncio.Lock()


def evaluation_running() -> bool:
    """Report whether a scene evaluation is currently running."""
    return _evaluation_lock.locked()


class EvaluationRequest(BaseModel):
    """A single explicit evaluation against a locally available model."""

    model: str = Field(min_length=1, max_length=1024)
    prompt: str = Field(min_length=1, max_length=2000)
    max_tokens: int | None = Field(default=None, ge=1)


class LikeUpdate(BaseModel):
    """Set the shared like state for one result."""

    liked: bool


def _connection() -> sqlite3.Connection:
    conn = sqlite3.connect(get_job_db().db_path, timeout=30)
    conn.row_factory = sqlite3.Row
    return conn


def _get(evaluation_id: str) -> dict | None:
    with _connection() as conn:
        row = conn.execute("SELECT * FROM scene_evaluations WHERE id = ?", (evaluation_id,)).fetchone()
    return dict(row) if row else None


def scene_scores() -> dict[str, dict]:
    """Summarize only completed, scorable generations; load failures remain unknown."""
    with _connection() as conn:
        rows = conn.execute("""
            SELECT model, SUM(scored) AS attempts,
                   SUM(CASE WHEN scored = 1 AND status = 'succeeded' THEN 1 ELSE 0 END) AS successes,
                   SUM(liked) AS likes
            FROM scene_evaluations GROUP BY model
        """).fetchall()
    return {
        row["model"]: {
            "3d_capable": (row["successes"] > 0) if row["attempts"] else None,
            "score": round(10 * row["successes"] / row["attempts"], 1) if row["attempts"] else None,
            "attempts": row["attempts"], "likes": row["likes"],
        }
        for row in rows
    }


@router.get("")
async def list_evaluations():
    """Return recent results and a pass-rate leaderboard."""
    with _connection() as conn:
        rows = conn.execute("SELECT * FROM scene_evaluations ORDER BY created_at DESC LIMIT 100").fetchall()
    scores = scene_scores()
    leaderboard = [{"model": model, **score} for model, score in scores.items()]
    leaderboard.sort(key=lambda item: (item["score"] is not None, item["score"] or 0, item["likes"]), reverse=True)
    return {"evaluations": [dict(row) for row in rows], "leaderboard": leaderboard}


@router.post("")
async def evaluate(request: EvaluationRequest):
    """Evaluate one model and persist success or failure before returning."""
    if _evaluation_lock.locked():
        raise HTTPException(status_code=409, detail="A 3D evaluation is already running.")
    async with _evaluation_lock:
        evaluation_id = uuid.uuid4().hex
        created = datetime.now(timezone.utc).isoformat()
        with _connection() as conn:
            conn.execute("INSERT INTO scene_evaluations (id, model, prompt, status, created_at) VALUES (?, ?, ?, ?, ?)",
                         (evaluation_id, request.model, request.prompt, "running", created))
        started = time.monotonic()
        status, error, asset_id, scored = "failed", None, None, 0
        try:
            chat_options = {"max_tokens": request.max_tokens} if request.max_tokens is not None else {}
            result = await _chat_with_scene(ChatRequest(
                model=request.model, messages=[{"role": "user", "content": request.prompt}],
                temperature=0, scene_3d=True, **chat_options,
            ))
            status, asset_id, scored = "succeeded", result["assets"][0]["id"], 1
        except HTTPException as exc:
            error = str(exc.detail)
            scored = int(exc.status_code == 502 and error.startswith("Model returned an invalid 3D scene:"))
        except asyncio.CancelledError:
            error = "Evaluation was cancelled."
            raise
        except Exception as exc:
            config.log.exception("3D evaluation failed for %s", request.model)
            error = f"{type(exc).__name__}: {exc}"
        finally:
            with _connection() as conn:
                conn.execute("""
                    UPDATE scene_evaluations SET status=?, finished_at=?, error=?, asset_id=?,
                    elapsed_ms=?, scored=? WHERE id=?
                """, (status, datetime.now(timezone.utc).isoformat(), error, asset_id,
                      round((time.monotonic() - started) * 1000), scored, evaluation_id))
        return _get(evaluation_id)


@router.put("/{evaluation_id}/like")
async def set_like(evaluation_id: str, payload: LikeUpdate):
    """Set or clear the shared like for a successful result."""
    with _connection() as conn:
        result = conn.execute("UPDATE scene_evaluations SET liked=? WHERE id=? AND status='succeeded'",
                              (int(payload.liked), evaluation_id))
    if not result.rowcount:
        raise HTTPException(status_code=404, detail="Successful evaluation not found.")
    return _get(evaluation_id)


@router.get("/{evaluation_id}/asset")
async def get_asset(evaluation_id: str):
    """Serve the GLB belonging to a successful evaluation."""
    item = _get(evaluation_id)
    if not item or item["status"] != "succeeded" or not re.fullmatch(r"[0-9a-f]{32}\.glb", item["asset_id"] or ""):
        raise HTTPException(status_code=404, detail="Evaluation asset not found.")
    path = scene_storage_dir() / item["asset_id"]
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Saved asset is no longer available.")
    return FileResponse(path, media_type="model/gltf-binary", filename=item["asset_id"])
