"""
app/main.py
───────────
FastAPI application entry-point for Parakeet AI Copilot.
Integrates:
- PostgreSQL database lifecycle (auto-creates tables in parakeet_db on startup)
- WebSocket real-time audio/screen/chat streaming
- REST API for feedback, fine-tuning dataset inspection, and continuous learning
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sqlalchemy import desc, select, text

from app.config import settings
from app.db.models import ConversationRecord, FineTuningData
from app.db.session import get_db_session, init_db
from app.routers import ws_router
from app.services.memory_service import get_memory_service

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("parakeet")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: ensure PostgreSQL tables exist and seed initial defaults
    try:
        init_db()
        get_memory_service().seed_initial_data_sync()
        print("[PostgreSQL] ✅ Database lifecycle initialized successfully.", flush=True)
    except Exception as exc:
        logger.warning("PostgreSQL init warning on startup: %s", exc)
    yield


# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Parakeet AI – Multimodal Copilot",
    version="2.0.0",
    description="Real-time screen + voice AI copilot backed by PostgreSQL.",
    lifespan=lifespan,
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Static files ─────────────────────────────────────────────────────────────
_STATIC_DIR = Path(__file__).resolve().parent.parent / "frontend" / "dist"
if _STATIC_DIR.exists():
    app.mount("/assets", StaticFiles(directory=str(_STATIC_DIR / "assets")), name="assets")

    @app.get("/", include_in_schema=False)
    async def serve_index() -> FileResponse:
        return FileResponse(str(_STATIC_DIR / "index.html"))
else:
    @app.get("/", include_in_schema=False)
    async def dev_root() -> dict:
        return {"status": "ok", "message": "Backend running. Open frontend separately."}

# ── WebSocket router ──────────────────────────────────────────────────────────
app.include_router(ws_router.router)


# ── REST API Endpoints ────────────────────────────────────────────────────────
@app.get("/health")
async def health() -> dict:
    return {"status": "healthy", "model": settings.GEMINI_MODEL, "database": "postgresql (parakeet_db)"}


class FeedbackPayload(BaseModel):
    turn_id: int
    feedback: str  # "thumbs_up" or "thumbs_down"


@app.post("/api/feedback")
async def record_feedback(payload: FeedbackPayload) -> dict:
    """Updates feedback on turn. If thumbs_up, pushes directly into finetuning_dataset table."""
    service = get_memory_service()
    success = service.record_feedback_sync(payload.turn_id, payload.feedback)
    return {
        "status": "ok" if success else "error",
        "turn_id": payload.turn_id,
        "feedback": payload.feedback,
        "pushed_to_finetuning": payload.feedback == "thumbs_up",
    }


@app.get("/api/stats")
async def get_stats() -> dict:
    """Returns live row counts for pgAdmin tables."""
    with get_db_session() as session:
        total_convs = session.execute(text("SELECT count(*) FROM conversations")).scalar() or 0
        total_ft = session.execute(text("SELECT count(*) FROM finetuning_dataset")).scalar() or 0
        user_prefs = session.execute(text("SELECT count(*) FROM user_preferences")).scalar() or 0
        return {
            "conversations_total": total_convs,
            "finetuning_dataset_total": total_ft,
            "user_preferences_total": user_prefs,
        }


@app.get("/api/conversations")
async def list_conversations(limit: int = 50) -> list[dict]:
    with get_db_session() as session:
        stmt = select(ConversationRecord).order_by(desc(ConversationRecord.id)).limit(limit)
        records = session.execute(stmt).scalars().all()
        return [
            {
                "id": r.id,
                "timestamp": r.timestamp.isoformat() if r.timestamp else None,
                "user_query": r.user_query,
                "model_response": r.model_response,
                "feedback": r.feedback,
                "status": r.status,
                "category": r.category,
            }
            for r in records
        ]


@app.get("/api/finetuning-dataset")
async def list_finetuning_records(limit: int = 50) -> list[dict]:
    with get_db_session() as session:
        stmt = select(FineTuningData).order_by(desc(FineTuningData.id)).limit(limit)
        records = session.execute(stmt).scalars().all()
        return [
            {
                "id": r.id,
                "conversation_id": r.conversation_id,
                "created_at": r.created_at.isoformat() if r.created_at else None,
                "user_query": r.user_query,
                "model_response": r.model_response,
                "category": r.category,
            }
            for r in records
        ]
