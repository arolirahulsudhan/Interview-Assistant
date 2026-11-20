"""
app/main.py
───────────
FastAPI application entry-point.

Phase 1  – Serves the static frontend and opens the WebSocket endpoint.
           The endpoint is a stub: it echoes back what it receives so the
           frontend connection can be validated before the VAD / STT phases.

Phase 2+ – VAD, STT, and Gemini logic is wired in later phases.
"""
from __future__ import annotations

import logging
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.routers import ws_router

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("parakeet")

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Parakeet AI – Multimodal Copilot",
    version="0.1.0",
    description="Real-time screen + voice AI assistant powered by Gemini.",
)

# Allow the Vite/live-reload dev server (port 5173) during development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Static files (the React/HTML frontend build output) ───────────────────────
_STATIC_DIR = Path(__file__).resolve().parent.parent / "frontend" / "dist"
if _STATIC_DIR.exists():
    app.mount("/assets", StaticFiles(directory=str(_STATIC_DIR / "assets")), name="assets")

    @app.get("/", include_in_schema=False)
    async def serve_index() -> FileResponse:
        return FileResponse(str(_STATIC_DIR / "index.html"))
else:
    # During development the frontend is served by its own dev-server.
    @app.get("/", include_in_schema=False)
    async def dev_root() -> dict:
        return {"status": "ok", "message": "Backend running. Open frontend separately."}

# ── WebSocket router ──────────────────────────────────────────────────────────
app.include_router(ws_router.router)


@app.get("/health")
async def health() -> dict:
    return {"status": "healthy", "model": settings.GEMINI_MODEL}
