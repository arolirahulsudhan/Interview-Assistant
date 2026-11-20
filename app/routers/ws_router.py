"""
app/routers/ws_router.py
────────────────────────
WebSocket endpoint – Phase 4 (complete pipeline: VAD → STT → Gemini streaming).

Full message protocol
─────────────────────
Inbound (frontend → backend):
  Binary frame          → raw Int16 PCM audio (16kHz, mono)
  JSON {type:"image"}   → base64 JPEG screen frame
  JSON {type:"audio"}   → base64-encoded PCM (fallback)
  JSON {type:"ping"}    → keepalive

Outbound (backend → frontend):
  {type:"connected"}    → handshake + config
  {type:"speech_start"} → VAD detected voice
  {type:"speech_end"}   → VAD detected silence
  {type:"vad_debug"}    → raw Silero probability (drives live meter)
  {type:"status"}       → "Transcribing…" / "Thinking…" status bar
  {type:"transcript"}   → Whisper transcript
  {type:"stt_skipped"}  → segment too short / empty
  {type:"token"}        → one Gemini streaming token       ← NEW Phase 4
  {type:"llm_done"}     → Gemini stream complete           ← NEW Phase 4
  {type:"ack"}          → receipt confirmation
  {type:"error"}        → error detail
  {type:"pong"}         → keepalive reply

Complete pipeline (Phase 4)
───────────────────────────
  Frontend mic PCM
    → VAD (Silero, executor)
        → speech_end event
            → _run_stt_pipeline()   [background task]
                → Whisper (executor)
                    → transcript message → frontend
                        → _on_transcript()
                            → Gemini async stream
                                → token messages → frontend (streamed)
                                → llm_done
                                → history updated

Conversation history
────────────────────
  Per-connection session["history"] holds a list of
  {"user": str, "model": str} dicts (last MAX_HISTORY_TURNS exchanges).
  The LLM service uses these to give context-aware answers.
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.config import settings
from app.models.messages import (
    AckMessage,
    ConnectedMessage,
    ErrorMessage,
    LLMDoneMessage,
    PongMessage,
    SpeechEndMessage,
    SpeechStartMessage,
    STTSkippedMessage,
    StatusMessage,
    TokenMessage,
    TranscriptMessage,
    VADDebugMessage,
)
from app.services.vad_service import VADSession, get_vad_service
from app.services.stt_service import get_stt_service
from app.services.llm_service import get_llm_service, MAX_HISTORY_TURNS

logger = logging.getLogger("parakeet.ws")
router = APIRouter()

# Thread-pool for CPU-bound work: VAD + Whisper
# (Gemini uses the async client — no thread needed)
_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="parakeet-cpu")


# ─────────────────────────────────────────────────────────────────────────────
# Connection manager
# ─────────────────────────────────────────────────────────────────────────────
class ConnectionManager:
    def __init__(self) -> None:
        self.active: list[WebSocket] = []

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self.active.append(ws)
        logger.info("Client connected. Active: %d", len(self.active))

    def disconnect(self, ws: WebSocket) -> None:
        if ws in self.active:
            self.active.remove(ws)
        logger.info("Client disconnected. Active: %d", len(self.active))

    async def send(self, ws: WebSocket, payload: dict) -> None:
        if ws not in self.active:
            return
        try:
            await ws.send_text(json.dumps(payload))
        except Exception as exc:  # noqa: BLE001
            logger.debug("send() failed: %s", exc)


manager = ConnectionManager()


# ─────────────────────────────────────────────────────────────────────────────
# Per-connection session state
# ─────────────────────────────────────────────────────────────────────────────
def _new_session() -> dict[str, Any]:
    return {
        # VAD per-connection state
        "vad": VADSession(),
        # Latest screen frame (base64 JPEG) — updated on every image message
        "latest_frame": None,
        # Raw PCM bytes from last speech segment
        "pending_audio": b"",
        "pending_audio_duration_ms": 0,
        # Re-entrancy guard: True while Whisper or Gemini is running
        "processing": False,
        # Conversation history: list of {"user": str, "model": str}
        "history": [],
    }


# ─────────────────────────────────────────────────────────────────────────────
# Audio → VAD handler
# ─────────────────────────────────────────────────────────────────────────────
# Counter for periodic audio-received log (1 per 100 chunks ≈ every 3s)
_audio_chunk_counter: dict = {}


async def handle_audio(ws: WebSocket, raw_bytes: bytes, session: dict) -> None:
    """
    Route each audio chunk through Silero VAD (non-blocking via executor).
    On speech_end → fire off the STT→LLM pipeline as a background task.
    Errors are caught per-chunk so a bad frame never kills the WebSocket.
    """
    # ── Periodic receipt log (every 100 chunks) ───────────────────────────────
    ws_id = id(ws)
    _audio_chunk_counter[ws_id] = _audio_chunk_counter.get(ws_id, 0) + 1
    if _audio_chunk_counter[ws_id] % 100 == 1:
        logger.info(
            "[Audio] chunk #%d received (%d bytes) — VAD active",
            _audio_chunk_counter[ws_id],
            len(raw_bytes),
        )

    vad = get_vad_service()
    vad_session: VADSession = session["vad"]
    loop = asyncio.get_event_loop()

    try:
        events: list[str] = await loop.run_in_executor(
            _executor, vad.process_chunk, vad_session, raw_bytes
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("VAD error on chunk (skipping): %s", exc)
        return  # skip this chunk — don't crash the WebSocket

    for event in events:
        if event == "speech_start":
            print("\n[VAD] ▶ speech_start", flush=True)
            await manager.send(ws, SpeechStartMessage().model_dump())

        elif event == "speech_end":
            duration_ms = vad_session.elapsed_speech_ms()
            pcm_bytes   = vad.get_speech_audio(vad_session)

            session["pending_audio"]             = pcm_bytes
            session["pending_audio_duration_ms"] = duration_ms

            print(
                f"[VAD] ■ speech_end  duration={duration_ms}ms  "
                f"bytes={len(pcm_bytes)}",
                flush=True,
            )
            await manager.send(ws, SpeechEndMessage(duration_ms=duration_ms).model_dump())

            asyncio.ensure_future(
                _run_stt_pipeline(ws, session, pcm_bytes, duration_ms)
            )

    # Live probability → frontend VAD meter
    await manager.send(
        ws,
        VADDebugMessage(
            prob=round(vad_session.last_prob, 3),
            in_speech=vad_session.in_speech,
        ).model_dump(),
    )


# ─────────────────────────────────────────────────────────────────────────────
# STT pipeline  (Phase 3)
# ─────────────────────────────────────────────────────────────────────────────
async def _run_stt_pipeline(
    ws: WebSocket,
    session: dict,
    pcm_bytes: bytes,
    duration_ms: int,
) -> None:
    """Runs Whisper in executor; on success calls _on_transcript()."""
    if session["processing"]:
        logger.warning(
            "Pipeline busy — dropping %dms segment. "
            "Raise VAD_SILENCE_DURATION if this recurs.",
            duration_ms,
        )
        return

    from app.services.stt_service import MIN_DURATION_MS
    if duration_ms < MIN_DURATION_MS:
        await manager.send(
            ws,
            STTSkippedMessage(
                reason=f"Too short ({duration_ms}ms < {MIN_DURATION_MS}ms)",
                duration_ms=duration_ms,
            ).model_dump(),
        )
        return

    session["processing"] = True
    loop = asyncio.get_event_loop()

    try:
        await manager.send(ws, StatusMessage(text="Transcribing…").model_dump())

        result = await loop.run_in_executor(
            _executor,
            get_stt_service().transcribe,
            pcm_bytes,
            duration_ms,
            None,  # auto-detect language
        )

        if result is None or result.is_empty:
            await manager.send(
                ws,
                STTSkippedMessage(
                    reason="Empty transcript (noise or silence)",
                    duration_ms=duration_ms,
                ).model_dump(),
            )
            return

        # Send transcript → frontend renders user bubble + starts AI bubble
        await manager.send(
            ws,
            TranscriptMessage(
                text=result.text,
                language=result.language,
                duration_ms=result.duration_ms,
            ).model_dump(),
        )

        # Pass to Gemini  (session["processing"] stays True through LLM too)
        await _on_transcript(ws, session, result.text)

    except Exception as exc:  # noqa: BLE001
        logger.exception("STT pipeline error: %s", exc)
        await manager.send(
            ws, ErrorMessage(message=f"Transcription error: {exc}").model_dump()
        )
    finally:
        session["processing"] = False


# ─────────────────────────────────────────────────────────────────────────────
# Gemini multimodal streaming pipeline  (Phase 4)
# ─────────────────────────────────────────────────────────────────────────────
async def _on_transcript(ws: WebSocket, session: dict, transcript: str) -> None:
    """
    Takes a clean Whisper transcript + the latest screen frame and streams
    a Gemini response token-by-token to the frontend.

    History is updated after each successful exchange so follow-up questions
    have full context (up to MAX_HISTORY_TURNS prior turns).
    """
    llm = get_llm_service()
    b64_jpeg: str | None = session.get("latest_frame")
    history: list[dict]  = session.get("history", [])

    # Notify frontend
    await manager.send(ws, StatusMessage(text="Thinking…").model_dump())

    # Collect tokens for history storage
    full_model_response: list[str] = []

    try:
        async for token in llm.stream(transcript, b64_jpeg, history):
            full_model_response.append(token)
            await manager.send(ws, TokenMessage(text=token).model_dump())

        # Signal end of stream
        await manager.send(ws, LLMDoneMessage().model_dump())
        await manager.send(ws, StatusMessage(text="Ready").model_dump())

        # Store exchange in history (text only — no image in history)
        model_text = "".join(full_model_response)
        if model_text.strip():
            session["history"].append({
                "user":  transcript,
                "model": model_text,
            })
            # Trim to rolling window
            if len(session["history"]) > MAX_HISTORY_TURNS:
                session["history"] = session["history"][-MAX_HISTORY_TURNS:]

    except Exception as exc:  # noqa: BLE001
        logger.exception("LLM pipeline error: %s", exc)
        await manager.send(
            ws, ErrorMessage(message=f"LLM error: {exc}").model_dump()
        )
        await manager.send(ws, LLMDoneMessage().model_dump())


# ─────────────────────────────────────────────────────────────────────────────
# Image handler
# ─────────────────────────────────────────────────────────────────────────────
async def handle_image(ws: WebSocket, b64_jpeg: str, session: dict) -> None:
    """Store the latest screen frame; Gemini picks it up on the next transcript."""
    session["latest_frame"] = b64_jpeg
    logger.debug("Screen frame stored: %d b64 chars", len(b64_jpeg))


# ─────────────────────────────────────────────────────────────────────────────
# WebSocket route
# ─────────────────────────────────────────────────────────────────────────────
@router.websocket("/ws")
async def websocket_endpoint(ws: WebSocket) -> None:
    await manager.connect(ws)
    session = _new_session()
    loop = asyncio.get_event_loop()

    # Handshake
    await manager.send(
        ws,
        ConnectedMessage(
            message="Parakeet AI backend ready.",
            config={
                "sample_rate":        settings.SAMPLE_RATE,
                "frame_interval":     settings.FRAME_INTERVAL,
                "vad_threshold":      settings.VAD_THRESHOLD,
                "vad_silence_duration": settings.VAD_SILENCE_DURATION,
                "chunk_samples":      settings.CHUNK_SAMPLES,
                "whisper_model":      settings.WHISPER_MODEL,
                "gemini_model":       settings.GEMINI_MODEL,
            },
        ).model_dump(),
    )

    # Pre-warm VAD + Whisper in background (Gemini client is lazy + stateless)
    loop.run_in_executor(_executor, get_vad_service()._load)
    loop.run_in_executor(_executor, get_stt_service().load)
    # Warm Gemini client (just constructs the HTTP client, negligible)
    get_llm_service()._get_client()

    try:
        while True:
            try:
                message = await ws.receive()
            except RuntimeError:
                # WebSocket already closed — exit cleanly
                break

            if message.get("type") == "websocket.disconnect":
                break

            if "bytes" in message and message["bytes"] is not None:
                await handle_audio(ws, message["bytes"], session)

            elif "text" in message and message["text"] is not None:
                try:
                    data: dict = json.loads(message["text"])
                except json.JSONDecodeError:
                    await manager.send(ws, ErrorMessage(message="Invalid JSON").model_dump())
                    continue

                msg_type: str = data.get("type", "")

                if msg_type == "image":
                    b64 = data.get("data", "")
                    await handle_image(ws, b64, session)
                    await manager.send(
                        ws, AckMessage(subtype="image", chars=len(b64)).model_dump()
                    )

                elif msg_type == "audio":
                    raw = base64.b64decode(data.get("data", ""))
                    await handle_audio(ws, raw, session)

                elif msg_type == "ping":
                    await manager.send(ws, PongMessage().model_dump())

                elif msg_type == "clear_history":
                    # Let the frontend send this to reset conversation context
                    session["history"] = []
                    logger.info("Conversation history cleared")
                    await manager.send(
                        ws, StatusMessage(text="History cleared").model_dump()
                    )

                else:
                    logger.warning("Unknown msg type: %s", msg_type)
                    await manager.send(
                        ws,
                        ErrorMessage(message=f"Unknown type: {msg_type}").model_dump(),
                    )

    except WebSocketDisconnect:
        pass
    except Exception as exc:  # noqa: BLE001
        logger.exception("WebSocket error: %s", exc)
    finally:
        manager.disconnect(ws)
        _audio_chunk_counter.pop(id(ws), None)
        logger.info("Session cleaned up")
