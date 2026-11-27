"""
app/routers/ws_router.py
────────────────────────
WebSocket router coordinating real-time multimodal copilot:
Voice PCM -> Silero VAD (with Pre-Roll) -> Faster-Whisper -> Screen Frame -> Gemini Streaming.
Supports both spoken questions and typed text chat questions.
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import time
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

# Thread-pool for CPU-bound tasks (VAD + Whisper)
_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="parakeet-cpu")


class ConnectionManager:
    def __init__(self) -> None:
        self.active: list[WebSocket] = []

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self.active.append(ws)
        print(f"\n[WS Connected] 🟢 New client connected (active clients: {len(self.active)})", flush=True)

    def disconnect(self, ws: WebSocket) -> None:
        if ws in self.active:
            self.active.remove(ws)
        print(f"\n[WS Disconnected] 🔴 Client disconnected (active clients: {len(self.active)})", flush=True)

    async def send(self, ws: WebSocket, payload: dict) -> None:
        if ws not in self.active:
            return
        try:
            await ws.send_text(json.dumps(payload))
        except Exception as exc:  # noqa: BLE001
            logger.debug("send() failed: %s", exc)


manager = ConnectionManager()


def _new_session() -> dict[str, Any]:
    import uuid
    return {
        "session_id": str(uuid.uuid4())[:8],
        "vad": VADSession(),
        "latest_frame": None,
        "latest_frame_time": 0.0,
        "pending_audio": b"",
        "pending_audio_duration_ms": 0,
        "processing": False,
        "history": [],
        "frame_count": 0,
        "audio_chunks_received": 0,
    }


async def handle_audio(ws: WebSocket, raw_bytes: bytes, session: dict) -> None:
    session["audio_chunks_received"] += 1
    chunk_idx = session["audio_chunks_received"]

    vad = get_vad_service()
    vad_session: VADSession = session["vad"]
    loop = asyncio.get_event_loop()

    try:
        events: list[str] = await loop.run_in_executor(
            _executor, vad.process_chunk, vad_session, raw_bytes
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[VAD Error] ❌ Exception in VAD chunk #{chunk_idx}: {exc}", flush=True)
        return

    for event in events:
        if event == "speech_start":
            await manager.send(ws, SpeechStartMessage().model_dump())

        elif event == "speech_end":
            duration_ms = vad_session.elapsed_speech_ms()
            pcm_bytes = vad.get_speech_audio(vad_session)

            session["pending_audio"] = pcm_bytes
            session["pending_audio_duration_ms"] = duration_ms

            await manager.send(ws, SpeechEndMessage(duration_ms=duration_ms).model_dump())

            asyncio.ensure_future(
                _run_stt_pipeline(ws, session, pcm_bytes, duration_ms)
            )

    # Send VAD probability to frontend for UI visualization
    await manager.send(
        ws,
        VADDebugMessage(
            prob=round(vad_session.last_prob, 3),
            in_speech=vad_session.in_speech,
        ).model_dump(),
    )


async def _run_stt_pipeline(
    ws: WebSocket,
    session: dict,
    pcm_bytes: bytes,
    duration_ms: int,
) -> None:
    if session["processing"]:
        print(f"[Pipeline] ⚠️ Dropping {duration_ms}ms audio — another query is still processing.", flush=True)
        return

    from app.services.stt_service import MIN_DURATION_MS
    if duration_ms < MIN_DURATION_MS:
        print(f"[Pipeline] ⏩ Speech segment too short ({duration_ms}ms < {MIN_DURATION_MS}ms). Skipped.", flush=True)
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
        await manager.send(ws, StatusMessage(text="Transcribing speech…").model_dump())

        result = await loop.run_in_executor(
            _executor,
            get_stt_service().transcribe,
            pcm_bytes,
            duration_ms,
            None,
        )

        if result is None or result.is_empty:
            print("[Pipeline] ⚠️ Transcription returned empty text (silence / unintelligible noise).", flush=True)
            await manager.send(
                ws,
                STTSkippedMessage(
                    reason="Empty transcript (background noise or silence)",
                    duration_ms=duration_ms,
                ).model_dump(),
            )
            return

        # Notify frontend with user's speech transcript
        await manager.send(
            ws,
            TranscriptMessage(
                text=result.text,
                language=result.language,
                duration_ms=result.duration_ms,
            ).model_dump(),
        )

        # Hand off to Gemini LLM with the latest screen frame
        await _on_query(ws, session, result.text)

    except Exception as exc:  # noqa: BLE001
        print(f"[Pipeline Error] ❌ STT failure: {exc}", flush=True)
        await manager.send(
            ws, ErrorMessage(message=f"Transcription error: {exc}").model_dump()
        )
    finally:
        session["processing"] = False


async def _on_query(ws: WebSocket, session: dict, query_text: str) -> None:
    """Invokes Gemini streaming response given user query text (voice or chat) + screen frame."""
    llm = get_llm_service()
    b64_jpeg: str | None = session.get("latest_frame")
    history: list[dict] = session.get("history", [])

    frame_age_str = ""
    if b64_jpeg and session.get("latest_frame_time"):
        age_sec = time.monotonic() - session["latest_frame_time"]
        frame_age_str = f" (captured {age_sec:.1f}s ago)"

    print(
        f"\n[Pipeline] 💬 Query: \"{query_text}\"\n"
        f"[Pipeline] 🖼️ Frame: {'Yes' + frame_age_str if b64_jpeg else 'No screen frame available'}",
        flush=True,
    )

    await manager.send(ws, StatusMessage(text="Analyzing screen & formulating response…").model_dump())

    full_model_response: list[str] = []

    try:
        async for token in llm.stream(query_text, b64_jpeg, history):
            full_model_response.append(token)
            await manager.send(ws, TokenMessage(text=token).model_dump())

        await manager.send(ws, LLMDoneMessage().model_dump())
        await manager.send(ws, StatusMessage(text="Ready").model_dump())

        model_text = "".join(full_model_response)
        if model_text.strip():
            session["history"].append({
                "user": query_text,
                "model": model_text,
            })
            if len(session["history"]) > MAX_HISTORY_TURNS:
                session["history"] = session["history"][-MAX_HISTORY_TURNS:]

            # Record turn in PostgreSQL 'conversations' table
            from app.services.memory_service import get_memory_service
            turn_id = get_memory_service().record_turn_sync(
                user_query=query_text,
                model_response=model_text,
                has_screen=b64_jpeg is not None,
                session_id=session.get("session_id"),
            )
            print(f"[Pipeline] 💾 Saved turn #{turn_id} to PostgreSQL 'conversations' table", flush=True)

            # Send turn_saved event to frontend with the PostgreSQL ID
            if turn_id > 0:
                await manager.send(ws, {"type": "turn_saved", "turn_id": turn_id})

    except Exception as exc:  # noqa: BLE001
        print(f"[Pipeline Error] ❌ LLM pipeline error: {exc}", flush=True)
        await manager.send(
            ws, ErrorMessage(message=f"LLM error: {exc}").model_dump()
        )
        await manager.send(ws, LLMDoneMessage().model_dump())


async def handle_image(ws: WebSocket, b64_jpeg: str, session: dict) -> None:
    session["frame_count"] += 1
    session["latest_frame"] = b64_jpeg
    session["latest_frame_time"] = time.monotonic()
    kb_size = round(len(b64_jpeg) * 3 / 4 / 1024, 1)

    if session["frame_count"] == 1 or session["frame_count"] % 10 == 0:
        print(
            f"[Screen Frame] 📷 Frame #{session['frame_count']} stored ({kb_size} KB JPEG)",
            flush=True,
        )


@router.websocket("/ws")
async def websocket_endpoint(ws: WebSocket) -> None:
    await manager.connect(ws)
    session = _new_session()
    loop = asyncio.get_event_loop()

    # Handshake message
    await manager.send(
        ws,
        ConnectedMessage(
            message="Parakeet AI backend connected & ready.",
            config={
                "sample_rate": settings.SAMPLE_RATE,
                "frame_interval": settings.FRAME_INTERVAL,
                "vad_threshold": settings.VAD_THRESHOLD,
                "vad_silence_duration": settings.VAD_SILENCE_DURATION,
                "chunk_samples": settings.CHUNK_SAMPLES,
                "whisper_model": settings.WHISPER_MODEL,
                "gemini_model": settings.GEMINI_MODEL,
            },
        ).model_dump(),
    )

    # Pre-warm models asynchronously
    loop.run_in_executor(_executor, get_vad_service()._load)
    loop.run_in_executor(_executor, get_stt_service().load)
    get_llm_service()._get_client()

    try:
        while True:
            try:
                message = await ws.receive()
            except RuntimeError:
                break

            if message.get("type") == "websocket.disconnect":
                break

            if "bytes" in message and message["bytes"] is not None:
                await handle_audio(ws, message["bytes"], session)

            elif "text" in message and message["text"] is not None:
                try:
                    data: dict = json.loads(message["text"])
                except json.JSONDecodeError:
                    await manager.send(ws, ErrorMessage(message="Invalid JSON payload").model_dump())
                    continue

                msg_type: str = data.get("type", "")

                if msg_type == "image":
                    b64 = data.get("data", "")
                    await handle_image(ws, b64, session)
                    await manager.send(
                        ws, AckMessage(subtype="image", chars=len(b64)).model_dump()
                    )

                elif msg_type == "chat":
                    # Typed question from user
                    user_text = data.get("text", "").strip()
                    if user_text:
                        print(f"\n[Chat Input] ⌨️ Received typed question: \"{user_text}\"", flush=True)
                        asyncio.ensure_future(_on_query(ws, session, user_text))

                elif msg_type == "audio":
                    raw = base64.b64decode(data.get("data", ""))
                    await handle_audio(ws, raw, session)

                elif msg_type == "ping":
                    await manager.send(ws, PongMessage().model_dump())

                elif msg_type == "feedback":
                    turn_id = data.get("turn_id")
                    feedback_val = data.get("feedback")
                    if turn_id and feedback_val:
                        from app.services.memory_service import get_memory_service
                        success = get_memory_service().record_feedback_sync(int(turn_id), str(feedback_val))
                        await manager.send(
                            ws,
                            {"type": "feedback_ack", "turn_id": turn_id, "feedback": feedback_val, "success": success},
                        )

                elif msg_type == "clear_history":
                    session["history"] = []
                    print("[Session] 🧹 Conversation history cleared.", flush=True)
                    await manager.send(
                        ws, StatusMessage(text="Conversation history cleared").model_dump()
                    )

    except WebSocketDisconnect:
        pass
    except Exception as exc:  # noqa: BLE001
        print(f"[WS Error] ❌ Exception: {exc}", flush=True)
    finally:
        manager.disconnect(ws)
