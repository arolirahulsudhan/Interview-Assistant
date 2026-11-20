"""
app/models/messages.py
──────────────────────
Pydantic schemas for every WebSocket message that flows between
the frontend and backend.  Used for type-safety and documentation.

Inbound  (frontend → backend):
  AudioChunk   – raw PCM bytes (sent as binary frame, not JSON)
  ImageFrame   – base64 JPEG screen capture
  PingMessage  – keepalive

Outbound (backend → frontend):
  ConnectedMessage   – handshake / config
  AckMessage         – receipt confirmation
  SpeechStartMessage – VAD detected speech start
  SpeechEndMessage   – VAD detected speech end
  TranscriptMessage  – Whisper transcript ready
  TokenMessage       – one streaming LLM token
  ErrorMessage       – something went wrong
  PongMessage        – keepalive response
"""
from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel


# ── Outbound message base ─────────────────────────────────────────────────────
class BaseOutbound(BaseModel):
    type: str


class ConnectedMessage(BaseOutbound):
    type: Literal["connected"] = "connected"
    message: str
    config: dict


class AckMessage(BaseOutbound):
    type: Literal["ack"] = "ack"
    subtype: str
    bytes: Optional[int] = None
    chars: Optional[int] = None


class SpeechStartMessage(BaseOutbound):
    type: Literal["speech_start"] = "speech_start"


class SpeechEndMessage(BaseOutbound):
    type: Literal["speech_end"] = "speech_end"
    duration_ms: int          # how long the speech segment was


class TranscriptMessage(BaseOutbound):
    type: Literal["transcript"] = "transcript"
    text: str
    language: Optional[str] = None
    duration_ms: int


class TokenMessage(BaseOutbound):
    type: Literal["token"] = "token"
    text: str


class LLMDoneMessage(BaseOutbound):
    type: Literal["llm_done"] = "llm_done"


class ErrorMessage(BaseOutbound):
    type: Literal["error"] = "error"
    message: str


class PongMessage(BaseOutbound):
    type: Literal["pong"] = "pong"


class VADDebugMessage(BaseOutbound):
    """Optional debug info streamed to frontend (shown in Debug Log panel)."""
    type: Literal["vad_debug"] = "vad_debug"
    prob: float               # raw Silero probability 0-1
    in_speech: bool


class StatusMessage(BaseOutbound):
    """Generic status update shown in the frontend status bar."""
    type: Literal["status"] = "status"
    text: str                 # e.g. "Transcribing…", "Thinking…"
    level: str = "info"       # "info" | "warn" | "error"


class STTSkippedMessage(BaseOutbound):
    """Sent when a speech segment was too short to transcribe."""
    type: Literal["stt_skipped"] = "stt_skipped"
    reason: str
    duration_ms: int
