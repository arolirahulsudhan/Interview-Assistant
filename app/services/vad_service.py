"""
app/services/vad_service.py
───────────────────────────
Voice Activity Detection using Silero-VAD 5.x.

Design
------
• VADService is instantiated ONCE at application startup (singleton via
  module-level `get_vad_service()`).  Loading the model is slow (~2 s) so
  we do it lazily on the first audio chunk and cache it.

• Per-connection state lives in `VADSession`, one per WebSocket client.
  This keeps the service thread-safe (each session has its own buffers).

• Audio path (per chunk, 512 samples = 32 ms at 16 kHz):
    raw Int16 bytes → numpy float32 → torch tensor → model(tensor, sr)
    → probability float → state machine → events

State machine
─────────────
  SILENCE ──(prob ≥ threshold)──▶ SPEECH
  SPEECH  ──(prob < threshold for ≥ silence_duration)──▶ SILENCE

Events emitted (returned from `process_chunk`):
  "speech_start"   – transition SILENCE → SPEECH
  "speech_end"     – transition SPEECH  → SILENCE
  None             – no state change
"""
from __future__ import annotations

import logging
import time
from typing import Optional

import numpy as np

from app.config import settings

logger = logging.getLogger("parakeet.vad")

# Silero expects exactly 512 samples at 16 kHz
_CHUNK_SAMPLES = settings.CHUNK_SAMPLES  # 512


# ─────────────────────────────────────────────────────────────────────────────
# Per-connection session  (mutable state, NOT shared across clients)
# ─────────────────────────────────────────────────────────────────────────────
class VADSession:
    """Holds per-WebSocket-connection VAD state."""

    def __init__(self) -> None:
        # Ring buffer of raw Int16 PCM for the current speech segment
        self.speech_buffer: bytearray = bytearray()

        # Leftover bytes from previous chunk (not yet a full CHUNK_SAMPLES window)
        self.remainder: bytes = b""

        # State flags
        self.in_speech: bool = False
        self.speech_start_time: float = 0.0   # monotonic clock
        self.last_voice_time: float = 0.0     # last time prob ≥ threshold

        # Latest raw Silero probability (for debug overlay)
        self.last_prob: float = 0.0

        # Debug counters
        self._chunk_count: int = 0
        self._last_log_time: float = 0.0

    def reset_speech(self) -> None:
        self.speech_buffer = bytearray()
        self.in_speech = False
        self.speech_start_time = 0.0

    def elapsed_speech_ms(self) -> int:
        return int((time.monotonic() - self.speech_start_time) * 1000)


# ─────────────────────────────────────────────────────────────────────────────
# Singleton VAD service
# ─────────────────────────────────────────────────────────────────────────────
class VADService:
    """
    Wraps the Silero-VAD model.
    Call `process_chunk(session, pcm_int16_bytes)` from the WebSocket handler.
    """

    def __init__(self) -> None:
        self._model = None          # loaded lazily
        self._loaded = False
        self._threshold = settings.VAD_THRESHOLD
        self._silence_dur = settings.VAD_SILENCE_DURATION

    # ── Model loading ────────────────────────────────────────────────────────
    def _load(self) -> None:
        if self._loaded:
            return
        logger.info("Loading Silero-VAD model (first call) …")
        try:
            # silero-vad 5.x public API
            from silero_vad import load_silero_vad  # type: ignore
            self._model = load_silero_vad()
            self._model.eval()
            logger.info("Silero-VAD loaded ✓")
        except ImportError:
            # Fallback: load via torch.hub (older versions / offline)
            logger.warning("silero_vad package not found — falling back to torch.hub")
            import torch
            self._model, _ = torch.hub.load(
                repo_or_dir="snakers4/silero-vad",
                model="silero_vad",
                force_reload=False,
                onnx=False,
            )
            self._model.eval()
            logger.info("Silero-VAD (torch.hub) loaded ✓")
        self._loaded = True

    # ── Main entry-point ─────────────────────────────────────────────────────
    def process_chunk(
        self,
        session: VADSession,
        raw_bytes: bytes,
    ) -> list[str]:
        """
        Feed raw Int16 PCM bytes into the VAD for one WebSocket audio message.

        Returns a list of events that occurred during this call:
            []                   – nothing changed
            ["speech_start"]     – speech just began
            ["speech_end"]       – speech just ended
            (both can appear if a very short blip is processed in one call)
        """
        import torch  # imported here so startup is fast if VAD isn't used yet

        self._load()  # no-op after first call

        events: list[str] = []
        now = time.monotonic()

        # Combine leftover bytes from last call with new bytes
        data = session.remainder + raw_bytes
        session.remainder = b""

        # Walk through complete 512-sample (1024-byte) windows
        byte_window = _CHUNK_SAMPLES * 2  # int16 → 2 bytes per sample
        offset = 0

        while offset + byte_window <= len(data):
            window_bytes = data[offset : offset + byte_window]
            offset += byte_window

            session._chunk_count += 1

            # Int16 → float32 normalised [-1, 1]
            pcm_i16 = np.frombuffer(window_bytes, dtype=np.int16)
            pcm_f32 = pcm_i16.astype(np.float32) / 32768.0
            tensor = torch.from_numpy(pcm_f32)

            # Compute RMS for audio level diagnostic
            rms = float(np.sqrt(np.mean(pcm_f32 ** 2)))

            # Run Silero VAD
            with torch.no_grad():
                prob: float = self._model(tensor, settings.SAMPLE_RATE).item()

            session.last_prob = prob

            # ── Detailed logging every 50 chunks (~1.6s) ─────────────────────
            if session._chunk_count % 50 == 1:
                print(
                    f"[VAD] chunk#{session._chunk_count:04d}  "
                    f"prob={prob:.4f}  rms={rms:.4f}  "
                    f"in_speech={session.in_speech}  "
                    f"threshold={self._threshold}",
                    flush=True,
                )

            # Also log if any significant probability detected
            if prob > 0.1 and session._chunk_count % 10 == 1:
                print(
                    f"[VAD] ⚡ prob={prob:.4f}  rms={rms:.4f}  chunk#{session._chunk_count}",
                    flush=True,
                )

            # Warn if audio is basically silent (possible mic issue)
            if session._chunk_count <= 10 or session._chunk_count % 200 == 1:
                if rms < 0.001:
                    print(
                        f"[VAD] ⚠ Audio RMS very low ({rms:.5f}) — "
                        f"check microphone level! chunk#{session._chunk_count}",
                        flush=True,
                    )

            # ── State machine ────────────────────────────────────────────────
            if prob >= self._threshold:
                session.last_voice_time = now

                if not session.in_speech:
                    # SILENCE → SPEECH
                    session.in_speech = True
                    session.speech_start_time = now
                    session.speech_buffer = bytearray()
                    events.append("speech_start")
                    logger.info("VAD ▶ speech_start  (prob=%.2f, rms=%.4f)", prob, rms)

            else:
                # Below threshold — check if silence has lasted long enough
                if session.in_speech:
                    silent_for = now - session.last_voice_time
                    if silent_for >= self._silence_dur:
                        # SPEECH → SILENCE
                        duration_ms = session.elapsed_speech_ms()
                        session.in_speech = False
                        events.append("speech_end")
                        logger.info(
                            "VAD ■ speech_end  (duration=%dms, prob=%.2f)",
                            duration_ms,
                            prob,
                        )

            # Accumulate audio while speaking (include pre-roll for context)
            if session.in_speech:
                session.speech_buffer.extend(window_bytes)

        # Keep leftover bytes for next call
        session.remainder = data[offset:]
        return events

    # ── Accessors ────────────────────────────────────────────────────────────
    def get_speech_audio(self, session: VADSession) -> bytes:
        """Return a copy of the buffered speech PCM and reset the buffer."""
        audio = bytes(session.speech_buffer)
        session.speech_buffer = bytearray()
        return audio

    @property
    def is_loaded(self) -> bool:
        return self._loaded


# ── Module-level singleton ────────────────────────────────────────────────────
_vad_service: Optional[VADService] = None


def get_vad_service() -> VADService:
    """Return the shared VADService singleton."""
    global _vad_service
    if _vad_service is None:
        _vad_service = VADService()
    return _vad_service
