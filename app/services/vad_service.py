"""
app/services/vad_service.py
───────────────────────────
Voice Activity Detection using Silero-VAD 5.x.
Includes a Pre-Roll Ring Buffer (~500ms) to ensure the first words and syllables
of every question are NEVER clipped or lost.
"""
from __future__ import annotations

import collections
import logging
import time
from typing import Optional

import numpy as np

from app.config import settings

logger = logging.getLogger("parakeet.vad")

_CHUNK_SAMPLES = settings.CHUNK_SAMPLES  # 512 samples = 32ms at 16kHz


class VADSession:
    """Holds per-WebSocket-connection VAD state with pre-roll history."""

    def __init__(self) -> None:
        # Ring buffer for accumulated speech in the active turn
        self.speech_buffer: bytearray = bytearray()

        # Pre-roll ring buffer: keeps last PREROLL_CHUNKS (16 chunks * 32ms ≈ 512ms)
        # of raw Int16 PCM audio so consonants/words leading into speech trigger are preserved.
        self.preroll_buffer: collections.deque[bytes] = collections.deque(
            maxlen=settings.PREROLL_CHUNKS
        )

        # Leftover bytes from previous chunk (not yet a full 512-sample window)
        self.remainder: bytes = b""

        # State flags
        self.in_speech: bool = False
        self.speech_start_time: float = 0.0
        self.last_voice_time: float = 0.0

        # Latest raw Silero probability
        self.last_prob: float = 0.0
        self._chunk_count: int = 0

    def reset_speech(self) -> None:
        self.speech_buffer = bytearray()
        self.in_speech = False
        self.speech_start_time = 0.0

    def elapsed_speech_ms(self) -> int:
        if self.speech_start_time <= 0:
            return 0
        return int((time.monotonic() - self.speech_start_time) * 1000)


class VADService:
    """Wraps the Silero-VAD model with pre-roll padding and robust state tracking."""

    def __init__(self) -> None:
        self._model = None
        self._loaded = False
        self._threshold = settings.VAD_THRESHOLD
        self._silence_dur = settings.VAD_SILENCE_DURATION

    def _load(self) -> None:
        if self._loaded:
            return
        logger.info("Loading Silero-VAD model …")
        try:
            from silero_vad import load_silero_vad  # type: ignore
            self._model = load_silero_vad()
            self._model.eval()
            logger.info("Silero-VAD loaded ✓")
        except ImportError:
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

    def process_chunk(
        self,
        session: VADSession,
        raw_bytes: bytes,
    ) -> list[str]:
        import torch

        self._load()

        events: list[str] = []
        now = time.monotonic()

        data = session.remainder + raw_bytes
        session.remainder = b""

        # 512 samples * 2 bytes per sample = 1024 bytes
        byte_window = _CHUNK_SAMPLES * 2
        offset = 0

        while offset + byte_window <= len(data):
            window_bytes = data[offset : offset + byte_window]
            offset += byte_window
            session._chunk_count += 1

            pcm_i16 = np.frombuffer(window_bytes, dtype=np.int16)
            pcm_f32 = pcm_i16.astype(np.float32) / 32768.0
            tensor = torch.from_numpy(pcm_f32)

            rms = float(np.sqrt(np.mean(pcm_f32 ** 2)))

            with torch.no_grad():
                prob: float = self._model(tensor, settings.SAMPLE_RATE).item()

            session.last_prob = prob

            # State Machine: Silence vs Speech
            if prob >= self._threshold:
                session.last_voice_time = now

                if not session.in_speech:
                    # SILENCE -> SPEECH TRIGGER
                    session.in_speech = True
                    session.speech_start_time = now

                    # PREPEND PRE-ROLL AUDIO:
                    # Retrieve the previous ~500ms of audio buffered prior to the trigger
                    session.speech_buffer = bytearray()
                    for pre_chunk in session.preroll_buffer:
                        session.speech_buffer.extend(pre_chunk)
                    session.preroll_buffer.clear()

                    events.append("speech_start")
                    print(
                        f"\n[VAD] ▶ SPEECH DETECTED (prob={prob:.2f}, rms={rms:.4f}) "
                        f"[Pre-roll restored: {len(session.speech_buffer)} bytes]",
                        flush=True,
                    )

            else:
                if session.in_speech:
                    silent_for = now - session.last_voice_time
                    if silent_for >= self._silence_dur:
                        # SPEECH -> SILENCE TRIGGER
                        duration_ms = session.elapsed_speech_ms()
                        session.in_speech = False
                        events.append("speech_end")
                        print(
                            f"[VAD] ■ SPEECH END (duration={duration_ms}ms, "
                            f"total_bytes={len(session.speech_buffer)})",
                            flush=True,
                        )

            # Audio accumulation:
            if session.in_speech:
                session.speech_buffer.extend(window_bytes)
            else:
                # Maintain rolling pre-roll history while in silence
                session.preroll_buffer.append(window_bytes)

        session.remainder = data[offset:]
        return events

    def get_speech_audio(self, session: VADSession) -> bytes:
        audio = bytes(session.speech_buffer)
        session.speech_buffer = bytearray()
        return audio

    @property
    def is_loaded(self) -> bool:
        return self._loaded


_vad_service: Optional[VADService] = None


def get_vad_service() -> VADService:
    global _vad_service
    if _vad_service is None:
        _vad_service = VADService()
    return _vad_service
