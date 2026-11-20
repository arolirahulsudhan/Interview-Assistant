"""
app/services/stt_service.py
───────────────────────────
Speech-to-Text using faster-whisper (local, CPU, free).

Design
------
• Singleton model loaded once at first call (~2–8 s depending on model size).
• `transcribe(pcm_bytes, duration_ms)` is the only public method.
• Runs synchronously (call it inside run_in_executor from the router).
• Returns a `TranscriptResult` dataclass with:
    - text          the full transcript string
    - language      detected language code  ("en", "hi", …)
    - language_prob confidence in that detection  (0–1)
    - duration_ms   audio segment length passed in
    - segments      list of (start, end, text) tuples for fine-grained use

Audio format expected
---------------------
  raw Int16 PCM @ 16000 Hz, mono  (matches frontend ScriptProcessorNode output)

Minimum audio length
--------------------
  Segments shorter than MIN_DURATION_MS are skipped — they are almost always
  noise, breath, or microphone click artefacts, not real speech.

Whisper model sizes (trade-off: accuracy vs. speed)
----------------------------------------------------
  tiny   (~40 MB)   – fastest, noticeable errors
  base   (~150 MB)  – good for English, recommended default
  small  (~480 MB)  – near-perfect English, 2–4× slower than base
  medium (~1.5 GB)  – excellent multilingual
  large-v3 (~3 GB) – state-of-the-art, needs ≥8 GB RAM

Set WHISPER_MODEL=base in .env to start; change later if needed.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from app.config import settings

logger = logging.getLogger("parakeet.stt")

# Minimum speech segment to bother transcribing (ms)
MIN_DURATION_MS = 400

# Beam size: higher = more accurate but slower  (5 is whisper default)
BEAM_SIZE = 5

# faster-whisper compute type for CPU (int8 is fastest with minimal quality loss)
COMPUTE_TYPE = "int8"


# ─────────────────────────────────────────────────────────────────────────────
# Result dataclass
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class TranscriptResult:
    text: str
    language: str
    language_prob: float
    duration_ms: int
    segments: list[tuple[float, float, str]] = field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        return not self.text.strip()


# ─────────────────────────────────────────────────────────────────────────────
# Singleton STT service
# ─────────────────────────────────────────────────────────────────────────────
class STTService:
    """
    Wraps faster-whisper.  Thread-safe (model is stateless for inference).
    Always call from a thread-pool executor, never from the event loop thread.
    """

    def __init__(self) -> None:
        self._model = None
        self._loaded = False
        self._model_name = settings.WHISPER_MODEL

    # ── Model loading ────────────────────────────────────────────────────────
    def load(self) -> None:
        """Load the Whisper model (blocking, call once from executor)."""
        if self._loaded:
            return
        logger.info("Loading faster-whisper model '%s' …", self._model_name)
        from faster_whisper import WhisperModel  # type: ignore

        self._model = WhisperModel(
            self._model_name,
            device="cpu",
            compute_type=COMPUTE_TYPE,
        )
        self._loaded = True
        logger.info("faster-whisper '%s' loaded ✓", self._model_name)

    # ── Main entry-point ─────────────────────────────────────────────────────
    def transcribe(
        self,
        pcm_bytes: bytes,
        duration_ms: int,
        language: Optional[str] = None,
    ) -> Optional[TranscriptResult]:
        """
        Transcribe raw Int16 PCM bytes.

        Parameters
        ----------
        pcm_bytes   : raw 16-bit little-endian PCM @ 16 kHz
        duration_ms : length of the audio segment in ms
        language    : ISO-639-1 code to force a language, or None to auto-detect

        Returns
        -------
        TranscriptResult or None if the segment is too short / empty.
        """
        self.load()  # no-op after first call

        # ── Guard: skip very short segments ──────────────────────────────────
        if duration_ms < MIN_DURATION_MS or len(pcm_bytes) < 2:
            logger.debug(
                "STT skipped: segment too short (%dms < %dms min)",
                duration_ms,
                MIN_DURATION_MS,
            )
            return None

        # ── Convert Int16 PCM → float32 numpy array in [-1, 1] ───────────────
        pcm_i16 = np.frombuffer(pcm_bytes, dtype=np.int16)
        audio_f32 = pcm_i16.astype(np.float32) / 32768.0

        # ── Transcribe ────────────────────────────────────────────────────────
        logger.info(
            "STT transcribing %.2f s of audio (model=%s) …",
            len(audio_f32) / settings.SAMPLE_RATE,
            self._model_name,
        )

        transcribe_kwargs: dict = dict(
            beam_size=BEAM_SIZE,
            vad_filter=True,                   # Silero VAD inside Whisper too (double-check)
            vad_parameters=dict(
                min_silence_duration_ms=300,
                speech_pad_ms=200,
            ),
            word_timestamps=False,
            condition_on_previous_text=False,  # prevents hallucination carry-over
        )
        if language:
            transcribe_kwargs["language"] = language

        segments_gen, info = self._model.transcribe(audio_f32, **transcribe_kwargs)

        # Materialise the lazy generator
        raw_segments = list(segments_gen)

        full_text = " ".join(seg.text.strip() for seg in raw_segments).strip()
        segment_tuples = [
            (seg.start, seg.end, seg.text.strip()) for seg in raw_segments
        ]

        result = TranscriptResult(
            text=full_text,
            language=info.language,
            language_prob=round(info.language_probability, 3),
            duration_ms=duration_ms,
            segments=segment_tuples,
        )

        # Console print for easy debugging
        print(
            f"\n[STT] ✏  \"{full_text}\"\n"
            f"      lang={info.language} ({info.language_probability:.0%})  "
            f"duration={duration_ms}ms",
            flush=True,
        )

        return result

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def model_name(self) -> str:
        return self._model_name


# ── Module-level singleton ────────────────────────────────────────────────────
_stt_service: Optional[STTService] = None


def get_stt_service() -> STTService:
    """Return the shared STTService singleton (created on first call)."""
    global _stt_service
    if _stt_service is None:
        _stt_service = STTService()
    return _stt_service
