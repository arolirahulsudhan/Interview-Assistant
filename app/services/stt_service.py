"""
app/services/stt_service.py
───────────────────────────
Speech-to-Text using faster-whisper.
Optimized with technical vocabulary priming (initial_prompt) and without destructive
double-VAD filtering to preserve every spoken word.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from app.config import settings

logger = logging.getLogger("parakeet.stt")

# Minimum speech segment to transcribe (ms)
MIN_DURATION_MS = 350
BEAM_SIZE = 5
COMPUTE_TYPE = "int8"

# Vocabulary priming to ensure technical coding terms are recognized accurately
WHISPER_INITIAL_PROMPT = (
    "Programming question, code review, algorithms, data structures, "
    "time complexity, Big-O notation, space complexity, JavaScript, Python, C++, Java, "
    "isPrime, loop condition, optimization, function explanation."
)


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


class STTService:
    """Wraps faster-whisper with domain vocabulary priming and clean segmentation."""

    def __init__(self) -> None:
        self._model = None
        self._loaded = False
        self._model_name = settings.WHISPER_MODEL

    def load(self) -> None:
        if self._loaded:
            return
        print(f"[STT Init] ⏳ Loading faster-whisper model '{self._model_name}' on CPU...", flush=True)
        from faster_whisper import WhisperModel  # type: ignore

        self._model = WhisperModel(
            self._model_name,
            device="cpu",
            compute_type=COMPUTE_TYPE,
        )
        self._loaded = True
        print(f"[STT Init] ✅ faster-whisper '{self._model_name}' ready!", flush=True)

    def transcribe(
        self,
        pcm_bytes: bytes,
        duration_ms: int,
        language: Optional[str] = None,
    ) -> Optional[TranscriptResult]:
        self.load()

        if duration_ms < MIN_DURATION_MS or len(pcm_bytes) < 2:
            print(f"[STT Step] ⏩ Audio segment too short ({duration_ms}ms < {MIN_DURATION_MS}ms). Skipped.", flush=True)
            return None

        # Convert Int16 PCM → float32 numpy array in [-1, 1]
        pcm_i16 = np.frombuffer(pcm_bytes, dtype=np.int16)
        audio_f32 = pcm_i16.astype(np.float32) / 32768.0

        print(
            f"[STT Step] 🎙️ Running Whisper on {duration_ms}ms audio "
            f"({len(audio_f32)} samples, {len(pcm_bytes)} bytes)...",
            flush=True,
        )
        start_t = time.monotonic()

        # vad_filter=False because Silero-VAD with pre-roll already cleanly segmented the speech.
        # Running vad_filter=True again caused Whisper to drop the first 500ms of words.
        transcribe_kwargs: dict = dict(
            beam_size=BEAM_SIZE,
            vad_filter=False,
            initial_prompt=WHISPER_INITIAL_PROMPT,
            word_timestamps=False,
            condition_on_previous_text=False,
        )
        if language:
            transcribe_kwargs["language"] = language

        segments_gen, info = self._model.transcribe(audio_f32, **transcribe_kwargs)
        raw_segments = list(segments_gen)
        elapsed = time.monotonic() - start_t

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

        print(
            f"[STT Step] ✅ Transcribed in {elapsed:.2f}s:\n"
            f"  • Transcript : \"{full_text}\"\n"
            f"  • Language   : {info.language} ({info.language_probability:.0%})",
            flush=True,
        )

        return result

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def model_name(self) -> str:
        return self._model_name


_stt_service: Optional[STTService] = None


def get_stt_service() -> STTService:
    global _stt_service
    if _stt_service is None:
        _stt_service = STTService()
    return _stt_service
