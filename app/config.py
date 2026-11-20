"""
app/config.py
─────────────
Loads all settings from the .env file (or environment) and exposes a
single `settings` object used throughout the application.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Load .env from the project root (two levels up from this file)
_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(_ENV_PATH)


class Settings:
    # ── Gemini ──────────────────────────────────────────────────────────────
    GEMINI_API_KEY: str = os.environ["GEMINI_API_KEY"]
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

    # ── Whisper ──────────────────────────────────────────────────────────────
    WHISPER_MODEL: str = os.getenv("WHISPER_MODEL", "base")

    # ── Server ───────────────────────────────────────────────────────────────
    HOST: str = os.getenv("HOST", "0.0.0.0")
    PORT: int = int(os.getenv("PORT", "8000"))

    # ── VAD ──────────────────────────────────────────────────────────────────
    VAD_THRESHOLD: float = float(os.getenv("VAD_THRESHOLD", "0.5"))
    VAD_SILENCE_DURATION: float = float(os.getenv("VAD_SILENCE_DURATION", "0.8"))

    # ── Audio ────────────────────────────────────────────────────────────────
    SAMPLE_RATE: int = 16_000          # Hz — must match frontend MediaRecorder
    CHUNK_SAMPLES: int = 512           # Silero-VAD strictly requires 512 samples at 16kHz
    CHUNK_DURATION_MS: int = int((CHUNK_SAMPLES / SAMPLE_RATE) * 1000)  # = 32 ms

    # ── Screen frames ────────────────────────────────────────────────────────
    FRAME_INTERVAL: float = float(os.getenv("FRAME_INTERVAL", "1.5"))

    # ── Gemini system prompt ──────────────────────────────────────────────────
    SYSTEM_PROMPT: str = (
        "You are Parakeet AI, an expert coding and interview assistant. "
        "The user will share their screen and ask questions verbally. "
        "Look carefully at the screenshot provided and the transcribed question, "
        "then give a concise, accurate answer. "
        "Format code blocks with the appropriate language tag. "
        "Be direct – answer the question asked without unnecessary preamble."
    )


settings = Settings()
