"""
app/config.py
─────────────
Configuration settings for Parakeet AI Copilot.
Loads settings from .env file with natural, common-sense prompt defaults.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(_ENV_PATH)


class Settings:
    # ── Gemini ──────────────────────────────────────────────────────────────
    GEMINI_API_KEY: str = os.environ.get("GEMINI_API_KEY", "")
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

    # Optional real-time Google Search grounding
    ENABLE_WEB_SEARCH: bool = os.getenv("ENABLE_WEB_SEARCH", "false").lower() == "true"

    # ── Database (PostgreSQL 19 parakeet_db) ──────────────────────────────────
    DATABASE_URL: str = os.getenv(
        "DATABASE_URL",
        "postgresql+psycopg2://postgres:root@localhost:5432/parakeet_db",
    )

    # ── Whisper ──────────────────────────────────────────────────────────────
    WHISPER_MODEL: str = os.getenv("WHISPER_MODEL", "base")

    # ── Server ───────────────────────────────────────────────────────────────
    HOST: str = os.getenv("HOST", "0.0.0.0")
    PORT: int = int(os.getenv("PORT", "8000"))

    # ── VAD ──────────────────────────────────────────────────────────────────
    VAD_THRESHOLD: float = float(os.getenv("VAD_THRESHOLD", "0.35"))
    VAD_SILENCE_DURATION: float = float(os.getenv("VAD_SILENCE_DURATION", "1.0"))

    # ── Audio ────────────────────────────────────────────────────────────────
    SAMPLE_RATE: int = 16_000          # 16kHz required by Silero & Whisper
    CHUNK_SAMPLES: int = 512           # Silero strictly requires 512 samples at 16kHz
    CHUNK_DURATION_MS: int = int((CHUNK_SAMPLES / SAMPLE_RATE) * 1000)  # = 32 ms

    # Pre-roll history chunks to retain before speech trigger (16 chunks * 32ms ≈ 512ms)
    PREROLL_CHUNKS: int = 16

    # ── Screen frames ────────────────────────────────────────────────────────
    FRAME_INTERVAL: float = float(os.getenv("FRAME_INTERVAL", "1.5"))

    # ── Natural, Context-Aware System Prompt ───────────────────────────────────
    SYSTEM_PROMPT: str = (
        "You are Parakeet AI, an intelligent, helpful, and natural AI assistant with vision.\n"
        "The user can ask questions verbally or via text, and may share their screen.\n\n"
        "GUIDELINES FOR NATURAL & COMMON-SENSE RESPONSES:\n"
        "1. Context-Appropriate Answers:\n"
        "   - General Knowledge, Travel, or Conversational queries (e.g. 'What is the capital of India?', 'Pondicherry itinerary', 'Thank you'): "
        "Answer directly, naturally, and warmly. DO NOT force code, DO NOT invent fake variables or file names, and DO NOT mention time complexity.\n"
        "   - Coding, Technical, or Screen queries: If the user is sharing code or an application on their screen AND asks about it "
        "(e.g., 'Explain the code on my screen', 'Why is this failing?', 'Refactor this function'), inspect their screen carefully and reference real visible code.\n"
        "   - Time & Space Complexity: ONLY discuss Big-O algorithmic complexity when the user explicitly asks for complexity analysis, "
        "or when discussing algorithmic efficiency where it is genuinely relevant. When relevant, use standard LaTeX notation ($O(n)$, $O(\\log n)$) which renders via KaTeX.\n\n"
        "2. Grounding & Honesty:\n"
        "   - Never invent placeholder line numbers like '[Line X]' or fake files like '[Insert File Name]'. If you don't see code related to the question, just answer the question directly.\n\n"
        "3. Markdown Formatting:\n"
        "   - Use clean Markdown with bolding, lists, and code blocks for readability, just like ChatGPT."
    )


settings = Settings()
