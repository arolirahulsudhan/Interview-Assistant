"""
app/services/llm_service.py
───────────────────────────
Google Gemini multimodal streaming via the google-genai SDK 1.x.

Design
------
• Client is created once (singleton) — API key is read from settings.
• `stream()` is an async generator that yields str tokens as they arrive.
• Supports:
    - Text-only queries (no screen frame)
    - Multimodal queries (screen JPEG + transcript text)
    - Per-session conversation history (last MAX_HISTORY_TURNS exchanges)
• Runs fully async (client.aio) — does NOT block the event loop.
• Safety settings are relaxed for coding/interview content (no blocking on
  code snippets that mention security, algorithms, etc.).

Conversation history
--------------------
Each session keeps a rolling list of (user_text, model_text) pairs.
History is passed as the `contents` list to Gemini so it can answer
follow-up questions in context.  Images are NOT included in history
(they are only sent for the current turn) to keep token usage low.

Usage (from ws_router)
----------------------
    llm = get_llm_service()
    async for token in llm.stream(transcript, b64_jpeg, session["history"]):
        await manager.send(ws, TokenMessage(text=token).model_dump())
    # After loop: append exchange to session["history"]
"""
from __future__ import annotations

import base64
import logging
from typing import AsyncIterator, Optional

from app.config import settings

logger = logging.getLogger("parakeet.llm")

# How many prior (user, model) pairs to keep per session
MAX_HISTORY_TURNS = 4

# Gemini generation parameters
_TEMPERATURE   = 0.7
_MAX_TOKENS    = 2048
_TOP_P         = 0.95


# ─────────────────────────────────────────────────────────────────────────────
# Singleton LLM service
# ─────────────────────────────────────────────────────────────────────────────
class LLMService:
    """
    Thin async wrapper around the google-genai client.
    Thread-safe: the genai client is stateless for inference.
    """

    def __init__(self) -> None:
        self._client = None

    # ── Lazy client init ─────────────────────────────────────────────────────
    def _get_client(self):
        if self._client is None:
            from google import genai  # type: ignore
            self._client = genai.Client(api_key=settings.GEMINI_API_KEY)
            logger.info("Gemini client initialised (model=%s)", settings.GEMINI_MODEL)
        return self._client

    # ── Build safety settings (permissive for dev/coding context) ─────────────
    @staticmethod
    def _safety_settings():
        from google.genai import types  # type: ignore
        return [
            types.SafetySetting(
                category="HARM_CATEGORY_HARASSMENT",
                threshold="BLOCK_ONLY_HIGH",
            ),
            types.SafetySetting(
                category="HARM_CATEGORY_HATE_SPEECH",
                threshold="BLOCK_ONLY_HIGH",
            ),
            types.SafetySetting(
                category="HARM_CATEGORY_SEXUALLY_EXPLICIT",
                threshold="BLOCK_ONLY_HIGH",
            ),
            types.SafetySetting(
                category="HARM_CATEGORY_DANGEROUS_CONTENT",
                threshold="BLOCK_ONLY_HIGH",
            ),
        ]

    # ── Build a types.Content list from history dicts ─────────────────────────
    @staticmethod
    def _build_history_contents(history: list[dict]) -> list:
        from google.genai import types  # type: ignore
        contents = []
        for turn in history:
            # User turn (text only — images stripped from history to save tokens)
            contents.append(
                types.Content(
                    role="user",
                    parts=[types.Part.from_text(text=turn["user"])],
                )
            )
            # Model turn
            contents.append(
                types.Content(
                    role="model",
                    parts=[types.Part.from_text(text=turn["model"])],
                )
            )
        return contents

    # ── Build the current user turn (optionally multimodal) ───────────────────
    @staticmethod
    def _build_user_content(transcript: str, b64_jpeg: Optional[str]):
        from google.genai import types  # type: ignore
        parts = []

        if b64_jpeg:
            try:
                img_bytes = base64.b64decode(b64_jpeg)
                parts.append(
                    types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg")
                )
                logger.debug(
                    "Image attached to Gemini request: %d bytes", len(img_bytes)
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to decode screen frame: %s — sending text only", exc)

        parts.append(types.Part.from_text(text=transcript))
        return types.Content(role="user", parts=parts)

    # ── Main streaming entry-point ────────────────────────────────────────────
    async def stream(
        self,
        transcript: str,
        b64_jpeg: Optional[str],
        history: list[dict],
    ) -> AsyncIterator[str]:
        """
        Async generator that yields raw text tokens from Gemini.

        Parameters
        ----------
        transcript  : the Whisper-transcribed question
        b64_jpeg    : base64-encoded JPEG of the user's screen (or None)
        history     : list of {"user": str, "model": str} dicts (prior turns)

        Yields
        ------
        str tokens — stream them directly to the WebSocket.
        """
        from google.genai import types  # type: ignore

        client = self._get_client()

        # Assemble contents: history context + current turn
        contents = self._build_history_contents(history[-MAX_HISTORY_TURNS:])
        contents.append(self._build_user_content(transcript, b64_jpeg))

        config = types.GenerateContentConfig(
            system_instruction=settings.SYSTEM_PROMPT,
            temperature=_TEMPERATURE,
            max_output_tokens=_MAX_TOKENS,
            top_p=_TOP_P,
            safety_settings=self._safety_settings(),
        )

        has_image = b64_jpeg is not None
        print(
            f"\n[LLM] ▶ Gemini request  model={settings.GEMINI_MODEL}"
            f"  image={'yes' if has_image else 'no'}"
            f"  history_turns={len(history)}"
            f"\n       Q: \"{transcript[:120]}{'…' if len(transcript)>120 else ''}\"",
            flush=True,
        )

        full_response = ""
        token_count = 0

        try:
            response_stream = await client.aio.models.generate_content_stream(
                model=settings.GEMINI_MODEL,
                contents=contents,
                config=config,
            )
            async for chunk in response_stream:
                # Extract text — chunk.text may be None on non-text parts
                token = getattr(chunk, "text", None)
                if token:
                    full_response += token
                    token_count += 1
                    yield token

        except Exception as exc:
            logger.exception("Gemini streaming error: %s", exc)
            # Yield an error marker so the frontend can display it inline
            yield f"\n\n> ⚠ **Gemini error:** {exc}"

        finally:
            print(
                f"[LLM] ■ Gemini done  tokens≈{token_count}"
                f"  response_len={len(full_response)}",
                flush=True,
            )

        # Return the full response so the caller can store it in history
        # (can't return from an async generator — caller must collect tokens)
        # We store it in a mutable container passed in by the router.
        # See: _on_transcript in ws_router.py for the collection pattern.


# ── Module-level singleton ────────────────────────────────────────────────────
_llm_service: Optional[LLMService] = None


def get_llm_service() -> LLMService:
    """Return the shared LLMService singleton."""
    global _llm_service
    if _llm_service is None:
        _llm_service = LLMService()
    return _llm_service
