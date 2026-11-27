"""
app/services/llm_service.py
───────────────────────────
Google Gemini multimodal streaming via google-genai SDK 1.x.
Includes:
- Persistent Long-Term Memory injection (learns day-to-day)
- Mathematical formatting instructions for KaTeX rendering
- Optional Google Search Grounding with automatic quota fallback
"""
from __future__ import annotations

import base64
import logging
import time
from typing import AsyncIterator, Optional

from app.config import settings
from app.services.memory_service import get_memory_service

logger = logging.getLogger("parakeet.llm")

MAX_HISTORY_TURNS = 6
_TEMPERATURE = 0.3
_MAX_TOKENS = 4096
_TOP_P = 0.95


class LLMService:
    """Async wrapper around google-genai client with memory and web search support."""

    def __init__(self) -> None:
        self._client = None

    def _get_client(self):
        if self._client is None:
            from google import genai  # type: ignore
            self._client = genai.Client(api_key=settings.GEMINI_API_KEY)
            print(f"[LLM Init] ✅ Gemini client initialised (model={settings.GEMINI_MODEL})", flush=True)
        return self._client

    @staticmethod
    def _safety_settings():
        from google.genai import types  # type: ignore
        return [
            types.SafetySetting(category="HARM_CATEGORY_HARASSMENT", threshold="BLOCK_ONLY_HIGH"),
            types.SafetySetting(category="HARM_CATEGORY_HATE_SPEECH", threshold="BLOCK_ONLY_HIGH"),
            types.SafetySetting(category="HARM_CATEGORY_SEXUALLY_EXPLICIT", threshold="BLOCK_ONLY_HIGH"),
            types.SafetySetting(category="HARM_CATEGORY_DANGEROUS_CONTENT", threshold="BLOCK_ONLY_HIGH"),
        ]

    @staticmethod
    def _build_history_contents(history: list[dict]) -> list:
        from google.genai import types  # type: ignore
        contents = []
        for turn in history:
            contents.append(
                types.Content(
                    role="user",
                    parts=[types.Part.from_text(text=turn["user"])],
                )
            )
            contents.append(
                types.Content(
                    role="model",
                    parts=[types.Part.from_text(text=turn["model"])],
                )
            )
        return contents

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
                print(f"[LLM Input] 🖼️ Attached screen frame ({len(img_bytes) / 1024:.1f} KB JPEG)", flush=True)
            except Exception as exc:  # noqa: BLE001
                print(f"[LLM Input] ⚠️ Failed to decode screen frame: {exc}", flush=True)
        else:
            print("[LLM Input] ℹ️ Text query (no screen frame attached)", flush=True)

        # Pass user transcript cleanly without forcing artificial complexity instructions
        parts.append(types.Part.from_text(text=transcript))
        return types.Content(role="user", parts=parts)

    def _get_system_instruction(self) -> str:
        """Combines base copilot instructions with continuous long-term memory."""
        memory_context = get_memory_service().get_memory_context()
        if memory_context:
            return f"{settings.SYSTEM_PROMPT}\n\n{memory_context}"
        return settings.SYSTEM_PROMPT

    async def stream(
        self,
        transcript: str,
        b64_jpeg: Optional[str],
        history: list[dict],
    ) -> AsyncIterator[str]:
        from google.genai import types  # type: ignore

        client = self._get_client()

        has_image = b64_jpeg is not None
        image_kb = len(b64_jpeg) * 3 / 4 / 1024 if b64_jpeg else 0.0

        print(
            "\n" + "═" * 70 + "\n"
            f"[LLM Pipeline] 🚀 Submitting query to Gemini ({settings.GEMINI_MODEL})\n"
            f"  • User Query   : \"{transcript}\"\n"
            f"  • Screen Image : {'Yes (~' + f'{image_kb:.1f} KB)' if has_image else 'No'}\n"
            f"  • Web Search   : {'Enabled' if settings.ENABLE_WEB_SEARCH else 'Disabled'}\n"
            f"  • Prior Turns  : {len(history)}\n"
            + "═" * 70,
            flush=True,
        )

        contents = self._build_history_contents(history[-MAX_HISTORY_TURNS:])
        contents.append(self._build_user_content(transcript, b64_jpeg))

        # Optional Google Search Grounding
        tools = []
        if settings.ENABLE_WEB_SEARCH:
            tools.append(types.Tool(google_search=types.GoogleSearch()))

        config = types.GenerateContentConfig(
            system_instruction=self._get_system_instruction(),
            temperature=_TEMPERATURE,
            max_output_tokens=_MAX_TOKENS,
            top_p=_TOP_P,
            safety_settings=self._safety_settings(),
            tools=tools if tools else None,
        )

        start_time = time.monotonic()
        first_token_time: Optional[float] = None
        token_count = 0
        full_text = ""

        try:
            try:
                stream_res = await client.aio.models.generate_content_stream(
                    model=settings.GEMINI_MODEL,
                    contents=contents,
                    config=config,
                )
            except Exception as e:
                # If Google Search Grounding failed due to rate limits or unsupported model, fall back gracefully
                if tools:
                    print(f"[LLM Pipeline] ⚠️ Search grounding error ({e}), retrying without search tools...", flush=True)
                    config.tools = None
                    stream_res = await client.aio.models.generate_content_stream(
                        model=settings.GEMINI_MODEL,
                        contents=contents,
                        config=config,
                    )
                else:
                    raise e

            async for chunk in stream_res:
                token = getattr(chunk, "text", None)
                if token:
                    if first_token_time is None:
                        first_token_time = time.monotonic()
                        latency_ms = int((first_token_time - start_time) * 1000)
                        print(f"[LLM Stream] ⚡ First token in {latency_ms}ms", flush=True)

                    token_count += 1
                    full_text += token
                    yield token

            total_elapsed = time.monotonic() - start_time
            print(
                f"[LLM Stream] ✅ Finished in {total_elapsed:.2f}s | "
                f"Tokens: {token_count} | Chars: {len(full_text)}",
                flush=True,
            )

        except Exception as exc:
            err_str = str(exc)
            print(f"\n[LLM Stream Error] ❌ Gemini Error: {err_str}", flush=True)
            yield f"\n\n> ⚠️ **Gemini Error:** {err_str}"


_llm_service: Optional[LLMService] = None


def get_llm_service() -> LLMService:
    global _llm_service
    if _llm_service is None:
        _llm_service = LLMService()
    return _llm_service
