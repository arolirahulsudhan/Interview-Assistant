# Parakeet AI – Multimodal Copilot

A real-time AI coding and interview assistant that **watches your screen** and **listens to your voice**, powered by Gemini.

## Project Structure

```
Parakeet_AI_2_0/
├── .env                        ← Your secrets (copy from .env.example)
├── .env.example                ← Template — commit this, never .env
├── requirements.txt            ← Python dependencies
├── run.py                      ← Backend entry-point
│
├── app/
│   ├── config.py               ← Settings from .env
│   ├── main.py                 ← FastAPI app + static file serving
│   │
│   ├── models/
│   │   └── messages.py         ← Pydantic WebSocket message schemas
│   │
│   ├── routers/
│   │   └── ws_router.py        ← WebSocket endpoint (full pipeline)
│   │
│   └── services/
│       ├── vad_service.py      ← Silero-VAD singleton + per-session state
│       ├── stt_service.py      ← Faster-Whisper transcription
│       └── llm_service.py      ← Gemini multimodal streaming
│
└── frontend/
    └── dist/
        └── index.html          ← Single-page app (vanilla HTML/JS/Tailwind)
```

## Quick Start

### 1. Create your `.env`
```powershell
copy .env.example .env
# Edit .env → set GEMINI_API_KEY=your_key_here
```

### 2. Install dependencies
```powershell
.conda\python.exe -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

### 3. Run the backend
```powershell
.conda\python.exe run.py
```

### 4. Open the app
Navigate to [http://localhost:8000](http://localhost:8000)

---

## Complete Data Flow

```
🎙 Mic (16kHz PCM)              🖥 Screen (JPEG @ 1.5s)
      │                                   │
      ▼  Binary WS frame                  ▼  JSON {type:"image"}
┌─────────────────────────────────────────────────────┐
│              FastAPI WebSocket /ws                   │
│                                                      │
│  Audio → Silero VAD (ThreadPoolExecutor)             │
│    speech_start → frontend (VAD meter turns purple) │
│    speech_end   → buffer captured                   │
│                      │                               │
│    _run_stt_pipeline() [asyncio background task]    │
│      → "Transcribing…" status                       │
│      → faster-whisper (ThreadPoolExecutor)          │
│          → transcript message → frontend             │
│              → _on_transcript()                      │
│                  → "Thinking…" status                │
│                  → Gemini async stream               │
│                      → token messages → frontend    │
│                      → llm_done                     │
│                      → history updated              │
└─────────────────────────────────────────────────────┘
```

## Build Phases

| Phase | Status | Description |
|-------|--------|-------------|
| 1 | ✅ | Project setup, frontend, WebSocket boilerplate |
| 2 | ✅ | Silero VAD — speech boundary detection |
| 3 | ✅ | Faster-Whisper STT — local transcription |
| 4 | ✅ | Gemini multimodal streaming — real-time AI answers |

## Configuration (`.env`)

| Variable | Default | Description |
|---|---|---|
| `GEMINI_API_KEY` | *(required)* | Google AI Studio API key |
| `GEMINI_MODEL` | `gemini-1.5-flash` | Model (`gemini-1.5-flash` or `gemini-1.5-pro`) |
| `WHISPER_MODEL` | `base` | `tiny` / `base` / `small` / `medium` / `large-v3` |
| `VAD_THRESHOLD` | `0.5` | Silero probability threshold (0.3–0.9) |
| `VAD_SILENCE_DURATION` | `0.8` | Seconds of silence before `speech_end` fires |
| `FRAME_INTERVAL` | `1.5` | Seconds between screen frame captures |
| `PORT` | `8000` | Backend port |

## Tech Stack
- **Backend**: Python 3.10 · FastAPI · uvicorn · asyncio
- **VAD**: silero-vad 5.x (CPU, ~0.3 ms/chunk)
- **STT**: faster-whisper (CPU, int8 quantised)
- **LLM**: Google Gemini 1.5 Flash/Pro via `google-genai` async client
- **Frontend**: Vanilla HTML/JS + Tailwind CSS CDN + marked.js + highlight.js
