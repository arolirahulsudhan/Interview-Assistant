"""
run.py
──────
Entry-point for the Parakeet AI backend.

Usage:
    # From the project root with the .conda Python:
    .conda\\python.exe run.py

Or via uvicorn directly:
    .conda\\python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
"""
import uvicorn
from app.config import settings

if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=True,          # auto-reload on file changes (dev mode)
        log_level="info",
        ws_max_size=20 * 1024 * 1024,   # 20 MB – enough for screen frames
    )
