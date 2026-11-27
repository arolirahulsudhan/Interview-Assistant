"""
app/db/export.py
────────────────
Exports approved conversation records from PostgreSQL 'parakeet_db'
into the Google AI Studio / Vertex AI JSONL format.
"""
import argparse
import json
from pathlib import Path
from typing import Optional

from sqlalchemy import select

from app.db.models import ConversationRecord
from app.db.session import get_db_session, init_db


def export_dataset(
    output_path: Path,
    status: str = "approved",
    category: Optional[str] = None,
    limit: Optional[int] = None,
) -> int:
    """Exports conversation records matching the status filter to Google AI Studio format."""
    init_db()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with get_db_session() as session:
        stmt = select(ConversationRecord).where(ConversationRecord.status == status).order_by(ConversationRecord.id)
        if category:
            stmt = stmt.where(ConversationRecord.category == category)
        if limit:
            stmt = stmt.limit(limit)

        records = session.execute(stmt).scalars().all()

    count = 0
    with open(output_path, "w", encoding="utf-8") as f:
        for r in records:
            gemini_obj = r.to_gemini_format()
            f.write(json.dumps(gemini_obj, ensure_ascii=False) + "\n")
            count += 1

    print(f"\n=======================================================", flush=True)
    print(f"  PARAKEET AI - POSTGRESQL DATASET EXPORT COMPLETE", flush=True)
    print(f"=======================================================", flush=True)
    print(f"• Source DB      : PostgreSQL 19 ('parakeet_db')", flush=True)
    print(f"• Filter Status  : {status.upper()}", flush=True)
    print(f"• Total Exported : {count} approved conversation turns", flush=True)
    print(f"• Output File    : {output_path.resolve()}", flush=True)
    print(f"=======================================================", flush=True)
    print(f"👉 You can upload this file directly to Google AI Studio", flush=True)
    print(f"   under: Logs and Datasets -> Create Tuned Model\n", flush=True)
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Parakeet AI PostgreSQL database to Google Gemini fine-tuning JSONL.")
    parser.add_argument("--status", default="approved", help="Status filter: approved (default), rejected, or pending")
    parser.add_argument("--category", default=None, help="Optional category filter (e.g. algorithmic_complexity)")
    parser.add_argument("--output", default="data/gemini_finetune_ready.jsonl", help="Output JSONL file path")
    parser.add_argument("--limit", type=int, default=None, help="Maximum number of turns to export")

    args = parser.parse_args()
    export_dataset(
        output_path=Path(args.output),
        status=args.status,
        category=args.category,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
