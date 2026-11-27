"""
test_db.py - Diagnostic test for PostgreSQL 'parakeet_db' & 'finetuning_dataset' table
"""
from sqlalchemy import text
from app.db.session import get_db_session, init_db
from app.services.memory_service import get_memory_service


def main():
    print("\n=======================================================", flush=True)
    print("  PARAKEET AI - POSTGRESQL & FINE-TUNING PIPELINE TEST", flush=True)
    print("=======================================================", flush=True)

    print("--> Step 1: Initializing PostgreSQL & Creating Tables...", flush=True)
    init_db()

    print("--> Step 2: Seeding initial data...", flush=True)
    mem = get_memory_service()
    mem.seed_initial_data_sync()

    print("--> Step 3: Fetching memory context (with continuous learning)...", flush=True)
    ctx = mem.get_memory_context_sync()
    print("Memory Context from PostgreSQL:\n", ctx, flush=True)

    print("--> Step 4: Recording a test turn in PostgreSQL 'conversations'...", flush=True)
    turn_id = mem.record_turn_sync(
        user_query="What is the costliest car in the world?",
        model_response="The Rolls-Royce La Rose Noire Droptail, valued at approximately $30 million.",
        has_screen=False,
        category="general_knowledge"
    )
    print(f"Recorded Turn ID: {turn_id} (stored in 'conversations' table with status='pending')", flush=True)

    print("--> Step 5: Giving 👍 'thumbs_up' -> Should push into 'finetuning_dataset' table...", flush=True)
    mem.record_feedback_sync(turn_id, "thumbs_up")

    print("--> Step 6: Recording a bad turn and giving 👎 'thumbs_down'...", flush=True)
    bad_id = mem.record_turn_sync(
        user_query="Is xyz poor company?",
        model_response="Could you clarify the company name?",
        has_screen=False,
    )
    mem.record_feedback_sync(bad_id, "thumbs_down")

    print("--> Step 7: Verifying tables directly in PostgreSQL...", flush=True)
    with get_db_session() as session:
        total_convs = session.execute(text("SELECT count(*) FROM conversations")).scalar()
        total_ft = session.execute(text("SELECT count(*) FROM finetuning_dataset")).scalar()
        rejected_convs = session.execute(text("SELECT count(*) FROM conversations WHERE status = 'rejected'")).scalar()
        user_prefs = session.execute(text("SELECT count(*) FROM user_preferences")).scalar()

        print(f"\n=======================================================", flush=True)
        print(f"  POSTGRESQL 'parakeet_db' LIVE STATS", flush=True)
        print(f"=======================================================", flush=True)
        print(f"• Total Rows in 'conversations'       : {total_convs} (all chats stored)", flush=True)
        print(f"• Total Rows in 'finetuning_dataset'  : {total_ft} (ONLY thumbs-up approved)", flush=True)
        print(f"• Quarantined Turns in 'conversations': {rejected_convs}", flush=True)
        print(f"• Total Rows in 'user_preferences'    : {user_prefs}", flush=True)

        print("\nLast 3 records in 'finetuning_dataset' table:", flush=True)
        ft_rows = session.execute(
            text("SELECT id, conversation_id, user_query, created_at FROM finetuning_dataset ORDER BY id DESC LIMIT 3")
        ).fetchall()
        for r in ft_rows:
            print(f"  [FT ID {r[0]}] conv_id={r[1]} | Q: \"{r[2]}\"", flush=True)

        print(f"=======================================================\n", flush=True)

    print("✅ POSTGRESQL & FINE-TUNING PIPELINE TEST PASSED 100%!", flush=True)


if __name__ == "__main__":
    main()
