"""
app/services/memory_service.py
──────────────────────────────
PostgreSQL Database-backed Memory, Continuous Learning & Fine-Tuning Service.
Tables:
- 'conversations': stores ALL user/assistant interactions.
- 'finetuning_dataset': stores ONLY turns approved with 👍 thumbs up.
- 'user_preferences': stores long-term user style/preferences.
- 'learned_facts': stores workspace facts.
"""
from __future__ import annotations

import logging
from typing import List, Optional

from sqlalchemy import delete, select, update

from app.db.models import ConversationRecord, FineTuningData, LearnedFact, UserPreference
from app.db.session import get_db_session

logger = logging.getLogger("parakeet.memory")


class MemoryService:
    def __init__(self) -> None:
        self._cached_context: str = ""

    def get_memory_context_sync(self, user_id: str = "default_user") -> str:
        """
        Retrieves user preferences, learned facts, and recent approved responses
        from PostgreSQL to enable true continuous learning.
        """
        try:
            with get_db_session() as session:
                # 1. Preferences
                pref_stmt = select(UserPreference).where(UserPreference.user_id == user_id)
                prefs = session.execute(pref_stmt).scalars().all()

                # 2. Facts
                fact_stmt = select(LearnedFact).where(LearnedFact.user_id == user_id).limit(5)
                facts = session.execute(fact_stmt).scalars().all()

                # 3. Continuous Learning: retrieve last 2 thumbs-up approved fine-tuning turns as few-shot references
                ft_stmt = select(FineTuningData).order_by(FineTuningData.id.desc()).limit(2)
                approved_samples = session.execute(ft_stmt).scalars().all()

            lines: List[str] = []
            if prefs:
                lines.append("[User Preferences & Style]:")
                for p in prefs:
                    lines.append(f"- {p.key}: {p.value}")

            if facts:
                lines.append("[Learned Facts]:")
                for f in facts:
                    lines.append(f"- {f.fact}")

            if approved_samples:
                lines.append("\n[Continuous Learning – Recently Approved Response Patterns]:")
                for sample in reversed(approved_samples):
                    lines.append(f"Q: \"{sample.user_query}\"")
                    ans_snippet = sample.model_response[:160].replace("\n", " ") + ("…" if len(sample.model_response) > 160 else "")
                    lines.append(f"A (Approved): \"{ans_snippet}\"")

            self._cached_context = "\n".join(lines)
            return self._cached_context
        except Exception as exc:
            logger.warning("Could not load memory context from PostgreSQL: %s", exc)
            return self._cached_context

    async def get_memory_context(self, user_id: str = "default_user") -> str:
        return self.get_memory_context_sync(user_id)

    def record_turn_sync(
        self,
        user_query: str,
        model_response: str,
        has_screen: bool,
        session_id: Optional[str] = None,
        category: Optional[str] = None,
    ) -> int:
        """
        Records EVERY conversation turn into the 'conversations' table.
        Initial status is 'pending' until the user gives thumbs up or thumbs down.
        """
        try:
            if not category:
                q_lower = user_query.lower()
                if any(w in q_lower for w in ["complexity", "big-o", "big o", "time complexity", "space complexity"]):
                    category = "algorithmic_complexity"
                elif has_screen:
                    category = "screen_code"
                elif any(w in q_lower for w in ["capital", "itinerary", "weather", "who is", "what is"]):
                    category = "general_knowledge"
                else:
                    category = "conversational"

            record = ConversationRecord(
                session_id=session_id,
                user_query=user_query,
                model_response=model_response,
                has_screen=has_screen,
                status="pending",  # Pending feedback
                category=category,
            )
            with get_db_session() as session:
                session.add(record)
                session.flush()
                record_id = record.id

            print(f"[PostgreSQL Log] 💾 Saved turn #{record_id} to 'conversations' table [status=pending]", flush=True)
            return record_id
        except Exception as exc:
            logger.exception("Failed to record turn to PostgreSQL: %s", exc)
            return -1

    async def record_turn(
        self,
        user_query: str,
        model_response: str,
        has_screen: bool,
        session_id: Optional[str] = None,
        category: Optional[str] = None,
    ) -> int:
        return self.record_turn_sync(user_query, model_response, has_screen, session_id, category)

    def record_feedback_sync(self, record_id: int, feedback: str) -> bool:
        """
        Updates feedback on a conversation record.
        - If 'thumbs_up':
            1. Sets conversations.feedback='thumbs_up' and status='approved'.
            2. Pushes the record into the 'finetuning_dataset' table!
        - If 'thumbs_down':
            1. Sets conversations.feedback='thumbs_down' and status='rejected'.
            2. Removes from 'finetuning_dataset' if present.
        """
        try:
            with get_db_session() as session:
                conv = session.execute(
                    select(ConversationRecord).where(ConversationRecord.id == record_id)
                ).scalars().first()

                if not conv:
                    logger.warning("Turn #%s not found in 'conversations' table", record_id)
                    return False

                if feedback == "thumbs_up":
                    conv.feedback = "thumbs_up"
                    conv.status = "approved"

                    # Check if already pushed to finetuning_dataset
                    existing_ft = session.execute(
                        select(FineTuningData).where(FineTuningData.conversation_id == record_id)
                    ).scalars().first()

                    if not existing_ft:
                        ft_record = FineTuningData(
                            conversation_id=conv.id,
                            user_query=conv.user_query,
                            model_response=conv.model_response,
                            has_screen=conv.has_screen,
                            category=conv.category,
                        )
                        session.add(ft_record)
                        print(f"[PostgreSQL] 🌟 Pushed Turn #{record_id} into 'finetuning_dataset' table!", flush=True)
                    else:
                        print(f"[PostgreSQL] ℹ️ Turn #{record_id} already in 'finetuning_dataset'", flush=True)

                elif feedback == "thumbs_down":
                    conv.feedback = "thumbs_down"
                    conv.status = "rejected"

                    # Delete from finetuning_dataset if it was previously pushed
                    session.execute(
                        delete(FineTuningData).where(FineTuningData.conversation_id == record_id)
                    )
                    print(f"[PostgreSQL] 🚫 Quarantined Turn #{record_id} (Excluded from 'finetuning_dataset')", flush=True)

            return True
        except Exception as exc:
            logger.exception("Failed to record feedback in PostgreSQL for turn #%s: %s", record_id, exc)
            return False

    async def record_feedback(self, record_id: int, feedback: str) -> bool:
        return self.record_feedback_sync(record_id, feedback)

    def seed_initial_data_sync(self) -> None:
        """Seeds default user preference and initial gold-standard examples into PostgreSQL."""
        try:
            with get_db_session() as session:
                res = session.execute(select(UserPreference).limit(1)).scalars().first()
                if not res:
                    pref = UserPreference(
                        user_id="default_user",
                        key="communication_style",
                        value="Prefers structured answers with high clarity (like ChatGPT)",
                    )
                    session.add(pref)
                    print("[PostgreSQL Seed] Added default user preference to 'user_preferences' table.", flush=True)

                c_res = session.execute(select(ConversationRecord).limit(1)).scalars().first()
                if not c_res:
                    from app.db.seeds import CURATED_SEED_EXAMPLES
                    for ex in CURATED_SEED_EXAMPLES:
                        record = ConversationRecord(
                            user_query=ex["user"],
                            model_response=ex["model"],
                            has_screen=ex.get("category") == "screen_grounded",
                            category=ex.get("category", "general_knowledge"),
                            status="approved",
                            feedback="thumbs_up",
                        )
                        session.add(record)
                        session.flush()

                        # Also push gold-standard seeds into finetuning_dataset
                        ft = FineTuningData(
                            conversation_id=record.id,
                            user_query=record.user_query,
                            model_response=record.model_response,
                            has_screen=record.has_screen,
                            category=record.category,
                        )
                        session.add(ft)

                    print(f"[PostgreSQL Seed] Seeded {len(CURATED_SEED_EXAMPLES)} gold-standard turns into both 'conversations' and 'finetuning_dataset' tables.", flush=True)
        except Exception as exc:
            logger.warning("Could not run initial PostgreSQL seed: %s", exc)

    async def seed_initial_data(self) -> None:
        self.seed_initial_data_sync()


_memory_service: Optional[MemoryService] = None


def get_memory_service() -> MemoryService:
    global _memory_service
    if _memory_service is None:
        _memory_service = MemoryService()
    return _memory_service
