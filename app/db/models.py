"""
app/db/models.py
────────────────
SQLAlchemy ORM models for PostgreSQL database (parakeet_db).
Defines tables:
- 'conversations': stores chat & screen turns with fine-tuning status and user feedback.
- 'user_preferences': stores long-term user preferences.
- 'learned_facts': stores workspace facts.
"""
from __future__ import annotations

import datetime
from typing import Optional

from sqlalchemy import Boolean, DateTime, Integer, String, Text, func
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class ConversationRecord(Base):
    """Stores individual conversation turns with feedback and dataset training status."""
    __tablename__ = "conversations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True, index=True)
    timestamp: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
        index=True,
    )
    user_query: Mapped[str] = mapped_column(Text, nullable=False)
    model_response: Mapped[str] = mapped_column(Text, nullable=False)
    has_screen: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    # Feedback: "thumbs_up", "thumbs_down", or None
    feedback: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)

    # Status: "approved" (for fine-tuning), "rejected" (quarantined)
    status: Mapped[str] = mapped_column(String(32), default="approved", nullable=False, index=True)

    # Category: "general_knowledge", "screen_code", "algorithmic_complexity", "conversational"
    category: Mapped[Optional[str]] = mapped_column(String(64), nullable=True, index=True)

    def to_gemini_format(self) -> dict:
        """Converts to official Google AI Studio SFT JSON structure."""
        return {
            "contents": [
                {"role": "user", "parts": [{"text": self.user_query}]},
                {"role": "model", "parts": [{"text": self.model_response}]},
            ]
        }


class UserPreference(Base):
    """Stores long-term user preferences (communication style, tone)."""
    __tablename__ = "user_preferences"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(String(64), default="default_user", nullable=False, index=True)
    key: Mapped[str] = mapped_column(String(128), nullable=False)
    value: Mapped[str] = mapped_column(Text, nullable=False)
    updated_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )


class LearnedFact(Base):
    """Stores verified workspace/codebase facts."""
    __tablename__ = "learned_facts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(String(64), default="default_user", nullable=False, index=True)
    fact: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )


class FineTuningData(Base):
    """
    Dedicated table specifically for fine-tuning data.
    Only conversation turns that receive 👍 thumbs up are pushed here.
    """
    __tablename__ = "finetuning_dataset"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    conversation_id: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    user_query: Mapped[str] = mapped_column(Text, nullable=False)
    model_response: Mapped[str] = mapped_column(Text, nullable=False)
    has_screen: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    category: Mapped[Optional[str]] = mapped_column(String(64), nullable=True, index=True)
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    def to_gemini_format(self) -> dict:
        """Converts to official Google AI Studio SFT JSON structure."""
        return {
            "contents": [
                {"role": "user", "parts": [{"text": self.user_query}]},
                {"role": "model", "parts": [{"text": self.model_response}]},
            ]
        }
