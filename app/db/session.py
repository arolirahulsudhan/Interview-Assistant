"""
app/db/session.py
─────────────────
PostgreSQL Database Session Management for Parakeet AI.
Connects natively to PostgreSQL (via psycopg2) on port 5432.
Manages connection pooling, transactions, and schema initialization.
"""
from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Iterator

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.config import settings
from app.db.models import Base

logger = logging.getLogger("parakeet.db")

_engine: Engine | None = None
_session_factory: sessionmaker[Session] | None = None


def _format_db_url(raw_url: str) -> str:
    """Ensures psycopg2 driver for PostgreSQL connections."""
    url = raw_url.strip()
    if url.startswith("postgres://"):
        return url.replace("postgres://", "postgresql+psycopg2://", 1)
    if url.startswith("postgresql://") and not url.startswith("postgresql+"):
        return url.replace("postgresql://", "postgresql+psycopg2://", 1)
    if url.startswith("postgresql+asyncpg://"):
        return url.replace("postgresql+asyncpg://", "postgresql+psycopg2://", 1)
    return url


def get_engine() -> Engine:
    global _engine
    if _engine is None:
        db_url = _format_db_url(settings.DATABASE_URL)
        _engine = create_engine(
            db_url,
            echo=False,
            pool_pre_ping=True,
            pool_size=10,
            max_overflow=20,
        )
        print(f"[Database] ✅ Initialised PostgreSQL Engine (Host: localhost:5432, DB: parakeet_db)", flush=True)
    return _engine


def get_session_factory() -> sessionmaker[Session]:
    global _session_factory
    if _session_factory is None:
        engine = get_engine()
        _session_factory = sessionmaker(
            bind=engine,
            expire_on_commit=False,
        )
    return _session_factory


@contextmanager
def get_db_session() -> Iterator[Session]:
    """Yields a transactional SQLAlchemy session with automatic commit and rollback."""
    factory = get_session_factory()
    session = factory()
    try:
        yield session
        session.commit()
    except Exception as exc:
        session.rollback()
        logger.exception("PostgreSQL transaction failed: %s", exc)
        raise
    finally:
        session.close()


def init_db() -> None:
    """Creates database tables in PostgreSQL if they do not exist."""
    engine = get_engine()
    Base.metadata.create_all(bind=engine)
    print("[Database] ✅ PostgreSQL tables (conversations, user_preferences, learned_facts) verified/created.", flush=True)
