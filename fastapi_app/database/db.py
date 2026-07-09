"""
Async SQLAlchemy layer for Vetrics.

Owns the single AsyncEngine and session factory for the FastAPI backend.
Replaces the Supabase client as the structured-data access path.
"""

import os
from pathlib import Path
from typing import AsyncIterator

from dotenv import load_dotenv
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase

load_dotenv(dotenv_path=Path(__file__).resolve().parents[2] / ".env", override=False)


def get_database_url() -> str:
    url = os.getenv("DATABASE_URL")
    if not url:
        raise RuntimeError("DATABASE_URL is not set")
    return url


def get_sync_database_url() -> str:
    """Alembic needs a sync driver; asyncpg cannot run migrations."""
    return get_database_url().replace("+asyncpg", "+psycopg2")


class Base(DeclarativeBase):
    """Declarative base that every ORM model attaches to."""


engine: AsyncEngine = create_async_engine(
    get_database_url(),
    echo=False,
    pool_size=10,
    max_overflow=20,
    pool_pre_ping=True,
)

AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


async def get_session() -> AsyncIterator[AsyncSession]:
    """FastAPI dependency: commit on success, roll back on error."""
    async with AsyncSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
