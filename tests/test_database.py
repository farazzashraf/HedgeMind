"""Tests for the async SQLAlchemy layer and Alembic-managed schema."""

import os
import pytest
from sqlalchemy import text

from database.db import (
    engine,
    AsyncSessionLocal,
    get_sync_database_url,
)


@pytest.fixture(autouse=True)
async def _dispose_engine_after_async_tests():
    """Dispose the engine's connection pool after each async test to avoid event loop issues."""
    yield
    await engine.dispose()


def test_sync_url_swaps_asyncpg_for_psycopg2(monkeypatch):
    monkeypatch.setenv(
        "DATABASE_URL",
        "postgresql+asyncpg://postgres:pw@localhost:5432/postgres",
    )
    assert get_sync_database_url() == (
        "postgresql+psycopg2://postgres:pw@localhost:5432/postgres"
    )


@pytest.mark.integration
async def test_engine_connects_to_local_postgres():
    async with engine.connect() as conn:
        result = await conn.execute(text("SELECT 1"))
        assert result.scalar_one() == 1


@pytest.mark.integration
async def test_session_factory_yields_working_session():
    async with AsyncSessionLocal() as session:
        result = await session.execute(text("SELECT current_database()"))
        assert result.scalar_one() == "postgres"
