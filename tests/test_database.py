"""Tests for the async SQLAlchemy layer and Alembic-managed schema."""

import pytest
from contextlib import asynccontextmanager
from sqlalchemy import text

from database.db import (
    engine,
    AsyncSessionLocal,
    get_sync_database_url,
    get_session,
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
        assert result.scalar_one() == "vetric"


# ============================================================================
# Fixtures and helpers for testing get_session() commit/rollback paths
# ============================================================================


@pytest.fixture
async def txn_probe_table():
    """Create and drop the _txn_probe scratch table for transaction tests."""
    # Create table
    async with AsyncSessionLocal() as session:
        await session.execute(text("DROP TABLE IF EXISTS _txn_probe"))
        await session.execute(
            text("""
            CREATE TABLE _txn_probe (
                id SERIAL PRIMARY KEY,
                data TEXT NOT NULL
            )
        """)
        )
        await session.commit()

    yield

    # Cleanup: drop table
    async with AsyncSessionLocal() as session:
        await session.execute(text("DROP TABLE IF EXISTS _txn_probe"))
        await session.commit()


async def _drain(gen):
    """Drain an async generator until completion."""
    try:
        await gen.asend(None)
    except StopAsyncIteration:
        pass


@asynccontextmanager
async def session_context_normal():
    """Drive get_session() in the normal success path (triggers commit)."""
    gen = get_session()
    session = await gen.asend(None)
    try:
        yield session
    finally:
        await _drain(gen)


@asynccontextmanager
async def session_context_with_exception():
    """Drive get_session() with an exception path (triggers rollback)."""
    gen = get_session()
    session = await gen.asend(None)
    try:
        yield session
    except Exception as e:
        # Inject the exception into the generator to trigger rollback.
        # get_session()'s except block will roll back and re-raise, so the
        # exception propagates naturally out of athrow(). If the generator
        # violates its contract and doesn't re-raise, athrow() will raise
        # StopAsyncIteration instead, causing the test to fail loudly.
        await gen.athrow(e)


# ============================================================================
# Tests for get_session() transactional behavior
# ============================================================================


@pytest.mark.integration
async def test_get_session_commits_on_success(txn_probe_table):
    """Verify that get_session() commits data when consumer completes normally."""
    # Use get_session to insert data
    async with session_context_normal() as session:
        await session.execute(
            text("INSERT INTO _txn_probe (data) VALUES (:data)"),
            {"data": "committed_data"},
        )

    # Verify persistence from a separate connection
    async with AsyncSessionLocal() as verify_session:
        result = await verify_session.execute(
            text("SELECT COUNT(*) FROM _txn_probe WHERE data = :data"),
            {"data": "committed_data"},
        )
        count = result.scalar_one()
        assert count == 1, "Data should be persisted after normal get_session() completion"


@pytest.mark.integration
async def test_get_session_rollback_on_exception(txn_probe_table):
    """Verify that get_session() rolls back data when consumer raises an exception."""
    # Attempt to use get_session with an exception
    with pytest.raises(ValueError, match="Intentional test error"):
        async with session_context_with_exception() as session:
            await session.execute(
                text("INSERT INTO _txn_probe (data) VALUES (:data)"),
                {"data": "rolled_back_data"},
            )
            raise ValueError("Intentional test error")

    # Verify data was NOT persisted from a separate connection
    async with AsyncSessionLocal() as verify_session:
        result = await verify_session.execute(
            text("SELECT COUNT(*) FROM _txn_probe WHERE data = :data"),
            {"data": "rolled_back_data"},
        )
        count = result.scalar_one()
        assert count == 0, "Data should NOT be persisted after get_session() exception and rollback"


def test_user_model_table_and_columns():
    from database.models import User, VALID_ROLES
    from sqlalchemy import CheckConstraint

    assert User.__tablename__ == "users"
    cols = User.__table__.columns
    assert cols["email"].unique is True
    assert cols["email"].nullable is False
    assert cols["password_hash"].nullable is False
    assert cols["role"].nullable is False
    assert VALID_ROLES == ("developer", "client", "admin")

    # Assert the CHECK constraint exists and is correctly derived from VALID_ROLES
    check_constraints = [
        c for c in User.__table__.constraints
        if isinstance(c, CheckConstraint)
    ]
    assert len(check_constraints) == 1, "User table should have exactly one CHECK constraint"
    check = check_constraints[0]
    assert check.name == "users_role_check"

    # Verify the constraint condition contains all roles from VALID_ROLES
    constraint_text = str(check.sqltext)
    for role in VALID_ROLES:
        assert f"'{role}'" in constraint_text, f"Role '{role}' should be in CHECK constraint, got: {constraint_text}"

    # Verify the constraint is derived from VALID_ROLES (text must match the f-string)
    expected_constraint = f"role IN {VALID_ROLES}"
    assert constraint_text == expected_constraint, f"Expected '{expected_constraint}', got '{constraint_text}'"


def test_refresh_token_model_fk_cascades_to_user():
    from database.models import RefreshToken

    assert RefreshToken.__tablename__ == "refresh_tokens"
    fk = list(RefreshToken.__table__.c.user_id.foreign_keys)[0]
    assert fk.column.table.name == "users"
    assert fk.ondelete == "CASCADE"
    assert RefreshToken.__table__.c.revoked.default.arg is False


EXPECTED_TABLES = {
    "users",
    "refresh_tokens",
    "profiles_candidate",
    "profiles_clients",
    "profiles_admins",
    "candidates",
    "jobs",
    "job_candidates",
    "messages",
    "notifications",
}


@pytest.mark.integration
async def test_migration_creates_all_tables():
    async with engine.connect() as conn:
        result = await conn.execute(
            text(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = 'public'"
            )
        )
        tables = {row[0] for row in result}
    missing = EXPECTED_TABLES - tables
    assert not missing, f"missing tables: {missing}"


@pytest.mark.integration
async def test_profiles_candidate_fk_points_at_users_not_auth_users():
    async with engine.connect() as conn:
        result = await conn.execute(
            text(
                """
                SELECT ccu.table_name
                FROM information_schema.table_constraints tc
                JOIN information_schema.constraint_column_usage ccu
                  ON tc.constraint_name = ccu.constraint_name
                WHERE tc.table_name = 'profiles_candidate'
                  AND tc.constraint_type = 'FOREIGN KEY'
                """
            )
        )
        assert result.scalar_one() == "users"


@pytest.mark.integration
async def test_github_access_token_column_exists():
    async with engine.connect() as conn:
        result = await conn.execute(
            text(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_name = 'profiles_candidate' "
                "AND column_name = 'github_access_token'"
            )
        )
        assert result.scalar_one() == "github_access_token"


@pytest.mark.integration
async def test_seed_is_idempotent_and_links_rows():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.seed import seed

    async with AsyncSessionLocal() as session:
        first = await seed(session)
        await session.commit()
        second = await seed(session)
        await session.commit()

        # Same ids on re-run => idempotent
        assert first["developer"] == second["developer"]
        assert first["job"] == second["job"]

        count = await session.execute(text("SELECT count(*) FROM users"))
        assert count.scalar_one() == 3

        match = await session.execute(
            text("SELECT candidate_id, job_id FROM job_candidates")
        )
        candidate_id, job_id = match.one()
        assert candidate_id == first["developer"]
        assert job_id == first["job"]
