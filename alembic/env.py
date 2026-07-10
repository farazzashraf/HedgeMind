"""Alembic environment: reads DATABASE_URL, runs migrations with a sync driver."""

import sys
from logging.config import fileConfig
from pathlib import Path

from alembic import context
from sqlalchemy import engine_from_config, pool

# Make `fastapi_app` importable (mirrors main2.py / conftest.py path handling)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fastapi_app"))

from database.db import Base, get_sync_database_url  # noqa: E402
from database import models  # noqa: F401,E402  (registers tables on Base.metadata)

config = context.config
config.set_main_option("sqlalchemy.url", get_sync_database_url())

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# target_metadata only knows about `users` and `refresh_tokens` (the ORM
# models from Task 3). The 8 domain tables (profiles_candidate,
# profiles_clients, profiles_admins, candidates, jobs, job_candidates,
# messages, notifications) live only in the hand-written raw-SQL migration
# 0001_initial_schema.py and have no ORM models until a later phase. Do NOT
# rely on `alembic revision --autogenerate` to manage them -- the
# include_object guard below prevents autogenerate from emitting DROP
# statements for them just because they're absent from Base.metadata.
target_metadata = Base.metadata


def include_object(object, name, type_, reflected, compare_to):
    # Domain tables (jobs, candidates, profiles_*, ...) live only in raw SQL
    # migrations and have no ORM models yet (added in a later phase). Without
    # this guard, `alembic revision --autogenerate` would emit DROP statements
    # for them because they are absent from Base.metadata. Skip reflected
    # tables that the metadata doesn't know about.
    if type_ == "table" and reflected and name not in target_metadata.tables:
        return False
    return True


def run_migrations_offline() -> None:
    context.configure(
        url=get_sync_database_url(),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        include_object=include_object,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )
    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            include_object=include_object,
        )
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
