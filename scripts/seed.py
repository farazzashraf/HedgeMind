"""Idempotent development seed data.

Run: python scripts/seed.py   (from portfolio-analyzer/, venv active)
"""

import asyncio
import os
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fastapi_app"))
from auth.hashing import hash_password  # noqa: E402

from sqlalchemy import text  # noqa: E402
from sqlalchemy.ext.asyncio import AsyncSession  # noqa: E402

from database.db import AsyncSessionLocal  # noqa: E402

# Phase 2: real bcrypt hash of the shared dev password below.
SEED_PASSWORD = "devpassword123"
SEED_PASSWORD_HASH = hash_password(SEED_PASSWORD)

DEVELOPER_EMAIL = "dev@vetrics.test"
CLIENT_EMAIL = "client@vetrics.test"
ADMIN_EMAIL = "admin@vetrics.test"


async def _upsert_user(session: AsyncSession, email: str, role: str) -> uuid.UUID:
    """Insert the user if absent; always return the row's id."""
    result = await session.execute(
        text(
            """
            INSERT INTO users (email, password_hash, role)
            VALUES (:email, :pw, :role)
            ON CONFLICT (email) DO UPDATE
                SET role = EXCLUDED.role, password_hash = EXCLUDED.password_hash
            RETURNING id
            """
        ),
        {"email": email, "pw": SEED_PASSWORD_HASH, "role": role},
    )
    return result.scalar_one()


async def seed(session: AsyncSession) -> dict[str, uuid.UUID]:
    dev_id = await _upsert_user(session, DEVELOPER_EMAIL, "developer")
    client_id = await _upsert_user(session, CLIENT_EMAIL, "client")
    admin_id = await _upsert_user(session, ADMIN_EMAIL, "admin")

    await session.execute(
        text(
            """
            INSERT INTO profiles_candidate
                (id, email, first_name, last_name, designation, vetted_score, tech_stack)
            VALUES (:id, :email, 'Dev', 'Fresher', 'Full Stack Developer', 82,
                    ARRAY['Python', 'React', 'PostgreSQL'])
            ON CONFLICT (id) DO NOTHING
            """
        ),
        {"id": dev_id, "email": DEVELOPER_EMAIL},
    )

    await session.execute(
        text(
            """
            INSERT INTO candidates
                (id, vetted_score, readiness_level, tech_stack, frameworks,
                 primary_strengths, repo_urls, project_count)
            VALUES (:id, 82, 'ready', ARRAY['Python', 'React'], ARRAY['FastAPI', 'Next.js'],
                    ARRAY['API design', 'Clean architecture'],
                    ARRAY['https://github.com/example/demo'], 1)
            ON CONFLICT (id) DO NOTHING
            """
        ),
        {"id": dev_id},
    )

    await session.execute(
        text(
            """
            INSERT INTO profiles_clients (id, email, first_name, last_name, company_name)
            VALUES (:id, :email, 'Client', 'User', 'Acme Corp')
            ON CONFLICT (id) DO NOTHING
            """
        ),
        {"id": client_id, "email": CLIENT_EMAIL},
    )

    await session.execute(
        text(
            """
            INSERT INTO profiles_admins (id, email, first_name, last_name)
            VALUES (:id, :email, 'Admin', 'User')
            ON CONFLICT (id) DO NOTHING
            """
        ),
        {"id": admin_id, "email": ADMIN_EMAIL},
    )

    # Jobs have no natural unique key, so look before inserting.
    job_result = await session.execute(
        text("SELECT id FROM jobs WHERE client_id = :cid AND title = :title"),
        {"cid": client_id, "title": "Build a REST API"},
    )
    job_id = job_result.scalar_one_or_none()
    if job_id is None:
        job_result = await session.execute(
            text(
                """
                INSERT INTO jobs (client_id, title, description, min_vetted_score,
                                  required_skills, seniority_level)
                VALUES (:cid, 'Build a REST API',
                        'Need a FastAPI backend with Postgres.', 70,
                        ARRAY['Python', 'FastAPI'], 'mid')
                RETURNING id
                """
            ),
            {"cid": client_id},
        )
        job_id = job_result.scalar_one()

    match_result = await session.execute(
        text(
            """
            INSERT INTO job_candidates
                (job_id, candidate_id, source, ai_match_score, match_reasoning,
                 admin_approved, developer_status)
            VALUES (:jid, :cid, 'ai_match', 88,
                    'Strong Python and FastAPI signal in portfolio.', false, 'pending')
            ON CONFLICT (job_id, candidate_id) DO UPDATE SET ai_match_score = 88
            RETURNING id
            """
        ),
        {"jid": job_id, "cid": dev_id},
    )
    match_id = match_result.scalar_one()

    return {
        "developer": dev_id,
        "client": client_id,
        "admin": admin_id,
        "job": job_id,
        "match": match_id,
    }


async def main() -> None:
    if os.getenv("ENVIRONMENT", "development").lower() != "development":
        raise SystemExit(
            "Refusing to seed: ENVIRONMENT is not 'development'. "
            "This script creates accounts with a publicly-known password."
        )
    async with AsyncSessionLocal() as session:
        ids = await seed(session)
        await session.commit()
    print("Seeded:", {k: str(v) for k, v in ids.items()})


if __name__ == "__main__":
    asyncio.run(main())
