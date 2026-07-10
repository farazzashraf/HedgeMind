"""Auth database operations against the vetric database.

All functions take an AsyncSession and do NOT commit — the caller owns the
transaction boundary (endpoints commit; tests commit explicitly). The one
exception is the refresh-token reuse (family revocation) branch in
`rotate_refresh_token`, which durably commits via its own isolated session
rather than the caller's, since it must take effect even though the caller's
session is rolled back by the AuthError raised afterward.
"""

import uuid
from datetime import datetime, timezone

from sqlalchemy import select, text, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from database.db import AsyncSessionLocal
from database.models import User, RefreshToken, VALID_ROLES
from .hashing import hash_password, verify_password
from .tokens import generate_refresh_token, hash_refresh_token, refresh_token_expiry


class AuthError(Exception):
    """Invalid credentials or invalid refresh token."""


class EmailAlreadyExists(Exception):
    """A user with this email already exists."""


async def create_user_with_profile(
    session: AsyncSession,
    *,
    email: str,
    password: str,
    role: str,
    first_name: str,
    last_name: str,
    extra: dict,
) -> User:
    if role not in VALID_ROLES:
        raise ValueError(f"invalid role: {role}")

    user = User(email=email, password_hash=hash_password(password), role=role)
    session.add(user)
    try:
        await session.flush()  # assigns user.id, surfaces unique-violation now
    except IntegrityError as exc:
        await session.rollback()
        raise EmailAlreadyExists(email) from exc

    # Insert the role-specific profile row, keyed by the same id.
    if role == "developer":
        await session.execute(
            text(
                "INSERT INTO profiles_candidate (id, email, first_name, last_name) "
                "VALUES (:id, :email, :first, :last)"
            ),
            {"id": user.id, "email": email, "first": first_name, "last": last_name},
        )
    elif role == "client":
        await session.execute(
            text(
                "INSERT INTO profiles_clients (id, email, first_name, last_name, company_name) "
                "VALUES (:id, :email, :first, :last, :company)"
            ),
            {
                "id": user.id, "email": email, "first": first_name,
                "last": last_name, "company": extra.get("company_name"),
            },
        )
    else:  # admin
        await session.execute(
            text(
                "INSERT INTO profiles_admins (id, email, first_name, last_name) "
                "VALUES (:id, :email, :first, :last)"
            ),
            {"id": user.id, "email": email, "first": first_name, "last": last_name},
        )
    return user


async def authenticate_user(session: AsyncSession, *, email: str, password: str) -> User:
    result = await session.execute(select(User).where(User.email == email))
    user = result.scalar_one_or_none()
    if user is None or not verify_password(password, user.password_hash):
        raise AuthError("invalid credentials")
    return user


async def get_user_by_id(session: AsyncSession, user_id) -> User | None:
    if isinstance(user_id, str):
        user_id = uuid.UUID(user_id)
    result = await session.execute(select(User).where(User.id == user_id))
    return result.scalar_one_or_none()


async def store_refresh_token(session: AsyncSession, *, user_id, raw_token: str) -> None:
    session.add(
        RefreshToken(
            user_id=user_id,
            token_hash=hash_refresh_token(raw_token),
            expires_at=refresh_token_expiry(),
            revoked=False,
        )
    )


async def _find_active_token(session: AsyncSession, raw_token: str) -> "RefreshToken | None":
    result = await session.execute(
        select(RefreshToken).where(RefreshToken.token_hash == hash_refresh_token(raw_token))
    )
    return result.scalar_one_or_none()


async def rotate_refresh_token(session: AsyncSession, *, raw_token: str) -> "tuple[User, str]":
    row = await _find_active_token(session, raw_token)
    if row is None:
        raise AuthError("unknown refresh token")

    # Reuse of an already-revoked token => compromise; nuke the whole family.
    # This must take effect even though the AuthError raised below causes the
    # caller's session to be rolled back, so the revocation runs in its own
    # short-lived session (never the caller's) and is committed durably here.
    if row.revoked:
        async with AsyncSessionLocal() as revoke_session:
            await revoke_session.execute(
                update(RefreshToken)
                .where(RefreshToken.user_id == row.user_id)
                .values(revoked=True)
            )
            await revoke_session.commit()
        raise AuthError("refresh token reuse detected")

    if row.expires_at <= datetime.now(timezone.utc):
        raise AuthError("refresh token expired")

    row.revoked = True
    user = await get_user_by_id(session, row.user_id)
    if user is None:
        raise AuthError("user no longer exists")

    new_raw = generate_refresh_token()
    await store_refresh_token(session, user_id=user.id, raw_token=new_raw)
    return user, new_raw


async def revoke_refresh_token(session: AsyncSession, *, raw_token: str) -> None:
    row = await _find_active_token(session, raw_token)
    if row is not None:
        row.revoked = True
