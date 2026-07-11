"""JWT access tokens (PyJWT) and opaque refresh tokens."""

import hashlib
import secrets
import uuid
from datetime import datetime, timedelta, timezone

import jwt

from .config import get_auth_settings


class TokenError(Exception):
    """Raised when an access token is invalid, expired, or the wrong type."""


def create_access_token(user_id: "uuid.UUID | str", role: str) -> str:
    settings = get_auth_settings()
    now = datetime.now(timezone.utc)
    payload = {
        "sub": str(user_id),
        "role": role,
        "type": "access",
        "iat": now,
        "exp": now + timedelta(minutes=settings.access_ttl_minutes),
    }
    return jwt.encode(payload, settings.jwt_secret, algorithm=settings.algorithm)


def decode_access_token(token: str) -> dict:
    settings = get_auth_settings()
    try:
        claims = jwt.decode(token, settings.jwt_secret, algorithms=[settings.algorithm])
    except jwt.PyJWTError as exc:
        raise TokenError(str(exc)) from exc
    if claims.get("type") != "access":
        raise TokenError("not an access token")
    return claims


def generate_refresh_token() -> str:
    return secrets.token_urlsafe(32)


def hash_refresh_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def refresh_token_expiry() -> datetime:
    settings = get_auth_settings()
    return datetime.now(timezone.utc) + timedelta(days=settings.refresh_ttl_days)
