"""Auth settings sourced from environment variables.

Read at call time (not import time) so tests can monkeypatch env and so a
missing secret fails loudly only when auth is actually used.
"""

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class AuthSettings:
    jwt_secret: str
    access_ttl_minutes: int
    refresh_ttl_days: int
    admin_signup_code: str | None
    algorithm: str = "HS256"


def get_auth_settings() -> AuthSettings:
    secret = os.getenv("JWT_SECRET")
    if not secret:
        raise RuntimeError("JWT_SECRET is not set")
    return AuthSettings(
        jwt_secret=secret,
        access_ttl_minutes=int(os.getenv("ACCESS_TOKEN_TTL_MINUTES", "15")),
        refresh_ttl_days=int(os.getenv("REFRESH_TOKEN_TTL_DAYS", "7")),
        admin_signup_code=os.getenv("ADMIN_SIGNUP_CODE"),
    )
