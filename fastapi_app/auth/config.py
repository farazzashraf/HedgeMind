"""Auth settings sourced from environment variables.

Read at call time (not import time) so tests can monkeypatch env and so a
missing secret fails loudly only when auth is actually used.
"""

import os
from dataclasses import dataclass


_PLACEHOLDER_SECRETS = {"change_me_generate_a_long_random_secret", "changeme", "secret"}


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
    if secret in _PLACEHOLDER_SECRETS:
        raise RuntimeError(
            "JWT_SECRET is still the example placeholder. Generate one: openssl rand -hex 32"
        )
    if len(secret) < 16:
        raise RuntimeError("JWT_SECRET is too short (need >= 16 chars); generate: openssl rand -hex 32")
    return AuthSettings(
        jwt_secret=secret,
        access_ttl_minutes=int(os.getenv("ACCESS_TOKEN_TTL_MINUTES", "15")),
        refresh_ttl_days=int(os.getenv("REFRESH_TOKEN_TTL_DAYS", "7")),
        admin_signup_code=os.getenv("ADMIN_SIGNUP_CODE"),
    )
