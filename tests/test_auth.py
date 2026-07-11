"""Phase 2 backend auth tests."""

from auth.hashing import hash_password, verify_password


def test_hash_password_is_not_plaintext_and_verifies():
    hashed = hash_password("s3cret-pw")
    assert hashed != "s3cret-pw"
    assert hashed.startswith("$2")  # bcrypt hashes start with $2a/$2b/$2y
    assert verify_password("s3cret-pw", hashed) is True


def test_verify_password_rejects_wrong_password():
    hashed = hash_password("s3cret-pw")
    assert verify_password("wrong", hashed) is False


def test_hash_password_salts_are_unique():
    assert hash_password("same") != hash_password("same")


def test_verify_password_returns_false_on_malformed_hash():
    assert verify_password("anything", "not-a-real-hash") is False


import uuid
from datetime import datetime, timezone

import pytest


def test_get_auth_settings_reads_env(monkeypatch):
    from auth.config import get_auth_settings
    monkeypatch.setenv("JWT_SECRET", "test-secret-value-not-a-placeholder")
    monkeypatch.setenv("ACCESS_TOKEN_TTL_MINUTES", "5")
    monkeypatch.setenv("REFRESH_TOKEN_TTL_DAYS", "3")
    monkeypatch.setenv("ADMIN_SIGNUP_CODE", "letmein")
    s = get_auth_settings()
    assert s.jwt_secret == "test-secret-value-not-a-placeholder"
    assert s.access_ttl_minutes == 5
    assert s.refresh_ttl_days == 3
    assert s.admin_signup_code == "letmein"
    assert s.algorithm == "HS256"


def test_get_auth_settings_requires_secret(monkeypatch):
    from auth.config import get_auth_settings
    monkeypatch.delenv("JWT_SECRET", raising=False)
    with pytest.raises(RuntimeError):
        get_auth_settings()


def test_get_auth_settings_rejects_placeholder_secret(monkeypatch):
    from auth.config import get_auth_settings
    monkeypatch.setenv("JWT_SECRET", "change_me_generate_a_long_random_secret")
    with pytest.raises(RuntimeError):
        get_auth_settings()


def test_access_token_roundtrip(monkeypatch):
    from auth.tokens import create_access_token, decode_access_token
    monkeypatch.setenv("JWT_SECRET", "test-secret-value-not-a-placeholder")
    uid = uuid.uuid4()
    token = create_access_token(uid, "developer")
    claims = decode_access_token(token)
    assert claims["sub"] == str(uid)
    assert claims["role"] == "developer"
    assert claims["type"] == "access"


def test_decode_rejects_tampered_token(monkeypatch):
    from auth.tokens import create_access_token, decode_access_token, TokenError
    monkeypatch.setenv("JWT_SECRET", "test-secret-value-not-a-placeholder")
    token = create_access_token(uuid.uuid4(), "client")
    with pytest.raises(TokenError):
        decode_access_token(token + "x")


def test_decode_rejects_wrong_secret(monkeypatch):
    from auth.tokens import create_access_token, decode_access_token, TokenError
    monkeypatch.setenv("JWT_SECRET", "secret-a-long-enough-value")
    token = create_access_token(uuid.uuid4(), "client")
    monkeypatch.setenv("JWT_SECRET", "secret-b-long-enough-value")
    with pytest.raises(TokenError):
        decode_access_token(token)


def test_refresh_token_hash_is_stable_and_opaque():
    from auth.tokens import generate_refresh_token, hash_refresh_token
    raw = generate_refresh_token()
    assert len(raw) > 20
    h1 = hash_refresh_token(raw)
    h2 = hash_refresh_token(raw)
    assert h1 == h2                      # deterministic
    assert h1 != raw                     # not plaintext
    assert len(h1) == 64                 # hex sha-256


def test_refresh_token_expiry_is_future_and_tzaware(monkeypatch):
    from auth.tokens import refresh_token_expiry
    monkeypatch.setenv("REFRESH_TOKEN_TTL_DAYS", "7")
    exp = refresh_token_expiry()
    assert exp.tzinfo is not None
    assert exp > datetime.now(timezone.utc)


from database.db import AsyncSessionLocal, engine
from sqlalchemy import text as _sql_text


@pytest.fixture(autouse=True)
async def _dispose_engine_after_async_auth_tests():
    yield
    await engine.dispose()


async def _delete_user_by_email(email: str):
    async with AsyncSessionLocal() as s:
        await s.execute(_sql_text("DELETE FROM users WHERE email = :e"), {"e": email})
        await s.commit()


@pytest.mark.integration
async def test_create_user_with_profile_creates_user_and_profile(monkeypatch):
    monkeypatch.setenv("JWT_SECRET", "test-secret-value-not-a-placeholder")
    from auth import service
    email = "dev-create@phase2-test.local"
    await _delete_user_by_email(email)
    try:
        async with AsyncSessionLocal() as s:
            user = await service.create_user_with_profile(
                s, email=email, password="pw12345", role="developer",
                first_name="Dev", last_name="Test", extra={},
            )
            await s.commit()
            assert user.email == email
            assert user.role == "developer"
            # profile row exists and is linked by id
            prof = await s.execute(
                _sql_text("SELECT email FROM profiles_candidate WHERE id = :id"),
                {"id": user.id},
            )
            assert prof.scalar_one() == email
    finally:
        await _delete_user_by_email(email)


@pytest.mark.integration
async def test_create_user_duplicate_email_raises(monkeypatch):
    monkeypatch.setenv("JWT_SECRET", "test-secret-value-not-a-placeholder")
    from auth import service
    email = "dup@phase2-test.local"
    await _delete_user_by_email(email)
    try:
        async with AsyncSessionLocal() as s:
            await service.create_user_with_profile(
                s, email=email, password="pw", role="client",
                first_name="C", last_name="One", extra={"company_name": "Acme"},
            )
            await s.commit()
        async with AsyncSessionLocal() as s:
            with pytest.raises(service.EmailAlreadyExists):
                await service.create_user_with_profile(
                    s, email=email, password="pw", role="client",
                    first_name="C", last_name="Two", extra={"company_name": "Beta"},
                )
                await s.commit()
    finally:
        await _delete_user_by_email(email)


@pytest.mark.integration
async def test_authenticate_user_success_and_failure(monkeypatch):
    monkeypatch.setenv("JWT_SECRET", "test-secret-value-not-a-placeholder")
    from auth import service
    email = "auth@phase2-test.local"
    await _delete_user_by_email(email)
    try:
        async with AsyncSessionLocal() as s:
            await service.create_user_with_profile(
                s, email=email, password="rightpw", role="developer",
                first_name="A", last_name="U", extra={},
            )
            await s.commit()
        async with AsyncSessionLocal() as s:
            user = await service.authenticate_user(s, email=email, password="rightpw")
            assert user.email == email
        async with AsyncSessionLocal() as s:
            with pytest.raises(service.AuthError):
                await service.authenticate_user(s, email=email, password="wrongpw")
        async with AsyncSessionLocal() as s:
            with pytest.raises(service.AuthError):
                await service.authenticate_user(s, email="nobody@phase2-test.local", password="x")
    finally:
        await _delete_user_by_email(email)


@pytest.mark.integration
async def test_refresh_token_rotation_and_reuse_defense(monkeypatch):
    monkeypatch.setenv("JWT_SECRET", "test-secret-value-not-a-placeholder")
    from auth import service
    email = "rot@phase2-test.local"
    await _delete_user_by_email(email)
    try:
        async with AsyncSessionLocal() as s:
            user = await service.create_user_with_profile(
                s, email=email, password="pw", role="developer",
                first_name="R", last_name="T", extra={},
            )
            await s.commit()
            uid = user.id
        from auth.tokens import generate_refresh_token
        raw = generate_refresh_token()
        async with AsyncSessionLocal() as s:
            await service.store_refresh_token(s, user_id=uid, raw_token=raw)
            await s.commit()
        # rotate: old token becomes invalid, new one works
        async with AsyncSessionLocal() as s:
            rotated_user, new_raw = await service.rotate_refresh_token(s, raw_token=raw)
            await s.commit()
            assert rotated_user.id == uid
            assert new_raw != raw
        # reusing the old (now revoked) token fails AND nukes the family
        async with AsyncSessionLocal() as s:
            with pytest.raises(service.AuthError):
                await service.rotate_refresh_token(s, raw_token=raw)
                await s.commit()
        # after family revocation, even the new token is dead
        async with AsyncSessionLocal() as s:
            with pytest.raises(service.AuthError):
                await service.rotate_refresh_token(s, raw_token=new_raw)
                await s.commit()
    finally:
        await _delete_user_by_email(email)


@pytest.mark.integration
async def test_seeded_developer_can_authenticate(monkeypatch):
    monkeypatch.setenv("JWT_SECRET", "test-secret-value-not-a-placeholder")
    from auth import service
    async with AsyncSessionLocal() as s:
        user = await service.authenticate_user(
            s, email="dev@vetrics.test", password="devpassword123"
        )
        assert user.role == "developer"


import httpx
from fastapi import FastAPI


def _auth_app():
    from auth.routes import router
    app = FastAPI()
    app.include_router(router)
    return app


@pytest.mark.integration
async def test_signup_then_login_flow(monkeypatch):
    monkeypatch.setenv("JWT_SECRET", "test-secret-value-not-a-placeholder")
    email = "endpoint-signup@phase2-test.local"
    await _delete_user_by_email(email)
    app = _auth_app()
    transport = httpx.ASGITransport(app=app)
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
            r = await c.post("/api/auth/signup", json={
                "email": email, "password": "pw123456", "role": "developer",
                "first_name": "E", "last_name": "P",
            })
            assert r.status_code == 201, r.text
            body = r.json()
            assert body["token_type"] == "bearer"
            assert body["user"]["email"] == email
            assert body["access_token"] and body["refresh_token"]

            r2 = await c.post("/api/auth/login", json={"email": email, "password": "pw123456"})
            assert r2.status_code == 200, r2.text
            assert r2.json()["user"]["role"] == "developer"

            r3 = await c.post("/api/auth/login", json={"email": email, "password": "nope"})
            assert r3.status_code == 401
    finally:
        await _delete_user_by_email(email)


@pytest.mark.integration
async def test_signup_duplicate_returns_409(monkeypatch):
    monkeypatch.setenv("JWT_SECRET", "test-secret-value-not-a-placeholder")
    email = "endpoint-dup@phase2-test.local"
    await _delete_user_by_email(email)
    app = _auth_app()
    transport = httpx.ASGITransport(app=app)
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
            payload = {"email": email, "password": "pw123456", "role": "client",
                       "first_name": "C", "last_name": "D", "company_name": "Acme"}
            assert (await c.post("/api/auth/signup", json=payload)).status_code == 201
            assert (await c.post("/api/auth/signup", json=payload)).status_code == 409
    finally:
        await _delete_user_by_email(email)


@pytest.mark.integration
async def test_admin_signup_requires_code(monkeypatch):
    monkeypatch.setenv("JWT_SECRET", "test-secret-value-not-a-placeholder")
    monkeypatch.setenv("ADMIN_SIGNUP_CODE", "the-code")
    email = "endpoint-admin@phase2-test.local"
    await _delete_user_by_email(email)
    app = _auth_app()
    transport = httpx.ASGITransport(app=app)
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
            bad = await c.post("/api/auth/signup", json={
                "email": email, "password": "pw123456", "role": "admin",
                "first_name": "A", "last_name": "D", "admin_code": "wrong"})
            assert bad.status_code == 403
            good = await c.post("/api/auth/signup", json={
                "email": email, "password": "pw123456", "role": "admin",
                "first_name": "A", "last_name": "D", "admin_code": "the-code"})
            assert good.status_code == 201, good.text
    finally:
        await _delete_user_by_email(email)


@pytest.mark.integration
async def test_refresh_rotates_and_logout_revokes(monkeypatch):
    monkeypatch.setenv("JWT_SECRET", "test-secret-value-not-a-placeholder")
    email = "endpoint-refresh@phase2-test.local"
    await _delete_user_by_email(email)
    app = _auth_app()
    transport = httpx.ASGITransport(app=app)
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
            signup = (await c.post("/api/auth/signup", json={
                "email": email, "password": "pw123456", "role": "developer",
                "first_name": "R", "last_name": "F"})).json()
            old_refresh = signup["refresh_token"]

            rot = await c.post("/api/auth/refresh", json={"refresh_token": old_refresh})
            assert rot.status_code == 200, rot.text
            new_refresh = rot.json()["refresh_token"]
            assert new_refresh != old_refresh

            # old refresh now rejected
            assert (await c.post("/api/auth/refresh", json={"refresh_token": old_refresh})).status_code == 401

            # logout revokes the new one
            assert (await c.post("/api/auth/logout", json={"refresh_token": new_refresh})).status_code == 200
            assert (await c.post("/api/auth/refresh", json={"refresh_token": new_refresh})).status_code == 401
    finally:
        await _delete_user_by_email(email)


@pytest.mark.integration
async def test_me_requires_valid_token(monkeypatch):
    monkeypatch.setenv("JWT_SECRET", "test-secret-value-not-a-placeholder")
    email = "endpoint-me@phase2-test.local"
    await _delete_user_by_email(email)
    app = _auth_app()
    transport = httpx.ASGITransport(app=app)
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
            signup = (await c.post("/api/auth/signup", json={
                "email": email, "password": "pw123456", "role": "developer",
                "first_name": "M", "last_name": "E"})).json()
            access = signup["access_token"]

            # no token -> 401
            assert (await c.get("/api/auth/me")).status_code == 401
            # bad token -> 401
            assert (await c.get("/api/auth/me",
                    headers={"Authorization": "Bearer garbage"})).status_code == 401
            # good token -> 200 with the right user
            ok = await c.get("/api/auth/me", headers={"Authorization": f"Bearer {access}"})
            assert ok.status_code == 200, ok.text
            assert ok.json()["email"] == email
    finally:
        await _delete_user_by_email(email)


@pytest.mark.integration
async def test_require_role_blocks_wrong_role(monkeypatch):
    monkeypatch.setenv("JWT_SECRET", "test-secret-value-not-a-placeholder")
    email = "endpoint-role@phase2-test.local"
    await _delete_user_by_email(email)
    from auth.dependencies import require_role, get_current_user
    from fastapi import Depends, FastAPI
    app = _auth_app()

    @app.get("/only-clients")
    async def only_clients(user=Depends(require_role("client"))):
        return {"ok": True}

    @app.get("/any-user")
    async def any_user(user=Depends(get_current_user)):
        return {"role": user.role}

    transport = httpx.ASGITransport(app=app)
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
            signup = (await c.post("/api/auth/signup", json={
                "email": email, "password": "pw123456", "role": "developer",
                "first_name": "D", "last_name": "R"})).json()
            access = signup["access_token"]
            h = {"Authorization": f"Bearer {access}"}
            # developer hitting a client-only route -> 403
            assert (await c.get("/only-clients", headers=h)).status_code == 403
            # developer hitting an any-user route -> 200
            assert (await c.get("/any-user", headers=h)).status_code == 200
    finally:
        await _delete_user_by_email(email)


@pytest.mark.integration
async def test_signup_rejects_short_password(monkeypatch):
    monkeypatch.setenv("JWT_SECRET", "test-secret-value-not-a-placeholder")
    email = "endpoint-shortpw@phase2-test.local"
    await _delete_user_by_email(email)
    app = _auth_app()
    transport = httpx.ASGITransport(app=app)
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
            r = await c.post("/api/auth/signup", json={
                "email": email, "password": "short", "role": "developer",
                "first_name": "S", "last_name": "P"})
            assert r.status_code == 422, r.text
    finally:
        await _delete_user_by_email(email)


@pytest.mark.integration
async def test_signup_rejects_overlong_password(monkeypatch):
    """bcrypt 5 RAISES above 72 bytes (it does not truncate), so the schema must
    reject long passwords with 422 rather than let hash_password() 500."""
    monkeypatch.setenv("JWT_SECRET", "test-secret-value-not-a-placeholder")
    email = "endpoint-longpw@phase2-test.local"
    await _delete_user_by_email(email)
    app = _auth_app()
    transport = httpx.ASGITransport(app=app)
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
            r = await c.post("/api/auth/signup", json={
                "email": email, "password": "a" * 73, "role": "developer",
                "first_name": "L", "last_name": "P"})
            assert r.status_code == 422, r.text
    finally:
        await _delete_user_by_email(email)


@pytest.mark.integration
@pytest.mark.slow
async def test_protected_route_requires_token_but_auth_and_health_are_public(monkeypatch):
    monkeypatch.setenv("JWT_SECRET", "test-secret-value-not-a-placeholder")
    import importlib
    main2 = importlib.import_module("main2")
    transport = httpx.ASGITransport(app=main2.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
        # health is public
        assert (await c.get("/")).status_code == 200
        # a protected developer route without a token -> 401
        # (path picked from developer_routes.py: GET /api/developer/profile/{user_id})
        r = await c.get("/api/developer/profile/00000000-0000-0000-0000-000000000000")
        assert r.status_code == 401
        # Reachability probe: a body missing a required field triggers Pydantic 422,
        # which is only possible if the route was reached WITHOUT an auth dependency.
        # If auth_router_v2 were ever wrongly protected, get_current_user would return
        # 401 before validation ran — so 422 (and not 401) proves the route is public.
        r2 = await c.post("/api/auth/login", json={"email": "x@y.z"})  # no "password"
        assert r2.status_code == 422, r2.text


@pytest.mark.slow
def test_websocket_rejects_missing_token():
    """An unauthenticated WS connection must be rejected with close code 1008
    (policy violation), not silently upgraded. Covers the chat_routes.py fix
    where the socket is now accepted before the 1008 close so uvicorn actually
    puts the close code on the wire (see chat_routes.py websocket_chat)."""
    from fastapi.testclient import TestClient
    from starlette.websockets import WebSocketDisconnect
    import importlib
    main2 = importlib.import_module("main2")
    client = TestClient(main2.app)
    with pytest.raises(WebSocketDisconnect) as exc_info:
        with client.websocket_connect("/ws/chat/test-match-id") as ws:
            ws.receive_text()
    assert exc_info.value.code == 1008
