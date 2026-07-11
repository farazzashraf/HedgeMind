"""/api/auth/* endpoints."""

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from database.db import get_session
from database.models import User, VALID_ROLES
from . import service
from .config import get_auth_settings
from .dependencies import get_current_user
from .schemas import LoginRequest, RefreshRequest, SignupRequest, TokenResponse, UserResponse
from .tokens import create_access_token, generate_refresh_token

router = APIRouter(prefix="/api/auth", tags=["auth"])


def _token_response(user, raw_refresh: str) -> TokenResponse:
    return TokenResponse(
        access_token=create_access_token(user.id, user.role),
        refresh_token=raw_refresh,
        user=UserResponse(id=str(user.id), email=user.email, role=user.role),
    )


@router.post("/signup", response_model=TokenResponse, status_code=status.HTTP_201_CREATED)
async def signup(body: SignupRequest, session: AsyncSession = Depends(get_session)):
    if body.role not in VALID_ROLES:
        raise HTTPException(status_code=422, detail="invalid role")
    if body.role == "admin":
        settings = get_auth_settings()
        if not settings.admin_signup_code or body.admin_code != settings.admin_signup_code:
            raise HTTPException(status_code=403, detail="invalid admin code")
    try:
        user = await service.create_user_with_profile(
            session,
            email=body.email, password=body.password, role=body.role,
            first_name=body.first_name, last_name=body.last_name,
            extra={"company_name": body.company_name},
        )
    except service.EmailAlreadyExists:
        raise HTTPException(status_code=409, detail="email already registered")
    raw_refresh = generate_refresh_token()
    await service.store_refresh_token(session, user_id=user.id, raw_token=raw_refresh)
    # get_session commits on successful return
    return _token_response(user, raw_refresh)


@router.post("/login", response_model=TokenResponse)
async def login(body: LoginRequest, session: AsyncSession = Depends(get_session)):
    try:
        user = await service.authenticate_user(session, email=body.email, password=body.password)
    except service.AuthError:
        raise HTTPException(status_code=401, detail="invalid credentials")
    raw_refresh = generate_refresh_token()
    await service.store_refresh_token(session, user_id=user.id, raw_token=raw_refresh)
    return _token_response(user, raw_refresh)


@router.post("/refresh", response_model=TokenResponse)
async def refresh(body: RefreshRequest, session: AsyncSession = Depends(get_session)):
    try:
        user, new_raw = await service.rotate_refresh_token(session, raw_token=body.refresh_token)
    except service.AuthError:
        raise HTTPException(status_code=401, detail="invalid refresh token")
    return _token_response(user, new_raw)


@router.post("/logout")
async def logout(body: RefreshRequest, session: AsyncSession = Depends(get_session)):
    await service.revoke_refresh_token(session, raw_token=body.refresh_token)
    return {"status": "ok"}


@router.get("/me", response_model=UserResponse)
async def me(user: User = Depends(get_current_user)):
    return UserResponse(id=str(user.id), email=user.email, role=user.role)
