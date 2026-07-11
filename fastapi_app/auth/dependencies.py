"""FastAPI auth dependencies."""

from fastapi import Depends, Header, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from database.db import get_session
from database.models import User
from . import service
from .tokens import TokenError, decode_access_token

_UNAUTHORIZED = HTTPException(
    status_code=status.HTTP_401_UNAUTHORIZED,
    detail="not authenticated",
    headers={"WWW-Authenticate": "Bearer"},
)


async def get_current_user(
    authorization: str | None = Header(default=None),
    session: AsyncSession = Depends(get_session),
) -> User:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise _UNAUTHORIZED
    token = authorization.split(" ", 1)[1].strip()
    try:
        claims = decode_access_token(token)
    except TokenError:
        raise _UNAUTHORIZED
    user = await service.get_user_by_id(session, claims["sub"])
    if user is None:
        raise _UNAUTHORIZED
    return user


def require_role(*roles: str):
    async def _dep(user: User = Depends(get_current_user)) -> User:
        if user.role not in roles:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="forbidden")
        return user
    return _dep


async def authenticate_websocket(websocket) -> "User | None":
    token = websocket.query_params.get("token")
    if not token:
        return None
    try:
        claims = decode_access_token(token)
    except TokenError:
        return None
    from database.db import AsyncSessionLocal
    async with AsyncSessionLocal() as session:
        return await service.get_user_by_id(session, claims["sub"])
