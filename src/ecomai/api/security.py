"""JWT bearer authentication (OAuth2 password flow) with PBKDF2 password hashing."""
from __future__ import annotations

import hashlib
import hmac
import os
from datetime import datetime, timedelta, timezone
from functools import lru_cache

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from pydantic import BaseModel

from ecomai.core.config import get_settings, is_public

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/token")


class User(BaseModel):
    username: str
    role: str = "analyst"


def hash_password(password: str, salt: bytes | None = None) -> str:
    salt = salt or os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 200_000)
    return f"{salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    salt_hex, digest_hex = stored.split("$")
    candidate = hash_password(password, bytes.fromhex(salt_hex)).split("$")[1]
    return hmac.compare_digest(candidate, digest_hex)


@lru_cache
def _users() -> dict[str, dict]:
    """Demo user store (swap for a real DB / identity provider in production)."""
    s = get_settings()
    users = {s.demo_username: {"hash": hash_password(s.demo_password.get_secret_value()), "role": "viewer"}}
    admin_user, admin_pw = os.getenv("ADMIN_USERNAME"), os.getenv("ADMIN_PASSWORD")
    if admin_user and admin_pw:  # optional private owner login for public deployments
        users[admin_user] = {"hash": hash_password(admin_pw), "role": "admin"}
    return users


def authenticate(username: str, password: str) -> User | None:
    u = _users().get(username)
    if u and verify_password(password, u["hash"]):
        return User(username=username, role=u["role"])
    return None


def create_access_token(user: User) -> str:
    s = get_settings()
    payload = {"sub": user.username, "role": user.role,
               "exp": datetime.now(timezone.utc) + timedelta(minutes=s.jwt_expire_minutes)}
    return jwt.encode(payload, s.jwt_secret.get_secret_value(), algorithm=s.jwt_algorithm)


async def get_current_user(token: str = Depends(oauth2_scheme)) -> User:
    s = get_settings()
    try:
        payload = jwt.decode(token, s.jwt_secret.get_secret_value(), algorithms=[s.jwt_algorithm])
    except jwt.PyJWTError as exc:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or expired token",
                            headers={"WWW-Authenticate": "Bearer"}) from exc
    return User(username=payload["sub"], role=payload.get("role", "analyst"))


async def require_owner(user: User = Depends(get_current_user)) -> User:
    """Owner-only actions (retrain, rebuild index, clear cache, edit prompts, heavy evaluation).
    Locally everyone is the owner; with PUBLIC_MODE=true only the ADMIN_USERNAME login may use them."""
    if is_public() and user.role != "admin":
        raise HTTPException(status.HTTP_403_FORBIDDEN, "This action is disabled in the public demo.")
    return user
