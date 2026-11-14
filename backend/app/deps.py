"""Shared dependencies: password hashing, session auth, activity logging, logged AI calls."""

import hashlib
import hmac
import secrets
from datetime import timedelta
from typing import Optional, Type

from fastapi import Depends, Header, HTTPException
from sqlalchemy.orm import Session

from . import groq_service
from .database import get_db
from .groq_service import AIError, T
from .models import ActivityLog, AuthSession, User, utcnow

PBKDF2_ROUNDS = 200_000


def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), PBKDF2_ROUNDS).hex()
    return f"{salt}${digest}"


def verify_password(password: str, stored: str) -> bool:
    try:
        salt, digest = stored.split("$", 1)
    except ValueError:
        return False
    check = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), PBKDF2_ROUNDS).hex()
    return hmac.compare_digest(check, digest)


def create_session(db: Session, user: User) -> str:
    token = secrets.token_urlsafe(32)
    db.add(AuthSession(token=token, user_id=user.id))
    return token


def _bearer(authorization: Optional[str]) -> Optional[str]:
    if authorization and authorization.lower().startswith("bearer "):
        return authorization[7:].strip() or None
    return None


def get_current_user(
    authorization: Optional[str] = Header(default=None), db: Session = Depends(get_db)
) -> User:
    token = _bearer(authorization)
    session = db.get(AuthSession, token) if token else None
    user = db.get(User, session.user_id) if session else None
    if not user:
        raise HTTPException(status_code=401, detail="Please log in to continue.")
    if utcnow() - user.last_active > timedelta(minutes=1):
        user.last_active = utcnow()
        db.commit()
    return user


def log_activity(db: Session, user_id: Optional[int], category: str, action: str, detail: str = "") -> None:
    db.add(ActivityLog(user_id=user_id, category=category, action=action, detail=detail[:300]))


async def ai_text(db: Session, user: User, feature: str, messages: list[dict], detail: str = "", **kw) -> str:
    try:
        text = await groq_service.complete(messages, **kw)
    except AIError as exc:
        _log_failure(db, user, feature, exc)
        raise
    log_activity(db, user.id, "ai", feature, detail)
    return text


async def ai_json(
    db: Session, user: User, feature: str, messages: list[dict], schema: Type[T], detail: str = "", **kw
) -> T:
    try:
        data = await groq_service.complete_json(messages, schema, **kw)
    except AIError as exc:
        _log_failure(db, user, feature, exc)
        raise
    log_activity(db, user.id, "ai", feature, detail)
    return data


def _log_failure(db: Session, user: User, feature: str, exc: AIError) -> None:
    db.rollback()
    log_activity(db, user.id, "ai_error", feature, exc.code)
    db.commit()
