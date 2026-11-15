import re
from datetime import timedelta
from typing import Optional

from fastapi import APIRouter, Depends, Header, HTTPException
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from ..config import settings
from ..database import get_db
from ..deps import (_bearer, create_session, get_current_user, hash_password, log_activity,
                    verify_password)
from ..google_auth import verify_credential
from ..models import ActivityLog, AuthSession, ChatMessage, ChatThread, JotterNote, Profile, User, utcnow
from ..schemas import AuthOut, GoogleLoginIn, LoginIn, ProfileIn, RegisterIn, UserOut

router = APIRouter(tags=["auth & profile"])

# Accounts created through Google have no password; this marker never matches verify_password.
NO_PASSWORD = "!google"


@router.get("/auth/config")
def auth_config():
    """Public sign-in options for the login page."""
    return {"google_client_id": settings.GOOGLE_CLIENT_ID}


def _free_username(db: Session, email: str) -> str:
    base = re.sub(r"[^A-Za-z0-9_.-]", "", email.split("@")[0])[:50]
    if len(base) < 3:
        base = f"{base}student"
    candidate, n = base, 1
    while db.scalar(select(User.id).where(func.lower(User.username) == candidate.lower())):
        n += 1
        candidate = f"{base}{n}"
    return candidate


@router.post("/auth/google", response_model=AuthOut)
async def google_login(body: GoogleLoginIn, db: Session = Depends(get_db)):
    """Signs in with a Google ID token, creating the account on first use.

    An existing account with the same (Google-verified) email is signed in, so students who
    registered with a password can also use Google.
    """
    claims = await verify_credential(body.credential)
    email = claims["email"].strip().lower()
    user = db.scalar(select(User).where(User.email == email))
    created = user is None
    if created:
        user = User(username=_free_username(db, email), email=email,
                    full_name=(claims.get("name") or "").strip()[:120], password_hash=NO_PASSWORD)
        user.profile = Profile()
        db.add(user)
        db.flush()
    elif not user.full_name and claims.get("name"):
        user.full_name = claims["name"].strip()[:120]
    token = create_session(db, user)
    user.last_active = utcnow()
    log_activity(db, user.id, "auth", "google_register" if created else "google_login")
    db.commit()
    return {"token": token, "user": user}


@router.post("/auth/register", response_model=AuthOut, status_code=201)
def register(body: RegisterIn, db: Session = Depends(get_db)):
    username, email = body.username.strip(), body.email.strip().lower()
    clash = db.scalar(
        select(User).where(or_(func.lower(User.username) == username.lower(), User.email == email))
    )
    if clash:
        field = "username" if clash.username.lower() == username.lower() else "email"
        raise HTTPException(409, f"That {field} is already registered. Try logging in instead.")
    user = User(username=username, email=email, full_name=body.full_name.strip(),
                password_hash=hash_password(body.password))
    user.profile = Profile()
    db.add(user)
    db.flush()
    token = create_session(db, user)
    log_activity(db, user.id, "auth", "register")
    db.commit()
    return {"token": token, "user": user}


@router.post("/auth/login", response_model=AuthOut)
def login(body: LoginIn, db: Session = Depends(get_db)):
    ident = body.identifier.strip().lower()
    user = db.scalar(select(User).where(or_(func.lower(User.username) == ident, User.email == ident)))
    if not user or not verify_password(body.password, user.password_hash):
        raise HTTPException(401, "Incorrect username/email or password.")
    token = create_session(db, user)
    user.last_active = utcnow()
    log_activity(db, user.id, "auth", "login")
    db.commit()
    return {"token": token, "user": user}


@router.post("/auth/logout", status_code=204)
def logout(authorization: Optional[str] = Header(default=None), db: Session = Depends(get_db)):
    session = db.get(AuthSession, _bearer(authorization) or "")
    if session:
        db.delete(session)
        db.commit()


@router.get("/auth/me", response_model=UserOut)
def me(user: User = Depends(get_current_user)):
    return user


@router.put("/profile", response_model=UserOut)
def update_profile(body: ProfileIn, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    data = body.model_dump(exclude_unset=True, exclude_none=True)
    if "full_name" in data:
        user.full_name = data.pop("full_name").strip()
    first_time = bool(data.get("onboarded")) and not user.profile.onboarded
    for field, value in data.items():
        setattr(user.profile, field, value.strip() if isinstance(value, str) else value)
    p = user.profile
    # Keep fields that don't apply to the chosen tier empty so AI context stays clean.
    if p.tier != "tertiary":
        p.institution_type = p.institution = p.faculty = p.department = p.semester = ""
    if p.tier != "secondary" or p.class_level.upper().startswith("JSS"):
        p.track = ""
    log_activity(db, user.id, "profile", "onboarding_completed" if first_time else "profile_updated")
    db.commit()
    return user


@router.get("/profile/stats")
def stats(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    def count(model, *where):
        return db.scalar(select(func.count()).select_from(model).where(*where)) or 0

    days = {
        ts.date()
        for ts in db.scalars(select(ActivityLog.created_at).where(ActivityLog.user_id == user.id))
    }
    today = utcnow().date()
    cursor = today if today in days else today - timedelta(days=1)
    streak = 0
    while cursor in days:
        streak += 1
        cursor -= timedelta(days=1)

    return {
        "notes": count(JotterNote, JotterNote.user_id == user.id),
        "chat_threads": count(ChatThread, ChatThread.user_id == user.id),
        "questions_asked": db.scalar(
            select(func.count()).select_from(ChatMessage).join(ChatThread)
            .where(ChatThread.user_id == user.id, ChatMessage.role == "user")
        ) or 0,
        "lessons_studied": count(ActivityLog, ActivityLog.user_id == user.id, ActivityLog.action == "lesson_view"),
        "ai_requests": count(ActivityLog, ActivityLog.user_id == user.id, ActivityLog.category == "ai"),
        "active_days": len(days),
        "streak_days": streak,
    }
