"""Admin overseer API. Deliberately open (no auth/RBAC) for rapid testing, per the project brief."""

from datetime import timedelta

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..database import get_db
from ..models import (ActivityLog, ChatMessage, ChatThread, Group, JotterNote, LibraryBook, Profile,
                      Subject, Tier, User, utcnow)
from ..schemas import BookDetail, BookIn, GroupIn, GroupOut, SubjectIn, SubjectOut, TierIn, TierOut, UserOut

router = APIRouter(prefix="/admin", tags=["admin"])


def _count(db: Session, model, *where) -> int:
    return db.scalar(select(func.count()).select_from(model).where(*where)) or 0


def _activity_rows(db: Session, *where, limit: int = 20) -> list[dict]:
    rows = db.execute(
        select(ActivityLog, User.username).outerjoin(User, User.id == ActivityLog.user_id)
        .where(*where).order_by(ActivityLog.id.desc()).limit(limit)
    ).all()
    return [{"id": a.id, "username": username or "—", "category": a.category, "action": a.action,
             "detail": a.detail, "created_at": a.created_at} for a, username in rows]


@router.get("/overview")
def overview(db: Session = Depends(get_db)):
    by_tier = dict(db.execute(select(Profile.tier, func.count()).group_by(Profile.tier)).all())
    today = utcnow().date()
    week = [today - timedelta(days=offset) for offset in range(6, -1, -1)]
    ai_days = {day: 0 for day in week}
    for ts in db.scalars(select(ActivityLog.created_at).where(
            ActivityLog.category == "ai", ActivityLog.created_at >= utcnow() - timedelta(days=7))):
        if ts.date() in ai_days:
            ai_days[ts.date()] += 1
    return {
        "students": {
            "total": _count(db, User),
            "primary": by_tier.get("primary", 0),
            "secondary": by_tier.get("secondary", 0),
            "tertiary": by_tier.get("tertiary", 0),
            "not_onboarded": by_tier.get(None, 0),
        },
        "active_subjects": _count(db, Subject),
        "groups": _count(db, Group),
        "library_books": _count(db, LibraryBook),
        "notes_created": _count(db, JotterNote),
        "chat_threads": _count(db, ChatThread),
        "chat_messages": _count(db, ChatMessage),
        "ai_requests": _count(db, ActivityLog, ActivityLog.category == "ai"),
        "ai_errors": _count(db, ActivityLog, ActivityLog.category == "ai_error"),
        "ai_requests_by_day": [{"date": day.isoformat(), "count": ai_days[day]} for day in week],
        "recent_activity": _activity_rows(db, limit=12),
    }


# ------------------------------------------------------------------ users

@router.get("/users")
def list_users(db: Session = Depends(get_db)):
    def per_user(model, column):
        return dict(db.execute(select(column, func.count()).select_from(model).group_by(column)).all())

    notes = per_user(JotterNote, JotterNote.user_id)
    ai = dict(db.execute(select(ActivityLog.user_id, func.count())
                         .where(ActivityLog.category == "ai").group_by(ActivityLog.user_id)).all())
    users = db.scalars(select(User).order_by(User.created_at.desc())).all()
    return [{**UserOut.model_validate(u).model_dump(), "notes": notes.get(u.id, 0),
             "ai_requests": ai.get(u.id, 0)} for u in users]


@router.get("/users/{user_id}")
def user_detail(user_id: int, db: Session = Depends(get_db)):
    user = db.get(User, user_id)
    if not user:
        raise HTTPException(404, "User not found.")
    return {
        "user": UserOut.model_validate(user),
        "notes": _count(db, JotterNote, JotterNote.user_id == user_id),
        "chat_threads": _count(db, ChatThread, ChatThread.user_id == user_id),
        "ai_requests": _count(db, ActivityLog, ActivityLog.user_id == user_id, ActivityLog.category == "ai"),
        "activity": _activity_rows(db, ActivityLog.user_id == user_id, limit=50),
    }


# ------------------------------------------------------- curriculum CRUD

def _get(db: Session, model, obj_id: int):
    obj = db.get(model, obj_id)
    if not obj:
        raise HTTPException(404, f"{model.__name__} not found.")
    return obj


def _clean_levels(levels: list[str]) -> list[str]:
    return [lvl.strip() for lvl in levels if lvl.strip()]


@router.post("/tiers", response_model=TierOut, status_code=201)
def create_tier(body: TierIn, db: Session = Depends(get_db)):
    if db.scalar(select(Tier).where(Tier.key == body.key)):
        raise HTTPException(409, "A level with that key already exists.")
    tier = Tier(key=body.key, name=body.name, description=body.description,
                levels=_clean_levels(body.levels), sort=_count(db, Tier) + 1)
    db.add(tier)
    db.commit()
    return tier


@router.put("/tiers/{tier_id}", response_model=TierOut)
def update_tier(tier_id: int, body: TierIn, db: Session = Depends(get_db)):
    tier = _get(db, Tier, tier_id)
    # The key links student profiles to a tier, so it is fixed after creation.
    tier.name, tier.description, tier.levels = body.name, body.description, _clean_levels(body.levels)
    db.commit()
    return tier


@router.delete("/tiers/{tier_id}", status_code=204)
def delete_tier(tier_id: int, db: Session = Depends(get_db)):
    db.delete(_get(db, Tier, tier_id))
    db.commit()


@router.post("/groups", response_model=GroupOut, status_code=201)
def create_group(body: GroupIn, db: Session = Depends(get_db)):
    _get(db, Tier, body.tier_id)
    group = Group(**body.model_dump(exclude={"levels"}), levels=_clean_levels(body.levels), sort=50)
    db.add(group)
    db.commit()
    return group


@router.put("/groups/{group_id}", response_model=GroupOut)
def update_group(group_id: int, body: GroupIn, db: Session = Depends(get_db)):
    group = _get(db, Group, group_id)
    _get(db, Tier, body.tier_id)
    for field, value in body.model_dump(exclude={"levels"}).items():
        setattr(group, field, value)
    group.levels = _clean_levels(body.levels)
    db.commit()
    return group


@router.delete("/groups/{group_id}", status_code=204)
def delete_group(group_id: int, db: Session = Depends(get_db)):
    db.delete(_get(db, Group, group_id))
    db.commit()


@router.post("/subjects", response_model=SubjectOut, status_code=201)
def create_subject(body: SubjectIn, db: Session = Depends(get_db)):
    _get(db, Group, body.group_id)
    subject = Subject(**body.model_dump())
    db.add(subject)
    db.commit()
    return subject


@router.put("/subjects/{subject_id}", response_model=SubjectOut)
def update_subject(subject_id: int, body: SubjectIn, db: Session = Depends(get_db)):
    subject = _get(db, Subject, subject_id)
    _get(db, Group, body.group_id)
    for field, value in body.model_dump().items():
        setattr(subject, field, value)
    db.commit()
    return subject


@router.delete("/subjects/{subject_id}", status_code=204)
def delete_subject(subject_id: int, db: Session = Depends(get_db)):
    db.delete(_get(db, Subject, subject_id))
    db.commit()


# ---------------------------------------------------------- library CRUD

@router.get("/books/{book_id}", response_model=BookDetail)
def get_book(book_id: int, db: Session = Depends(get_db)):
    return _get(db, LibraryBook, book_id)


@router.post("/books", response_model=BookDetail, status_code=201)
def create_book(body: BookIn, db: Session = Depends(get_db)):
    book = LibraryBook(**body.model_dump())
    db.add(book)
    db.commit()
    return book


@router.put("/books/{book_id}", response_model=BookDetail)
def update_book(book_id: int, body: BookIn, db: Session = Depends(get_db)):
    book = _get(db, LibraryBook, book_id)
    for field, value in body.model_dump().items():
        setattr(book, field, value)
    db.commit()
    return book


@router.delete("/books/{book_id}", status_code=204)
def delete_book(book_id: int, db: Session = Depends(get_db)):
    db.delete(_get(db, LibraryBook, book_id))
    db.commit()
