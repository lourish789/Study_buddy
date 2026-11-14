from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from .. import prompts
from ..database import get_db
from ..deps import ai_text, get_current_user, log_activity
from ..models import LibraryBook, User
from ..schemas import BookDetail, BookOut, GenerateGuideIn

router = APIRouter(prefix="/library", tags=["library"])

TIER_BY_STAGE = {"primary": "primary", "jss": "secondary", "sss": "secondary", "tertiary": "tertiary"}


@router.get("", response_model=list[BookOut])
def search_books(q: str = "", tier: str = "", kind: str = "", subject: str = "",
                 db: Session = Depends(get_db)):
    query = select(LibraryBook)
    for word in q.split()[:6]:
        like = f"%{word}%"
        query = query.where(or_(
            LibraryBook.title.ilike(like), LibraryBook.author.ilike(like),
            LibraryBook.subject.ilike(like), LibraryBook.description.ilike(like),
            LibraryBook.level.ilike(like),
        ))
    if tier:
        query = query.where(LibraryBook.tier == tier)
    if kind:
        query = query.where(LibraryBook.kind == kind)
    if subject:
        query = query.where(LibraryBook.subject.ilike(f"%{subject}%"))
    return db.scalars(query.order_by(LibraryBook.is_ai_generated, LibraryBook.title).limit(200)).all()


def _get_book(db: Session, book_id: int) -> LibraryBook:
    book = db.get(LibraryBook, book_id)
    if not book:
        raise HTTPException(404, "Book not found.")
    return book


@router.get("/{book_id}", response_model=BookDetail)
def get_book(book_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    book = _get_book(db, book_id)
    log_activity(db, user.id, "library", "book_opened", book.title)
    db.commit()
    return book


async def _write_guide(db: Session, user: User, mode: str, title: str, author: str,
                       subject: str, level: str) -> str:
    return await ai_text(
        db, user, mode,
        [{"role": "system", "content": prompts.system_prompt(user)},
         {"role": "user", "content": prompts.guide_prompt(mode, title, author, subject, level)}],
        detail=title, max_tokens=4096, temperature=0.4,
    )


@router.post("/generate", response_model=BookDetail, status_code=201)
async def generate_guide(body: GenerateGuideIn, user: User = Depends(get_current_user),
                         db: Session = Depends(get_db)):
    """Creates a new AI study guide or book summary and files it in the library."""
    p = user.profile
    level = body.level or p.class_level
    content = await _write_guide(db, user, body.mode, body.title, body.author, body.subject, level)
    is_summary = body.mode == "book_summary"
    book = LibraryBook(
        title=f"{body.title.strip()}: {'Book Summary' if is_summary else 'Study Guide'}",
        author="Study Buddy AI", kind="study_guide", tier=TIER_BY_STAGE[prompts.stage_of(user)],
        level=level, subject=body.subject,
        description=(f"AI-generated summary of “{body.title.strip()}”" + (f" by {body.author}" if body.author else "")
                     if is_summary else f"AI-generated study guide on {body.title.strip()}") + ".",
        content=content, is_ai_generated=True, created_by=user.id,
    )
    db.add(book)
    db.commit()
    return book


@router.post("/{book_id}/guide", response_model=BookDetail)
async def generate_companion(book_id: int, user: User = Depends(get_current_user),
                             db: Session = Depends(get_db)):
    """Writes an AI study companion for an existing catalogue entry and stores it as its reader content."""
    book = _get_book(db, book_id)
    mode = "study_guide" if book.kind == "past_questions" else "book_summary"
    book.content = await _write_guide(db, user, mode, book.title, book.author, book.subject, book.level)
    db.commit()
    return book
