from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from .. import prompts
from ..database import get_db
from ..deps import ai_text, get_current_user, log_activity
from ..models import JotterNote, User, utcnow
from ..schemas import NoteAIIn, NoteIn, NoteOut

router = APIRouter(prefix="/notes", tags=["jotter"])


def _get_note(db: Session, user: User, note_id: int) -> JotterNote:
    note = db.get(JotterNote, note_id)
    if not note or note.user_id != user.id:
        raise HTTPException(404, "Note not found.")
    return note


@router.get("", response_model=list[NoteOut])
def list_notes(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    return db.scalars(
        select(JotterNote).where(JotterNote.user_id == user.id).order_by(JotterNote.updated_at.desc())
    ).all()


@router.post("", response_model=NoteOut, status_code=201)
def create_note(body: NoteIn, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    note = JotterNote(user_id=user.id, title=(body.title or "").strip() or "Untitled note",
                      subject=(body.subject or "").strip(), content=body.content or "")
    db.add(note)
    log_activity(db, user.id, "notes", "note_created", note.title)
    db.commit()
    return note


@router.put("/{note_id}", response_model=NoteOut)
def update_note(note_id: int, body: NoteIn, user: User = Depends(get_current_user),
                db: Session = Depends(get_db)):
    note = _get_note(db, user, note_id)
    if body.title is not None:
        note.title = body.title.strip() or "Untitled note"
    if body.subject is not None:
        note.subject = body.subject.strip()
    if body.content is not None:
        note.content = body.content
    note.updated_at = utcnow()
    db.commit()
    return note


@router.delete("/{note_id}", status_code=204)
def delete_note(note_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    note = _get_note(db, user, note_id)
    log_activity(db, user.id, "notes", "note_deleted", note.title)
    db.delete(note)
    db.commit()


@router.post("/ai")
async def note_ai(body: NoteAIIn, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """Jotter helpers: summarise a note, quiz from a note, or explain a highlighted concept."""
    if body.action == "explain" and not body.selection.strip():
        raise HTTPException(400, "Highlight the text you want explained first.")
    if body.action != "explain" and len(body.content.strip()) < 20:
        raise HTTPException(400, "Write a little more in your note first.")
    result = await ai_text(
        db, user, f"note_{body.action}",
        [{"role": "system", "content": prompts.system_prompt(user)},
         {"role": "user", "content": prompts.note_prompt(
             body.action, body.content, body.selection, body.subject)}],
        detail=body.subject, max_tokens=1800, temperature=0.4,
    )
    db.commit()
    return {"action": body.action, "result": result}
