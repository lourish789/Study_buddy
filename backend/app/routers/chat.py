from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from .. import prompts
from ..database import get_db
from ..deps import ai_text, get_current_user
from ..models import ChatMessage, ChatThread, User, utcnow
from ..schemas import MessageIn, MessageOut, ThreadDetail, ThreadIn, ThreadOut

router = APIRouter(prefix="/chat", tags=["chat"])

HISTORY_LIMIT = 20  # messages of context sent with each question

CHAT_RULES = (
    "You are chatting with the student. Answer at their level with clear step-by-step explanations, "
    "using Markdown (short headings, numbered steps, bullet points, tables where helpful). "
    "For calculations show every step. For assignment questions, guide the student to the answer and "
    "explain the reasoning rather than only stating the result. Keep answers focused; offer a quick "
    "follow-up question or practice problem when it would help."
)


def _get_thread(db: Session, user: User, thread_id: int) -> ChatThread:
    thread = db.get(ChatThread, thread_id)
    if not thread or thread.user_id != user.id:
        raise HTTPException(404, "Chat not found.")
    return thread


@router.get("/threads", response_model=list[ThreadOut])
def list_threads(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    return db.scalars(
        select(ChatThread).where(ChatThread.user_id == user.id).order_by(ChatThread.updated_at.desc())
    ).all()


@router.post("/threads", response_model=ThreadOut, status_code=201)
def create_thread(body: ThreadIn, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    thread = ChatThread(user_id=user.id, title=body.title.strip() or "New chat", subject=body.subject.strip())
    db.add(thread)
    db.commit()
    return thread


@router.get("/threads/{thread_id}", response_model=ThreadDetail)
def get_thread(thread_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    return _get_thread(db, user, thread_id)


@router.delete("/threads/{thread_id}", status_code=204)
def delete_thread(thread_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    db.delete(_get_thread(db, user, thread_id))
    db.commit()


@router.post("/threads/{thread_id}/messages")
async def send_message(thread_id: int, body: MessageIn, user: User = Depends(get_current_user),
                       db: Session = Depends(get_db)):
    thread = _get_thread(db, user, thread_id)
    question = body.content.strip()
    focus = (f"This chat thread is about the subject/course: {thread.subject}. Keep answers within it "
             "unless the student clearly changes topic.") if thread.subject else ""
    history = [{"role": m.role, "content": m.content} for m in thread.messages[-HISTORY_LIMIT:]]
    messages = [
        {"role": "system", "content": prompts.system_prompt(user, f"{CHAT_RULES}\n{focus}".strip())},
        *history,
        {"role": "user", "content": question},
    ]
    # Nothing is saved unless the AI answers, so a failed request can simply be retried.
    answer = await ai_text(db, user, "chat", messages, detail=thread.subject or "General",
                           max_tokens=2048, temperature=0.5)

    user_msg = ChatMessage(thread_id=thread.id, role="user", content=question)
    bot_msg = ChatMessage(thread_id=thread.id, role="assistant", content=answer)
    db.add_all([user_msg, bot_msg])
    if not history and thread.title in ("", "New chat"):
        thread.title = question[:60] + ("…" if len(question) > 60 else "")
    thread.updated_at = utcnow()
    db.commit()
    return {
        "thread": ThreadOut.model_validate(thread),
        "user_message": MessageOut.model_validate(user_msg),
        "assistant_message": MessageOut.model_validate(bot_msg),
    }
