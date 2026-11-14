from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from .. import prompts
from ..database import get_db
from ..deps import ai_json, get_current_user, log_activity
from ..models import GeneratedContent, Group, Profile, Subject, Tier, User
from ..schemas import Lesson, LessonRequest, SuggestedCourses, TierOut, TopicList, TopicsRequest

router = APIRouter(tags=["curriculum"])


def subject_dict(s: Subject) -> dict:
    return {
        "id": s.id, "name": s.name, "code": s.code, "level": s.level, "semester": s.semester,
        "description": s.description, "group_id": s.group_id, "group_name": s.group.name,
        "group_kind": s.group.kind, "tier_key": s.group.tier.key,
    }


@router.get("/curriculum", response_model=list[TierOut])
def curriculum_tree(db: Session = Depends(get_db)):
    """Full tree: tiers -> groups (stages, tracks, departments) -> subjects/courses."""
    return db.scalars(
        select(Tier).order_by(Tier.sort, Tier.id)
        .options(selectinload(Tier.groups).selectinload(Group.subjects))
    ).all()


def _recommended(db: Session, p: Profile) -> tuple[list[Subject], Optional[Group]]:
    """Subjects matching the student's profile, plus their department group if tertiary."""
    tier = db.scalar(select(Tier).where(Tier.key == p.tier)) if p.tier else None
    if not tier:
        return [], None
    if tier.key == "primary":
        return [s for g in tier.groups for s in g.subjects], None
    if tier.key == "secondary":
        if p.class_level.upper().startswith("JSS"):
            groups = [g for g in tier.groups if g.kind == "stage"]
        else:
            groups = [g for g in tier.groups
                      if g.kind == "core" or (g.kind == "track" and g.name.lower() == p.track.lower())]
            groups.sort(key=lambda g: g.kind != "track")  # track subjects first
        return [s for g in groups for s in g.subjects], None

    dept = next((g for g in tier.groups
                 if g.kind == "department" and g.name.lower() == p.department.strip().lower()), None)
    courses = list(dept.subjects) if dept else []
    at_level = [s for s in courses if s.level == p.class_level]
    if at_level:
        courses = at_level
    courses += [s for g in tier.groups if g.kind == "core" for s in g.subjects
                if not p.class_level or s.level == p.class_level]
    courses.sort(key=lambda s: (bool(p.semester) and s.semester != p.semester))
    return courses, dept


@router.get("/curriculum/recommended")
def recommended(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    p = user.profile
    subjects, dept = _recommended(db, p)
    has_level_courses = bool(dept) and any(s.level == p.class_level for s in dept.subjects)
    return {
        "subjects": [subject_dict(s) for s in subjects],
        # Tertiary students whose department/level isn't seeded can ask the AI to build their course list.
        "can_suggest": p.tier == "tertiary" and bool(p.department) and not has_level_courses,
    }


@router.post("/curriculum/suggest")
async def suggest_courses(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """AI-builds the course list for a tertiary student's department and level, then saves it."""
    p = user.profile
    if p.tier != "tertiary" or not p.department or not p.class_level:
        raise HTTPException(400, "Add your department and level to your profile first.")
    result = await ai_json(
        db, user, "suggest_courses",
        [{"role": "system", "content": prompts.system_prompt(user)},
         {"role": "user", "content": prompts.courses_prompt(
             p.department, p.faculty, p.class_level, p.institution_type, p.semester)}],
        SuggestedCourses, detail=f"{p.department} {p.class_level}", max_tokens=2048,
    )
    tier = db.scalar(select(Tier).where(Tier.key == "tertiary"))
    group = db.scalar(select(Group).where(
        Group.tier_id == tier.id, Group.kind == "department",
        func.lower(Group.name) == p.department.strip().lower()))
    if not group:
        group = Group(tier_id=tier.id, name=p.department.strip(), kind="department",
                      faculty=p.faculty, levels=[], sort=100)
        db.add(group)
        db.flush()
    existing = {(s.name.lower(), s.level) for s in group.subjects}
    for course in result.courses:
        if (course.name.lower(), p.class_level) in existing:
            continue
        semester = course.semester.title() if course.semester.title() in ("First", "Second") else ""
        group.subjects.append(Subject(name=course.name[:160], code=course.code[:20], level=p.class_level,
                                      semester=semester, description=course.description))
    if p.class_level not in group.levels:
        group.levels = [*group.levels, p.class_level]
    db.commit()
    subjects, _ = _recommended(db, p)
    return {"subjects": [subject_dict(s) for s in subjects], "can_suggest": False}


def _get_subject(db: Session, subject_id: int) -> Subject:
    subject = db.get(Subject, subject_id)
    if not subject:
        raise HTTPException(404, "Subject not found.")
    return subject


def _resolve_level(subject: Subject, requested: Optional[str], user: User) -> str:
    if subject.level:  # tertiary courses are tied to one level
        return subject.level
    levels = subject.group.levels or []
    for candidate in (requested, user.profile.class_level):
        if candidate and candidate in levels:
            return candidate
    return levels[0] if levels else (requested or "")


@router.get("/subjects/{subject_id}")
def get_subject(subject_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    subject = _get_subject(db, subject_id)
    return {
        **subject_dict(subject),
        "levels": [subject.level] if subject.level else subject.group.levels,
        "default_level": _resolve_level(subject, None, user),
    }


def _cached(db: Session, kind: str, subject_id: int, level: str, key: str, variant: str):
    return db.scalar(select(GeneratedContent).where(
        GeneratedContent.kind == kind, GeneratedContent.subject_id == subject_id,
        GeneratedContent.level == level, GeneratedContent.key == key,
        GeneratedContent.variant == variant,
    ).order_by(GeneratedContent.id.desc()))


def _store(db: Session, row, **fields) -> None:
    if row:
        row.content = fields["content"]
    else:
        db.add(GeneratedContent(**fields))


@router.post("/subjects/{subject_id}/topics")
async def subject_topics(subject_id: int, body: TopicsRequest,
                         user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    subject = _get_subject(db, subject_id)
    level = _resolve_level(subject, body.level, user)
    row = _cached(db, "topics", subject.id, level, "", "")
    if row and not body.refresh:
        return {"level": level, "topics": row.content["topics"], "cached": True}

    result = await ai_json(
        db, user, "topics",
        [{"role": "system", "content": prompts.system_prompt(user)},
         {"role": "user", "content": prompts.topics_prompt(
             subject.name, subject.code, level, subject.group.name, subject.description)}],
        TopicList, detail=f"{subject.name} ({level})", max_tokens=1500,
    )
    content = result.model_dump()
    _store(db, row, kind="topics", subject_id=subject.id, level=level, key="", variant="", content=content)
    db.commit()
    return {"level": level, "topics": content["topics"], "cached": False}


@router.post("/subjects/{subject_id}/lesson")
async def subject_lesson(subject_id: int, body: LessonRequest,
                         user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    subject = _get_subject(db, subject_id)
    level = _resolve_level(subject, body.level, user)
    topic = body.topic.strip()
    # Lessons are tailored to study style, so the cache is keyed on it too.
    variant = "|".join(sorted(user.profile.study_styles or []))[:200]
    row = _cached(db, "lesson", subject.id, level, topic.lower(), variant)
    detail = f"{subject.name}: {topic}"

    if row and not body.refresh:
        log_activity(db, user.id, "study", "lesson_view", detail)
        db.commit()
        return {"level": level, "lesson": row.content, "cached": True}

    result = await ai_json(
        db, user, "lesson",
        [{"role": "system", "content": prompts.system_prompt(user)},
         {"role": "user", "content": prompts.lesson_prompt(
             topic, subject.name, subject.code, level, subject.group.name)}],
        Lesson, detail=detail, max_tokens=4096,
    )
    content = result.model_dump()
    _store(db, row, kind="lesson", subject_id=subject.id, level=level, key=topic.lower(),
           variant=variant, content=content)
    log_activity(db, user.id, "study", "lesson_view", detail)
    db.commit()
    return {"level": level, "lesson": content, "cached": False}
