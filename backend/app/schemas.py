from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class ORM(BaseModel):
    model_config = ConfigDict(from_attributes=True)


# ----------------------------------------------------------- auth / user

class RegisterIn(BaseModel):
    username: str = Field(min_length=3, max_length=60, pattern=r"^[A-Za-z0-9_.-]+$")
    email: str = Field(min_length=5, max_length=200, pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
    password: str = Field(min_length=6, max_length=200)
    full_name: str = Field(default="", max_length=120)


class LoginIn(BaseModel):
    identifier: str = Field(min_length=1, max_length=200)  # username or email
    password: str = Field(min_length=1, max_length=200)


class GoogleLoginIn(BaseModel):
    credential: str = Field(min_length=20, max_length=4096)  # Google Identity Services ID token


class ProfileOut(ORM):
    tier: Optional[str] = None
    class_level: str = ""
    track: str = ""
    institution_type: str = ""
    institution: str = ""
    faculty: str = ""
    department: str = ""
    semester: str = ""
    goals: list[str] = []
    study_styles: list[str] = []
    onboarded: bool = False


class ProfileIn(BaseModel):
    full_name: Optional[str] = Field(default=None, max_length=120)
    tier: Optional[Literal["primary", "secondary", "tertiary"]] = None
    class_level: Optional[str] = Field(default=None, max_length=30)
    track: Optional[str] = Field(default=None, max_length=40)
    institution_type: Optional[str] = Field(default=None, max_length=40)
    institution: Optional[str] = Field(default=None, max_length=160)
    faculty: Optional[str] = Field(default=None, max_length=120)
    department: Optional[str] = Field(default=None, max_length=120)
    semester: Optional[str] = Field(default=None, max_length=20)
    goals: Optional[list[str]] = None
    study_styles: Optional[list[str]] = None
    onboarded: Optional[bool] = None


class UserOut(ORM):
    id: int
    username: str
    email: str
    full_name: str
    created_at: datetime
    last_active: datetime
    profile: Optional[ProfileOut] = None


class AuthOut(BaseModel):
    token: str
    user: UserOut


# ------------------------------------------------------------ curriculum

class SubjectOut(ORM):
    id: int
    group_id: int
    name: str
    code: str = ""
    level: str = ""
    semester: str = ""
    description: str = ""


class GroupOut(ORM):
    id: int
    tier_id: int
    name: str
    kind: str
    faculty: str = ""
    levels: list[str] = []
    subjects: list[SubjectOut] = []


class TierOut(ORM):
    id: int
    key: str
    name: str
    description: str = ""
    levels: list[str] = []
    groups: list[GroupOut] = []


class TierIn(BaseModel):
    key: str = Field(min_length=2, max_length=30, pattern=r"^[a-z0-9_-]+$")
    name: str = Field(min_length=2, max_length=80)
    description: str = ""
    levels: list[str] = []


class GroupIn(BaseModel):
    tier_id: int
    name: str = Field(min_length=1, max_length=120)
    kind: Literal["stage", "core", "track", "department"] = "stage"
    faculty: str = ""
    levels: list[str] = []


class SubjectIn(BaseModel):
    group_id: int
    name: str = Field(min_length=1, max_length=160)
    code: str = ""
    level: str = ""
    semester: str = ""
    description: str = ""


class TopicsRequest(BaseModel):
    level: Optional[str] = None
    refresh: bool = False


class LessonRequest(BaseModel):
    topic: str = Field(min_length=2, max_length=200)
    level: Optional[str] = None
    refresh: bool = False


# --- shapes we require from the model; lenient so small deviations don't fail a lesson

class Topic(BaseModel):
    title: str
    description: str = ""


class TopicList(BaseModel):
    topics: list[Topic] = Field(min_length=1)


class LessonSection(BaseModel):
    heading: str = ""
    content: str = ""


class KeyConcept(BaseModel):
    term: str
    definition: str = ""


class LessonExample(BaseModel):
    title: str = ""
    explanation: str = ""


class QuizQuestion(BaseModel):
    question: str
    options: list[str] = Field(min_length=2)
    answer_index: int = 0
    explanation: str = ""

    @field_validator("options", mode="before")
    @classmethod
    def _stringify(cls, v):
        return [str(o) for o in v] if isinstance(v, list) else v

    @model_validator(mode="after")
    def _clamp(self):
        if not 0 <= self.answer_index < len(self.options):
            self.answer_index = 0
        return self


class Lesson(BaseModel):
    title: str
    overview: str = ""
    objectives: list[str] = []
    sections: list[LessonSection] = Field(min_length=1)
    key_concepts: list[KeyConcept] = []
    nigerian_examples: list[LessonExample] = []
    quiz: list[QuizQuestion] = []
    summary: str = ""
    exam_tips: list[str] = []


class SuggestedCourse(BaseModel):
    code: str = ""
    name: str
    semester: str = ""
    description: str = ""


class SuggestedCourses(BaseModel):
    courses: list[SuggestedCourse] = Field(min_length=1)


# --------------------------------------------------------------- library

class BookOut(ORM):
    id: int
    title: str
    author: str = ""
    kind: str
    tier: str = ""
    level: str = ""
    subject: str = ""
    description: str = ""
    is_ai_generated: bool = False
    has_content: bool = False
    created_at: datetime


class BookDetail(BookOut):
    content: str = ""


class BookIn(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    author: str = ""
    kind: Literal["textbook", "past_questions", "study_guide", "literature"] = "textbook"
    tier: str = ""
    level: str = ""
    subject: str = ""
    description: str = ""
    content: str = ""


class GenerateGuideIn(BaseModel):
    title: str = Field(min_length=2, max_length=200)  # topic or book title
    mode: Literal["study_guide", "book_summary"] = "study_guide"
    subject: str = Field(default="", max_length=120)
    level: str = Field(default="", max_length=60)
    author: str = Field(default="", max_length=200)


# ---------------------------------------------------------------- jotter

class NoteOut(ORM):
    id: int
    title: str
    subject: str = ""
    content: str = ""
    created_at: datetime
    updated_at: datetime


class NoteIn(BaseModel):
    title: Optional[str] = Field(default=None, max_length=200)
    subject: Optional[str] = Field(default=None, max_length=120)
    content: Optional[str] = Field(default=None, max_length=200_000)


class NoteAIIn(BaseModel):
    action: Literal["summarize", "quiz", "explain"]
    content: str = Field(default="", max_length=200_000)
    selection: str = Field(default="", max_length=8_000)
    subject: str = Field(default="", max_length=120)


# ------------------------------------------------------------------ chat

class MessageOut(ORM):
    id: int
    role: str
    content: str
    created_at: datetime


class ThreadOut(ORM):
    id: int
    title: str
    subject: str = ""
    created_at: datetime
    updated_at: datetime


class ThreadDetail(ThreadOut):
    messages: list[MessageOut] = []


class ThreadIn(BaseModel):
    title: str = Field(default="New chat", max_length=200)
    subject: str = Field(default="", max_length=120)


class MessageIn(BaseModel):
    content: str = Field(min_length=1, max_length=8_000)
