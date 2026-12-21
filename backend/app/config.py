import os
from pathlib import Path

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = BACKEND_DIR.parent

load_dotenv(BACKEND_DIR / ".env")
load_dotenv(ROOT_DIR / ".env")


def _database_url() -> str:
    url = os.getenv("DATABASE_URL", "").strip()
    if not url:
        return f"sqlite:///{(BACKEND_DIR / 'studybuddy.db').as_posix()}"
    # Hosts such as Render hand out postgres:// URLs, which SQLAlchemy rejects.
    # Bare postgresql:// would also pick the psycopg2 driver, which isn't
    # installed; point both at psycopg 3 (in requirements.txt).
    for prefix in ("postgres://", "postgresql://"):
        if url.startswith(prefix):
            return "postgresql+psycopg://" + url[len(prefix):]
    return url


class Settings:
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "").strip()
    # llama-3.3-70b-versatile was shut down by Groq on 2026-08-16;
    # openai/gpt-oss-120b is Groq's recommended replacement.
    GROQ_MODEL: str = os.getenv("GROQ_MODEL", "").strip() or "openai/gpt-oss-120b"
    # gpt-oss models reason before answering; "low" keeps reasoning from eating
    # the max_tokens budget of long lesson notes. Ignored for other models.
    GROQ_REASONING_EFFORT: str = os.getenv("GROQ_REASONING_EFFORT", "").strip() or "low"
    GOOGLE_CLIENT_ID: str = os.getenv("GOOGLE_CLIENT_ID", "").strip()
    DATABASE_URL: str = _database_url()
    CORS_ORIGINS: list[str] = [
        o.strip()
        for o in os.getenv(
            "CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
        ).split(",")
        if o.strip()
    ]
    FRONTEND_DIST: Path = ROOT_DIR / "frontend" / "dist"


settings = Settings()
