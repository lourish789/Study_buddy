import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import groq_service
from .config import settings
from .database import Base, SessionLocal, engine
from .groq_service import AIError
from .routers import admin, auth, chat, curriculum, library, notes
from .seed import seed

logging.basicConfig(level=logging.INFO)


@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(engine)
    with SessionLocal() as db:
        seed(db)
    if not groq_service.is_configured():
        logging.getLogger("studybuddy").warning(
            "GROQ_API_KEY is not set: AI features will return a friendly 503 until it is added to backend/.env"
        )
    yield


app = FastAPI(title="Study Buddy API", version="1.0.0", lifespan=lifespan,
              description="AI-powered study companion for Nigerian students.")

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(AIError)
async def ai_error_handler(_: Request, exc: AIError):
    return JSONResponse(status_code=exc.status, content={"detail": exc.message, "code": exc.code})


@app.get("/api/health", tags=["system"])
def health():
    return {"status": "ok", "ai_configured": groq_service.is_configured(), "model": settings.GROQ_MODEL}


for module in (auth, curriculum, library, notes, chat, admin):
    app.include_router(module.router, prefix="/api")


# When the frontend has been built (npm run build), serve it from the same process.
if settings.FRONTEND_DIST.is_dir():
    app.mount("/assets", StaticFiles(directory=settings.FRONTEND_DIST / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        if path.startswith("api/"):
            raise HTTPException(404, "Not found.")
        file = (settings.FRONTEND_DIST / path).resolve()
        if path and file.is_file() and settings.FRONTEND_DIST.resolve() in file.parents:
            return FileResponse(file)
        return FileResponse(settings.FRONTEND_DIST / "index.html")
