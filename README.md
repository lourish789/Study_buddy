# Study Buddy

An AI-powered study companion for Nigerian students in Primary (Basic 1–6), Secondary (JSS 1–3, SSS 1–3) and Tertiary institutions (Universities, Polytechnics, Colleges of Education).

- **Backend:** Python, FastAPI, SQLAlchemy (SQLite by default, PostgreSQL supported)
- **Frontend:** React, Vite, Tailwind CSS, Lucide icons
- **AI:** Groq API (`llama-3.3-70b-versatile` by default)

## Features

| Module | What it does |
| --- | --- |
| Login & onboarding | Username/email + password sign-up, then a 4-step wizard: education level, class/track or institution/faculty/department/level, learning goals, study style. |
| Dashboard | Subjects or courses matched to the student's profile, study stats, recent notes and chats. Tertiary students in an unlisted department can have the AI build their course list. |
| Curriculum explorer | Browse every tier, stage, SSS track and department. Opening a subject generates a syllabus topic list; opening a topic generates a lesson note with key concepts, Nigerian examples and a 5-question self-check quiz. Generated content is cached. |
| E-Library | Searchable catalogue of Nigerian curriculum textbooks, past questions and literature, plus AI-generated study guides and book summaries with an in-app reader. |
| Jotter | Markdown notes organised by subject with autosave, preview, and AI helpers: summarise, generate 5 quiz questions, explain highlighted text. |
| AI chat | Subject-specific threads. The student's profile is injected into every system prompt so answers match their level. |
| Admin view | `/admin`: metrics, curriculum and library management (add/edit/delete), student directory with activity logs. |

## Setup

Requirements: Python 3.10+, Node.js 20+.

### 1. Backend

```bash
cd backend
python -m venv .venv
# Windows:  .venv\Scripts\activate        macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env        # Windows: copy .env.example .env
# then edit .env and set GROQ_API_KEY (free key: https://console.groq.com/keys)

uvicorn app.main:app --reload --port 8000
```

With `uv` instead of pip: `uv venv && uv pip install -r requirements.txt`, then run uvicorn from the venv.

On first start the database is created at `backend/studybuddy.db` and seeded with the curriculum, a starter library and a demo student.

API docs: http://localhost:8000/docs

### 2. Frontend

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173. The dev server proxies `/api` to the backend on port 8000.

### Demo account

`demo` / `demo1234` (an SSS 2 Science student). There is also a one-click button on the login page.

## Configuration

Set in `backend/.env`:

| Variable | Default | Purpose |
| --- | --- | --- |
| `GROQ_API_KEY` | none | Required for all AI features. Without it the app still runs and AI actions show a setup message. |
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | Any Groq chat model. |
| `DATABASE_URL` | SQLite file | e.g. `postgresql+psycopg://user:pass@host/db` (also `pip install "psycopg[binary]"`). |
| `CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Comma-separated allowed origins. |

## Single-process deployment

```bash
cd frontend && npm run build
cd ../backend && uvicorn app.main:app --host 0.0.0.0 --port 8000
```

When `frontend/dist` exists, FastAPI serves the built frontend, so the whole app is available on port 8000.

## Project structure

```
backend/
  app/
    main.py           FastAPI app, startup seeding, static serving
    config.py         Environment settings
    database.py       Engine and session
    models.py         Users, Profiles, Tiers, Groups, Subjects, LibraryBooks, JotterNotes, Chat, ActivityLog
    schemas.py        Pydantic request/response models and AI output shapes
    groq_service.py   Groq client with retries, JSON validation and friendly errors
    prompts.py        Profile-aware prompt builders
    deps.py           Auth session, password hashing, activity logging
    seed.py           Nigerian curriculum, library and demo data
    routers/          auth, curriculum, library, notes, chat, admin
frontend/
  src/
    pages/            Login, Onboarding, Dashboard, Explore, Subject, Library, BookReader, Jotter, Chat, Profile, Admin
    components/       Layout, UI kit, Quiz, SubjectCard, AcademicFields
    lib/              API client, auth context, hooks, constants
```

## Notes and limits

- **Authentication is deliberately simple.** Sessions are bearer tokens stored in the database, and the admin API and `/admin` page are open to anyone. Add role checks before deploying publicly.
- Tertiary course codes follow common NUC CCMAS patterns and differ between institutions. Edit them in the Admin view.
- Library entries are catalogue records, not full book texts. The reader shows admin-supplied content or an AI study companion.
- AI content can be wrong. Students should check key facts against their textbooks.
- The files in the repository root (`app.py`, `main.py`, `index*.html`, `render.yaml`, `vercel.json`) belong to an earlier Flask prototype and are not used by this app.
