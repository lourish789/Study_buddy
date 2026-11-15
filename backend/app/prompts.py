"""Prompt builders. Every AI call starts from the student's profile so depth matches their level."""

from .models import User

BASE = (
    "You are Study Buddy, a patient and encouraging AI tutor for Nigerian students. "
    "Follow the Nigerian curriculum: the NERDC Basic Education Curriculum for Primary and JSS, "
    "the WAEC/NECO SSCE and JAMB UTME syllabi for SSS, and NUC/NBTE/NCCE standards for tertiary courses. "
    "Use Nigerian contexts in examples (naira, markets, local foods, towns and cities, NEPA/light, "
    "transport, farming, Nigerian history and public life). Use British/Nigerian English spelling. "
    "Write mathematics in plain text with Unicode symbols (x², √, ×, ÷, ≤, π) and never LaTeX. "
    "Never use emojis or emoticons. "
    "Be accurate; if you are unsure of a fact, say so rather than guessing. "
    "Only help with learning and study-related requests."
)

TIER_GUIDANCE = {
    "primary": (
        "The student is a child in primary school. Use very simple words, short sentences, a warm "
        "friendly tone, and familiar everyday examples. Avoid jargon; explain any new word."
    ),
    "jss": (
        "The student is in Junior Secondary School preparing for BECE. Explain clearly with simple "
        "definitions and worked examples, building on primary-school knowledge."
    ),
    "sss": (
        "The student is in Senior Secondary School. Teach to WAEC/NECO SSCE and JAMB UTME standard, "
        "use correct terminology, show full working, and point out commonly examined areas."
    ),
    "tertiary": (
        "The student is in a Nigerian tertiary institution. Teach at undergraduate depth with precise "
        "terminology, derivations or frameworks where relevant, and practical applications."
    ),
}

STYLE_GUIDANCE = {
    "Simple explanations": "Prefer plain-language explanations and analogies before formal definitions.",
    "Step-by-step examples": "Include fully worked, numbered step-by-step examples.",
    "Practice quizzes": "Include practice questions and check understanding often.",
    "Summaries & key points": "Lead with concise key points and end with a short recap.",
    "Real-life examples": "Tie each idea to a real-life Nigerian situation.",
}


def stage_of(user: User) -> str:
    p = user.profile
    if not p or not p.tier:
        return "sss"
    if p.tier == "secondary":
        return "jss" if p.class_level.upper().startswith("JSS") else "sss"
    return p.tier


def profile_context(user: User) -> str:
    p = user.profile
    lines = [f"- Name: {user.full_name or user.username}"]
    if p and p.tier == "primary":
        lines.append(f"- Level: Primary school, {p.class_level or 'Basic class not stated'}")
    elif p and p.tier == "secondary":
        level = f"- Level: Secondary school, {p.class_level or 'class not stated'}"
        if p.track and not p.class_level.upper().startswith("JSS"):
            level += f", {p.track} track"
        lines.append(level)
    elif p and p.tier == "tertiary":
        where = p.institution or p.institution_type or "tertiary institution"
        lines.append(f"- Level: {p.class_level or 'level not stated'} at {where} ({p.institution_type or 'tertiary'})")
        if p.department:
            lines.append(f"- Course of study: {p.department}" + (f", {p.faculty}" if p.faculty else ""))
        if p.semester:
            lines.append(f"- Current semester: {p.semester}")
    else:
        lines.append("- Level: not stated yet")
    if p and p.goals:
        lines.append(f"- Learning goals: {', '.join(p.goals)}")
    if p and p.study_styles:
        lines.append(f"- Preferred study style: {', '.join(p.study_styles)}")
    return "\n".join(lines)


def system_prompt(user: User, extra: str = "") -> str:
    p = user.profile
    styles = [STYLE_GUIDANCE[s] for s in (p.study_styles if p else []) if s in STYLE_GUIDANCE]
    parts = [
        BASE,
        "STUDENT PROFILE\n" + profile_context(user),
        TIER_GUIDANCE[stage_of(user)],
        " ".join(styles),
        extra,
    ]
    return "\n\n".join(part for part in parts if part)


def _subject_label(name: str, code: str, level: str, group: str) -> str:
    label = f"{code} {name}".strip()
    return f"{label} ({level}, {group})" if level else f"{label} ({group})"


def topics_prompt(name: str, code: str, level: str, group: str, description: str) -> str:
    return (
        f"List the main syllabus topics for {_subject_label(name, code, level, group)} in Nigeria, "
        "in the order they are normally taught.\n"
        + (f"Course description: {description}\n" if description else "")
        + "Give 10 to 14 topics. Each needs a short title and a one-sentence description of what is covered.\n"
        'Return ONLY a JSON object shaped like: {"topics": [{"title": "...", "description": "..."}]}'
    )


def lesson_prompt(topic: str, name: str, code: str, level: str, group: str) -> str:
    return (
        f'Write a complete lesson note on the topic "{topic}" for {_subject_label(name, code, level, group)}.\n'
        "Return ONLY a JSON object with exactly these keys:\n"
        "{\n"
        '  "title": "lesson title",\n'
        '  "overview": "2-3 sentence introduction",\n'
        '  "objectives": ["3-5 things the student will be able to do"],\n'
        '  "sections": [{"heading": "...", "content": "Markdown: explanation paragraphs, lists, '
        'worked steps or a small table"}],\n'
        '  "key_concepts": [{"term": "...", "definition": "..."}],\n'
        '  "nigerian_examples": [{"title": "...", "explanation": "an example set in everyday Nigerian life"}],\n'
        '  "quiz": [{"question": "...", "options": ["A", "B", "C", "D"], "answer_index": 0, '
        '"explanation": "why the answer is correct"}],\n'
        '  "summary": "short recap",\n'
        '  "exam_tips": ["2-4 practical tips"]\n'
        "}\n"
        "Requirements: 3-5 sections that teach the topic thoroughly; 4-6 key concepts; 2-3 Nigerian examples; "
        "exactly 5 quiz questions with 4 options each, where answer_index is the zero-based position of the "
        "correct option and the correct position varies between questions. Option text must not include "
        "letter prefixes."
    )


def courses_prompt(department: str, faculty: str, level: str, institution_type: str, semester: str) -> str:
    return (
        f"List the courses a {level} student of {department}"
        + (f" ({faculty})" if faculty else "")
        + f" typically takes in a Nigerian {institution_type or 'university'}"
        + (f", prioritising the {semester} semester" if semester else "")
        + ". Follow the NUC CCMAS / NBTE / NCCE minimum standards as applicable. "
        "Give 8 to 12 courses with a typical course code, the course title, the semester "
        '("First" or "Second") and a one-sentence description.\n'
        'Return ONLY a JSON object shaped like: {"courses": [{"code": "ABC 101", "name": "...", '
        '"semester": "First", "description": "..."}]}'
    )


def guide_prompt(mode: str, title: str, author: str, subject: str, level: str) -> str:
    about = f'"{title}"' + (f" by {author}" if author else "")
    context = ", ".join(x for x in [subject, level] if x)
    if mode == "book_summary":
        return (
            f"Write a study summary of the book {about}" + (f" ({context})" if context else "") + ".\n"
            "Use Markdown with these sections: Overview; Chapter-by-chapter or section-by-section summary; "
            "Key themes or key ideas; Important terms or characters; Likely exam questions (5-8) with brief "
            "answer pointers; Study tips.\n"
            "If you do not know this exact book well, say so in one line at the top and instead write a "
            "study guide to the subject matter a book with this title covers at this level. "
            "Never invent quotations, page numbers or plot details."
        )
    return (
        f"Write a thorough study guide on {about}" + (f" for {context}" if context else "") + ".\n"
        "Use Markdown with these sections: Introduction; Core concepts explained (with sub-headings); "
        "Worked examples set in Nigerian contexts; Common mistakes to avoid; Quick revision checklist; "
        "Practice questions (8, mixed objective and theory) followed by an answer key."
    )


NOTE_ACTIONS = {
    "summarize": (
        "Summarise the student's note below into clear revision points in Markdown: a one-line gist, "
        "then bullet key points, then any formulas/definitions worth memorising. Do not add facts that "
        "are not supported by the note, but do flag anything in the note that is incorrect."
    ),
    "quiz": (
        "Write exactly 5 quiz questions that test understanding of the student's note below. Mix "
        "multiple-choice (4 options) and short-answer questions. Use Markdown. After the questions add a "
        "'### Answers' section with the correct answer and a one-line explanation for each."
    ),
    "explain": (
        "Explain the highlighted concept below clearly for this student: a plain-language explanation, "
        "a step-by-step breakdown where useful, and one example from everyday Nigerian life. Use Markdown. "
        "The rest of the note is given only as context."
    ),
}


def note_prompt(action: str, content: str, selection: str, subject: str) -> str:
    head = NOTE_ACTIONS[action] + (f"\nSubject: {subject}" if subject else "")
    if action == "explain":
        return f"{head}\n\nHIGHLIGHTED CONCEPT:\n{selection}\n\nNOTE (context):\n{content[:6000]}"
    return f"{head}\n\nNOTE:\n{content[:12000]}"
