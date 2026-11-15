// In-browser stand-in for the FastAPI backend, used only by the preview build (vite --mode demo).
// It mirrors the real endpoints closely enough for every screen to work. All state lives in
// memory and resets when the page reloads. Students and activity are sample data.
import data from './data.json'
import { chatReply, coursesFor, guideFor, lessonFor, noteAi, topicsFor } from './content'

export const DEMO = true

const clone = (x) => (x === undefined ? undefined : JSON.parse(JSON.stringify(x)))
const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms))
const iso = (msAgo = 0) => new Date(Date.now() - msAgo).toISOString().slice(0, -1) // naive UTC like the API
const DAY = 86400000
const HOUR = 3600000

class HttpError {
  constructor(status, detail, code) {
    Object.assign(this, { status, detail, code })
  }
}
const fail = (status, detail, code) => {
  throw new HttpError(status, detail, code)
}

/* ----------------------------------------------------------------- state */

let seq = 5000
const nextId = () => ++seq

const db = {
  tiers: clone(data.curriculum),
  books: data.library.map((b) => ({ ...b, content: '' })),
  users: [],
  sessions: {},
  notes: [],
  threads: [],
  activity: [],
  cache: {},
}

const emptyProfile = () => ({
  tier: null, class_level: '', track: '', institution_type: '', institution: '', faculty: '',
  department: '', semester: '', goals: [], study_styles: [], onboarded: false,
})

function addUser({ id, username, full_name, email, daysAgo = 30, profile = {}, password = 'demo1234' }) {
  const user = {
    id, username, full_name, email, password,
    created_at: iso(daysAgo * DAY), last_active: iso(Math.random() * 3 * DAY),
    profile: { ...emptyProfile(), ...profile },
  }
  db.users.push(user)
  return user
}

function log(userId, category, action, detail = '', msAgo = 0) {
  db.activity.push({ id: nextId(), user_id: userId, category, action, detail, created_at: iso(msAgo) })
}

// Sample people for the preview: one demo student plus a handful of example students for the Admin view.
const demo = addUser({
  id: 1, username: 'demo', full_name: 'Demo Student', email: 'demo@studybuddy.ng', daysAgo: 21,
  profile: { tier: 'secondary', class_level: 'SSS 2', track: 'Science', goals: ['WAEC / NECO prep', 'JAMB UTME prep'], study_styles: ['Step-by-step examples', 'Practice quizzes'], onboarded: true },
})
demo.last_active = iso(0)
const samples = [
  { username: 'amina.b', full_name: 'Amina Bello', profile: { tier: 'primary', class_level: 'Basic 5', goals: ['Common Entrance prep'], study_styles: ['Simple explanations'] } },
  { username: 'tobi_a', full_name: 'Tobi Adeyemi', profile: { tier: 'secondary', class_level: 'JSS 3', goals: ['BECE (Junior WAEC) prep'], study_styles: ['Practice quizzes'] } },
  { username: 'chiamaka', full_name: 'Chiamaka Eze', profile: { tier: 'secondary', class_level: 'SSS 3', track: 'Commercial', goals: ['WAEC / NECO prep', 'JAMB UTME prep'], study_styles: ['Summaries & key points'] } },
  { username: 'ibrahim.m', full_name: 'Ibrahim Musa', profile: { tier: 'tertiary', class_level: '300L', institution_type: 'University', institution: 'Ahmadu Bello University', faculty: 'Faculty of Engineering', department: 'Electrical and Electronic Engineering', semester: 'First', goals: ['Semester exam prep'], study_styles: ['Step-by-step examples'] } },
  { username: 'ngozi.o', full_name: 'Ngozi Okafor', profile: { tier: 'tertiary', class_level: '200L', institution_type: 'University', institution: 'University of Nigeria, Nsukka', faculty: 'Faculty of Law', department: 'Law', semester: 'Second', goals: ['Assignment help'], study_styles: ['Real-life examples'] } },
  { username: 'emeka_n', full_name: 'Emeka Nwosu', profile: {} },
]
samples.forEach((s, i) =>
  addUser({ id: i + 2, email: `${s.username}@example.com`, daysAgo: 18 - i * 2, ...s, profile: { ...s.profile, onboarded: Boolean(s.profile.tier) } }),
)

// A week of sample activity so the Admin overview has something to show.
const FEATURES = ['lesson', 'chat', 'topics', 'note_summarize', 'study_guide', 'chat', 'lesson']
for (let day = 6; day >= 0; day--) {
  const count = [3, 5, 4, 7, 6, 9, 4][6 - day]
  for (let i = 0; i < count; i++) {
    const user = db.users[(day * 3 + i) % 6]
    log(user.id, 'ai', FEATURES[(day + i) % FEATURES.length], ['Physics: Motion', 'Biology', 'Law of Contract', 'Circuit Theory'][i % 4], day * DAY + (i + 1) * HOUR)
  }
  log(db.users[day % 6].id, 'study', 'lesson_view', 'Biology: Photosynthesis', day * DAY + 30 * 60000)
}
log(1, 'auth', 'login', '', 2 * HOUR)

db.notes.push(
  {
    id: nextId(), user_id: 1, title: 'Equations of motion', subject: 'Physics',
    content: '## Equations of motion\n\nUse these when acceleration is **uniform**.\n\n1. v = u + at\n2. s = ut + ½at²\n3. v² = u² + 2as\n\n**Acceleration** is the rate of change of velocity. **Retardation** means the body is slowing down.\n\nAlways list u, v, a, s and t before picking an equation.',
    created_at: iso(3 * DAY), updated_at: iso(5 * HOUR),
  },
  {
    id: nextId(), user_id: 1, title: 'Functional groups to memorise', subject: 'Chemistry',
    content: '## Functional groups\n\n- **Alkanols**: –OH, e.g. ethanol (palm wine ferments to it)\n- **Alkanoic acids**: –COOH, e.g. ethanoic acid in vinegar\n- **Esters**: –COO–, sweet smell, formed from acid + alkanol\n\nEsterification needs concentrated H₂SO₄ as a catalyst.',
    created_at: iso(6 * DAY), updated_at: iso(1 * DAY),
  },
)
const thread = { id: nextId(), user_id: 1, title: 'How do I balance chemical equations?', subject: 'Chemistry', created_at: iso(2 * DAY), updated_at: iso(2 * DAY), messages: [] }
thread.messages.push(
  { id: nextId(), role: 'user', content: 'How do I balance chemical equations?', created_at: iso(2 * DAY) },
  { id: nextId(), role: 'assistant', content: chatReply('balance chemical equation', 'Chemistry'), created_at: iso(2 * DAY - 5000) },
)
db.threads.push(thread)

/* --------------------------------------------------------------- helpers */

const userOut = (u) => ({
  id: u.id, username: u.username, email: u.email, full_name: u.full_name,
  created_at: u.created_at, last_active: u.last_active, profile: u.profile,
})

function auth(token) {
  const user = db.users.find((u) => u.id === db.sessions[token])
  if (!user) fail(401, 'Please log in to continue.')
  user.last_active = iso()
  return user
}

function startSession(user) {
  const token = `demo-${Math.random().toString(36).slice(2)}`
  db.sessions[token] = user.id
  return { token, user: userOut(user) }
}

function locate(subjectId) {
  for (const tier of db.tiers)
    for (const group of tier.groups) {
      const subject = group.subjects.find((s) => s.id === subjectId)
      if (subject) return { tier, group, subject }
    }
  fail(404, 'Subject not found.')
}

const subjectDict = (s, g, t) => ({
  id: s.id, name: s.name, code: s.code, level: s.level, semester: s.semester, description: s.description,
  group_id: g.id, group_name: g.name, group_kind: g.kind, tier_key: t.key,
})

function recommended(p) {
  const tier = db.tiers.find((t) => t.key === p.tier)
  if (!tier) return { list: [], dept: null }
  const flat = (groups) => groups.flatMap((g) => g.subjects.map((s) => subjectDict(s, g, tier)))
  if (tier.key === 'primary') return { list: flat(tier.groups), dept: null }
  if (tier.key === 'secondary') {
    if (p.class_level.toUpperCase().startsWith('JSS')) return { list: flat(tier.groups.filter((g) => g.kind === 'stage')), dept: null }
    const groups = tier.groups
      .filter((g) => g.kind === 'core' || (g.kind === 'track' && g.name.toLowerCase() === p.track.toLowerCase()))
      .sort((a, b) => (a.kind !== 'track') - (b.kind !== 'track'))
    return { list: flat(groups), dept: null }
  }
  const dept = tier.groups.find((g) => g.kind === 'department' && g.name.toLowerCase() === p.department.trim().toLowerCase())
  let courses = dept ? dept.subjects.map((s) => subjectDict(s, dept, tier)) : []
  const atLevel = courses.filter((s) => s.level === p.class_level)
  if (atLevel.length) courses = atLevel
  for (const g of tier.groups.filter((g) => g.kind === 'core'))
    for (const s of g.subjects) if (!p.class_level || s.level === p.class_level) courses.push(subjectDict(s, g, tier))
  courses.sort((a, b) => (Boolean(p.semester) && a.semester !== p.semester) - (Boolean(p.semester) && b.semester !== p.semester))
  return { list: courses, dept }
}

function resolveLevel(group, subject, requested, user) {
  if (subject.level) return subject.level
  const levels = group.levels || []
  for (const c of [requested, user.profile.class_level]) if (c && levels.includes(c)) return c
  return levels[0] || requested || ''
}

function stats(userId) {
  const mine = db.activity.filter((a) => a.user_id === userId)
  const days = new Set(mine.map((a) => a.created_at.slice(0, 10)))
  let streak = 0
  const cursor = new Date()
  if (!days.has(cursor.toISOString().slice(0, 10))) cursor.setUTCDate(cursor.getUTCDate() - 1)
  while (days.has(cursor.toISOString().slice(0, 10))) {
    streak++
    cursor.setUTCDate(cursor.getUTCDate() - 1)
  }
  const threads = db.threads.filter((t) => t.user_id === userId)
  return {
    notes: db.notes.filter((n) => n.user_id === userId).length,
    chat_threads: threads.length,
    questions_asked: threads.reduce((n, t) => n + t.messages.filter((m) => m.role === 'user').length, 0),
    lessons_studied: mine.filter((a) => a.action === 'lesson_view').length,
    ai_requests: mine.filter((a) => a.category === 'ai').length,
    active_days: days.size,
    streak_days: streak,
  }
}

const bookOut = (b) => ({ ...b, has_content: Boolean(b.content && b.content.trim()) })
const thinking = () => wait(900 + Math.random() * 700) // pretend AI latency
const cleanLevels = (levels = []) => levels.map((l) => l.trim()).filter(Boolean)
const activityRows = (rows) =>
  rows.map((a) => ({ ...a, username: db.users.find((u) => u.id === a.user_id)?.username || '—' }))

/* ---------------------------------------------------------------- routes */

const routes = [
  ['GET', /^\/health$/, () => ({ status: 'ok', ai_configured: true, model: 'preview (sample answers)' })],
  ['GET', /^\/auth\/config$/, () => ({ google_client_id: 'preview' })],

  ['POST', /^\/auth\/login$/, ({ body }) => {
    const ident = body.identifier.trim().toLowerCase()
    const user = db.users.find((u) => u.username.toLowerCase() === ident || u.email === ident)
    if (!user || user.password !== body.password) fail(401, 'Incorrect username/email or password.')
    log(user.id, 'auth', 'login')
    return startSession(user)
  }],
  ['POST', /^\/auth\/register$/, ({ body }) => {
    const username = body.username.trim()
    const email = body.email.trim().toLowerCase()
    if (username.length < 3) fail(422, 'username: String should have at least 3 characters')
    if ((body.password || '').length < 6) fail(422, 'password: String should have at least 6 characters')
    const clash = db.users.find((u) => u.username.toLowerCase() === username.toLowerCase() || u.email === email)
    if (clash) fail(409, `That ${clash.email === email ? 'email' : 'username'} is already registered. Try logging in instead.`)
    const user = addUser({ id: nextId(), username, email, full_name: body.full_name || '', password: body.password, daysAgo: 0 })
    log(user.id, 'auth', 'register')
    return startSession(user)
  }],
  ['POST', /^\/auth\/google$/, () => {
    // Preview: simulates a first-time Google sign-in, which goes straight to onboarding.
    let user = db.users.find((u) => u.email === 'adaeze.okafor@gmail.example')
    if (!user) user = addUser({ id: nextId(), username: 'adaeze.okafor', email: 'adaeze.okafor@gmail.example', full_name: 'Adaeze Okafor', password: null, daysAgo: 0 })
    log(user.id, 'auth', 'google_login')
    return startSession(user)
  }],
  ['POST', /^\/auth\/logout$/, ({ token }) => {
    delete db.sessions[token]
  }],
  ['GET', /^\/auth\/me$/, ({ token }) => userOut(auth(token))],
  ['PUT', /^\/profile$/, ({ token, body }) => {
    const user = auth(token)
    const p = user.profile
    if (body.full_name != null) user.full_name = body.full_name.trim()
    const first = body.onboarded && !p.onboarded
    for (const [k, v] of Object.entries(body)) if (k !== 'full_name' && v != null) p[k] = typeof v === 'string' ? v.trim() : v
    if (p.tier !== 'tertiary') Object.assign(p, { institution_type: '', institution: '', faculty: '', department: '', semester: '' })
    if (p.tier !== 'secondary' || p.class_level.toUpperCase().startsWith('JSS')) p.track = ''
    log(user.id, 'profile', first ? 'onboarding_completed' : 'profile_updated')
    return userOut(user)
  }],
  ['GET', /^\/profile\/stats$/, ({ token }) => stats(auth(token).id)],

  ['GET', /^\/curriculum$/, () => db.tiers],
  ['GET', /^\/curriculum\/recommended$/, ({ token }) => {
    const p = auth(token).profile
    const { list, dept } = recommended(p)
    const hasLevel = Boolean(dept) && dept.subjects.some((s) => s.level === p.class_level)
    return { subjects: list, can_suggest: p.tier === 'tertiary' && Boolean(p.department) && !hasLevel }
  }],
  ['POST', /^\/curriculum\/suggest$/, async ({ token }) => {
    const user = auth(token)
    const p = user.profile
    if (p.tier !== 'tertiary' || !p.department || !p.class_level) fail(400, 'Add your department and level to your profile first.')
    await thinking()
    const tier = db.tiers.find((t) => t.key === 'tertiary')
    let group = tier.groups.find((g) => g.kind === 'department' && g.name.toLowerCase() === p.department.toLowerCase())
    if (!group) {
      group = { id: nextId(), tier_id: tier.id, name: p.department, kind: 'department', faculty: p.faculty, levels: [], subjects: [] }
      tier.groups.push(group)
    }
    for (const c of coursesFor(p.department, p.class_level))
      group.subjects.push({ id: nextId(), group_id: group.id, ...c, level: p.class_level })
    if (!group.levels.includes(p.class_level)) group.levels.push(p.class_level)
    log(user.id, 'ai', 'suggest_courses', `${p.department} ${p.class_level}`)
    return { subjects: recommended(p).list, can_suggest: false }
  }],

  ['GET', /^\/subjects\/(\d+)$/, ({ token, params }) => {
    const user = auth(token)
    const { tier, group, subject } = locate(Number(params[0]))
    return { ...subjectDict(subject, group, tier), levels: subject.level ? [subject.level] : group.levels, default_level: resolveLevel(group, subject, null, user) }
  }],
  ['POST', /^\/subjects\/(\d+)\/topics$/, async ({ token, params, body }) => {
    const user = auth(token)
    const { group, subject } = locate(Number(params[0]))
    const level = resolveLevel(group, subject, body.level, user)
    const key = `topics|${subject.id}|${level}`
    if (db.cache[key] && !body.refresh) return { level, topics: db.cache[key], cached: true }
    await thinking()
    db.cache[key] = topicsFor(subject)
    log(user.id, 'ai', 'topics', `${subject.name} (${level})`)
    return { level, topics: db.cache[key], cached: false }
  }],
  ['POST', /^\/subjects\/(\d+)\/lesson$/, async ({ token, params, body }) => {
    const user = auth(token)
    const { group, subject } = locate(Number(params[0]))
    const level = resolveLevel(group, subject, body.level, user)
    const topic = body.topic.trim()
    const key = `lesson|${subject.id}|${level}|${topic.toLowerCase()}`
    const cached = Boolean(db.cache[key]) && !body.refresh
    if (!cached) {
      await wait(1400 + Math.random() * 800)
      db.cache[key] = lessonFor(topic, subject, level)
      log(user.id, 'ai', 'lesson', `${subject.name}: ${topic}`)
    }
    log(user.id, 'study', 'lesson_view', `${subject.name}: ${topic}`)
    return { level, lesson: db.cache[key], cached }
  }],

  ['GET', /^\/library$/, ({ query }) => {
    const words = (query.q || '').toLowerCase().split(/\s+/).filter(Boolean).slice(0, 6)
    return db.books
      .filter((b) => words.every((w) => [b.title, b.author, b.subject, b.description, b.level].some((f) => (f || '').toLowerCase().includes(w))))
      .filter((b) => !query.tier || b.tier === query.tier)
      .filter((b) => !query.kind || b.kind === query.kind)
      .filter((b) => !query.subject || b.subject.toLowerCase().includes(query.subject.toLowerCase()))
      .sort((a, b) => a.is_ai_generated - b.is_ai_generated || a.title.localeCompare(b.title))
      .map(({ content, ...b }) => ({ ...b, has_content: Boolean(content) }))
  }],
  ['GET', /^\/library\/(\d+)$/, ({ token, params }) => {
    const user = auth(token)
    const book = db.books.find((b) => b.id === Number(params[0])) || fail(404, 'Book not found.')
    log(user.id, 'library', 'book_opened', book.title)
    return bookOut(book)
  }],
  ['POST', /^\/library\/generate$/, async ({ token, body }) => {
    const user = auth(token)
    await thinking()
    const summary = body.mode === 'book_summary'
    const book = {
      id: nextId(), title: `${body.title.trim()}: ${summary ? 'Book Summary' : 'Study Guide'}`, author: 'Study Buddy AI',
      kind: 'study_guide', tier: user.profile.tier || '', level: body.level || user.profile.class_level, subject: body.subject || '',
      description: summary ? `AI-generated summary of “${body.title.trim()}”.` : `AI-generated study guide on ${body.title.trim()}.`,
      content: guideFor(body.mode, body.title.trim(), body.author, body.subject, body.level || user.profile.class_level),
      is_ai_generated: true, created_at: iso(),
    }
    db.books.push(book)
    log(user.id, 'ai', body.mode, book.title)
    return bookOut(book)
  }],
  ['POST', /^\/library\/(\d+)\/guide$/, async ({ token, params }) => {
    const user = auth(token)
    const book = db.books.find((b) => b.id === Number(params[0])) || fail(404, 'Book not found.')
    await thinking()
    book.content = guideFor(book.kind === 'past_questions' ? 'study_guide' : 'book_summary', book.title, book.author, book.subject, book.level)
    log(user.id, 'ai', 'book_summary', book.title)
    return bookOut(book)
  }],

  ['GET', /^\/notes$/, ({ token }) => {
    const user = auth(token)
    return db.notes.filter((n) => n.user_id === user.id).sort((a, b) => b.updated_at.localeCompare(a.updated_at))
  }],
  ['POST', /^\/notes$/, ({ token, body }) => {
    const user = auth(token)
    const note = { id: nextId(), user_id: user.id, title: (body.title || '').trim() || 'Untitled note', subject: (body.subject || '').trim(), content: body.content || '', created_at: iso(), updated_at: iso() }
    db.notes.push(note)
    log(user.id, 'notes', 'note_created', note.title)
    return note
  }],
  ['POST', /^\/notes\/ai$/, async ({ token, body }) => {
    const user = auth(token)
    if (body.action === 'explain' && !body.selection?.trim()) fail(400, 'Highlight the text you want explained first.')
    if (body.action !== 'explain' && (body.content || '').trim().length < 20) fail(400, 'Write a little more in your note first.')
    await thinking()
    log(user.id, 'ai', `note_${body.action}`, body.subject || '')
    return { action: body.action, result: noteAi(body.action, body.content || '', body.selection || '', body.subject || '') }
  }],
  ['PUT', /^\/notes\/(\d+)$/, ({ token, params, body }) => {
    const user = auth(token)
    const note = db.notes.find((n) => n.id === Number(params[0]) && n.user_id === user.id) || fail(404, 'Note not found.')
    if (body.title != null) note.title = body.title.trim() || 'Untitled note'
    if (body.subject != null) note.subject = body.subject.trim()
    if (body.content != null) note.content = body.content
    note.updated_at = iso()
    return note
  }],
  ['DELETE', /^\/notes\/(\d+)$/, ({ token, params }) => {
    const user = auth(token)
    const i = db.notes.findIndex((n) => n.id === Number(params[0]) && n.user_id === user.id)
    if (i < 0) fail(404, 'Note not found.')
    db.notes.splice(i, 1)
  }],

  ['GET', /^\/chat\/threads$/, ({ token }) => {
    const user = auth(token)
    return db.threads
      .filter((t) => t.user_id === user.id)
      .sort((a, b) => b.updated_at.localeCompare(a.updated_at))
      .map(({ messages, ...t }) => t)
  }],
  ['POST', /^\/chat\/threads$/, ({ token, body }) => {
    const user = auth(token)
    const t = { id: nextId(), user_id: user.id, title: (body.title || '').trim() || 'New chat', subject: (body.subject || '').trim(), created_at: iso(), updated_at: iso(), messages: [] }
    db.threads.push(t)
    const { messages, ...out } = t
    return out
  }],
  ['GET', /^\/chat\/threads\/(\d+)$/, ({ token, params }) => {
    const user = auth(token)
    return db.threads.find((t) => t.id === Number(params[0]) && t.user_id === user.id) || fail(404, 'Chat not found.')
  }],
  ['DELETE', /^\/chat\/threads\/(\d+)$/, ({ token, params }) => {
    const user = auth(token)
    const i = db.threads.findIndex((t) => t.id === Number(params[0]) && t.user_id === user.id)
    if (i < 0) fail(404, 'Chat not found.')
    db.threads.splice(i, 1)
  }],
  ['POST', /^\/chat\/threads\/(\d+)\/messages$/, async ({ token, params, body }) => {
    const user = auth(token)
    const t = db.threads.find((x) => x.id === Number(params[0]) && x.user_id === user.id) || fail(404, 'Chat not found.')
    const question = body.content.trim()
    await wait(1200 + Math.random() * 900)
    const userMsg = { id: nextId(), role: 'user', content: question, created_at: iso() }
    const botMsg = { id: nextId(), role: 'assistant', content: chatReply(question, t.subject), created_at: iso() }
    if (!t.messages.length && (t.title === 'New chat' || !t.title)) t.title = question.length > 60 ? `${question.slice(0, 60)}…` : question
    t.messages.push(userMsg, botMsg)
    t.updated_at = iso()
    log(user.id, 'ai', 'chat', t.subject || 'General')
    const { messages, ...threadOut } = t
    return { thread: threadOut, user_message: userMsg, assistant_message: botMsg }
  }],

  /* admin (open, as in the real app) */
  ['GET', /^\/admin\/overview$/, () => {
    const byTier = (tier) => db.users.filter((u) => u.profile.tier === tier).length
    const week = [...Array(7)].map((_, i) => iso((6 - i) * DAY).slice(0, 10))
    const ai = db.activity.filter((a) => a.category === 'ai')
    return {
      students: { total: db.users.length, primary: byTier('primary'), secondary: byTier('secondary'), tertiary: byTier('tertiary'), not_onboarded: byTier(null) },
      active_subjects: db.tiers.reduce((n, t) => n + t.groups.reduce((m, g) => m + g.subjects.length, 0), 0),
      groups: db.tiers.reduce((n, t) => n + t.groups.length, 0),
      library_books: db.books.length,
      notes_created: db.notes.length,
      chat_threads: db.threads.length,
      chat_messages: db.threads.reduce((n, t) => n + t.messages.length, 0),
      ai_requests: ai.length,
      ai_errors: 0,
      ai_requests_by_day: week.map((date) => ({ date, count: ai.filter((a) => a.created_at.startsWith(date)).length })),
      recent_activity: activityRows([...db.activity].sort((a, b) => b.created_at.localeCompare(a.created_at)).slice(0, 12)),
    }
  }],
  ['GET', /^\/admin\/users$/, () =>
    [...db.users]
      .sort((a, b) => b.created_at.localeCompare(a.created_at))
      .map((u) => ({
        ...userOut(u),
        notes: db.notes.filter((n) => n.user_id === u.id).length,
        ai_requests: db.activity.filter((a) => a.user_id === u.id && a.category === 'ai').length,
      })),
  ],
  ['GET', /^\/admin\/users\/(\d+)$/, ({ params }) => {
    const u = db.users.find((x) => x.id === Number(params[0])) || fail(404, 'User not found.')
    const s = stats(u.id)
    return {
      user: userOut(u), notes: s.notes, chat_threads: s.chat_threads, ai_requests: s.ai_requests,
      activity: activityRows(db.activity.filter((a) => a.user_id === u.id).sort((a, b) => b.created_at.localeCompare(a.created_at)).slice(0, 50)),
    }
  }],
  ['POST', /^\/admin\/tiers$/, ({ body }) => {
    if (db.tiers.some((t) => t.key === body.key)) fail(409, 'A level with that key already exists.')
    const tier = { id: nextId(), key: body.key, name: body.name, description: body.description || '', levels: cleanLevels(body.levels), groups: [] }
    db.tiers.push(tier)
    return tier
  }],
  ['PUT', /^\/admin\/tiers\/(\d+)$/, ({ params, body }) => {
    const tier = db.tiers.find((t) => t.id === Number(params[0])) || fail(404, 'Tier not found.')
    Object.assign(tier, { name: body.name, description: body.description || '', levels: cleanLevels(body.levels) })
    return tier
  }],
  ['DELETE', /^\/admin\/tiers\/(\d+)$/, ({ params }) => {
    db.tiers = db.tiers.filter((t) => t.id !== Number(params[0]))
  }],
  ['POST', /^\/admin\/groups$/, ({ body }) => {
    const tier = db.tiers.find((t) => t.id === body.tier_id) || fail(404, 'Tier not found.')
    const group = { id: nextId(), tier_id: tier.id, name: body.name, kind: body.kind, faculty: body.faculty || '', levels: cleanLevels(body.levels), subjects: [] }
    tier.groups.push(group)
    return group
  }],
  ['PUT', /^\/admin\/groups\/(\d+)$/, ({ params, body }) => {
    for (const tier of db.tiers) {
      const group = tier.groups.find((g) => g.id === Number(params[0]))
      if (group) {
        Object.assign(group, { name: body.name, kind: body.kind, faculty: body.faculty || '', levels: cleanLevels(body.levels) })
        return group
      }
    }
    fail(404, 'Group not found.')
  }],
  ['DELETE', /^\/admin\/groups\/(\d+)$/, ({ params }) => {
    for (const tier of db.tiers) tier.groups = tier.groups.filter((g) => g.id !== Number(params[0]))
  }],
  ['POST', /^\/admin\/subjects$/, ({ body }) => {
    const group = db.tiers.flatMap((t) => t.groups).find((g) => g.id === body.group_id) || fail(404, 'Group not found.')
    const subject = { id: nextId(), ...body }
    group.subjects.push(subject)
    return subject
  }],
  ['PUT', /^\/admin\/subjects\/(\d+)$/, ({ params, body }) => {
    const { subject } = locate(Number(params[0]))
    Object.assign(subject, body)
    return subject
  }],
  ['DELETE', /^\/admin\/subjects\/(\d+)$/, ({ params }) => {
    for (const tier of db.tiers) for (const g of tier.groups) g.subjects = g.subjects.filter((s) => s.id !== Number(params[0]))
  }],
  ['GET', /^\/admin\/books\/(\d+)$/, ({ params }) => bookOut(db.books.find((b) => b.id === Number(params[0])) || fail(404, 'LibraryBook not found.'))],
  ['POST', /^\/admin\/books$/, ({ body }) => {
    const book = { id: nextId(), ...body, is_ai_generated: false, created_at: iso() }
    db.books.push(book)
    return bookOut(book)
  }],
  ['PUT', /^\/admin\/books\/(\d+)$/, ({ params, body }) => {
    const book = db.books.find((b) => b.id === Number(params[0])) || fail(404, 'LibraryBook not found.')
    Object.assign(book, body)
    return bookOut(book)
  }],
  ['DELETE', /^\/admin\/books\/(\d+)$/, ({ params }) => {
    db.books = db.books.filter((b) => b.id !== Number(params[0]))
  }],
]

export async function send(method, path, body, token) {
  const [pathname, search] = path.split('?')
  const query = Object.fromEntries(new URLSearchParams(search || ''))
  for (const [m, pattern, handler] of routes) {
    const match = m === method && pathname.match(pattern)
    if (!match) continue
    await wait(120)
    try {
      const result = await handler({ params: match.slice(1), body: clone(body) ?? {}, query, token })
      return result === undefined ? { status: 204, data: null } : { status: 200, data: clone(result) }
    } catch (err) {
      if (err instanceof HttpError) return { status: err.status, data: { detail: err.detail, code: err.code } }
      throw err
    }
  }
  return { status: 404, data: { detail: 'Not found.' } }
}
