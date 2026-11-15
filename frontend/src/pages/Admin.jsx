import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import {
  Activity, ArrowLeft, BookOpen, Bot, GraduationCap, Layers, Library, NotebookPen, Pencil, Plus, Search,
  Monitor, Moon, ShieldCheck, Sun, Trash2, Users,
} from 'lucide-react'
import { DEMO } from '@transport'
import { useConfirmDelete } from '../components/feedback'
import { Badge, Button, Card, EmptyState, Field, Modal, Notice, Spinner, cx, inputCls } from '../components/ui'
import { api, parseDate, timeAgo } from '../lib/api'
import { BOOK_KINDS, TIER_LABEL, describeProfile } from '../lib/constants'
import { useLoad } from '../lib/hooks'
import { useTheme } from '../lib/theme'

const TABS = [
  { key: 'overview', label: 'Overview', icon: Activity },
  { key: 'curriculum', label: 'Curriculum', icon: Layers },
  { key: 'library', label: 'Library', icon: Library },
  { key: 'users', label: 'Students', icon: Users },
]

const THEME_ICONS = { system: Monitor, light: Sun, dark: Moon }

export default function Admin() {
  const [tab, setTab] = useState('overview')
  const { theme, cycle } = useTheme()
  const ThemeIcon = THEME_ICONS[theme]
  return (
    <div className="min-h-full">
      <header className="border-b border-line bg-brand-900 text-white">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-3 px-4 py-4 sm:px-6">
          <div className="flex items-center gap-3">
            <span className="grid size-10 place-items-center rounded-xl bg-white/10"><ShieldCheck className="size-5" /></span>
            <div>
              <h1 className="font-display text-xl font-semibold">Admin overseer</h1>
              <p className="text-xs text-accent-200">{DEMO ? 'Preview with sample students and activity' : 'Study Buddy · open access while in testing'}</p>
            </div>
          </div>
          <div className="flex items-center gap-2">
            <button onClick={cycle} aria-label={`Theme: ${theme}. Click to switch`} title={`Theme: ${theme}`} className="grid size-9 place-items-center rounded-lg bg-white/10 hover:bg-white/20">
              <ThemeIcon className="size-4" />
            </button>
            <Link to="/" className="inline-flex items-center gap-2 rounded-lg bg-white/10 px-3 py-2 text-sm font-semibold hover:bg-white/20">
              <ArrowLeft className="size-4" /> Student view
            </Link>
          </div>
        </div>
        <nav className="mx-auto flex max-w-6xl gap-1 overflow-x-auto px-4 sm:px-6" aria-label="Admin sections">
          {TABS.map(({ key, label, icon: Icon }) => (
            <button
              key={key}
              onClick={() => setTab(key)}
              aria-current={tab === key ? 'page' : undefined}
              className={cx(
                'flex items-center gap-2 whitespace-nowrap rounded-t-lg px-4 py-2.5 text-sm font-semibold',
                tab === key ? 'bg-paper text-ink' : 'text-accent-100 hover:bg-white/10',
              )}
            >
              <Icon className="size-4" /> {label}
            </button>
          ))}
        </nav>
      </header>
      <main className="mx-auto max-w-6xl px-4 py-6 sm:px-6 sm:py-8">
        {tab === 'overview' && <Overview />}
        {tab === 'curriculum' && <Curriculum />}
        {tab === 'library' && <Books />}
        {tab === 'users' && <UsersTab />}
      </main>
    </div>
  )
}

/* ------------------------------------------------------------ shared */

/** Generic add/edit form in a modal, driven by a list of field definitions. */
function FormModal({ title, fields, initial, onSubmit, onClose }) {
  const [values, setValues] = useState(initial)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(null)

  const submit = async (e) => {
    e.preventDefault()
    setBusy(true)
    setError(null)
    try {
      await onSubmit(values)
      onClose()
    } catch (err) {
      setError(err)
      setBusy(false)
    }
  }

  return (
    <Modal open onClose={onClose} title={title} wide={fields.some((f) => f.type === 'longtext')}>
      <form onSubmit={submit} className="space-y-4">
        {fields.map((f) => {
          const props = {
            id: `admin-field-${f.name}`,
            value: values[f.name] ?? '',
            required: f.required,
            disabled: f.disabled,
            onChange: (e) => setValues((v) => ({ ...v, [f.name]: e.target.value })),
          }
          return (
            <Field key={f.name} label={f.label} hint={f.hint}>
              {f.type === 'select' ? (
                <select className={inputCls} {...props}>
                  {f.options.map(([value, label]) => <option key={value} value={value}>{label}</option>)}
                </select>
              ) : f.type === 'text' || f.type === 'longtext' ? (
                <textarea className={cx(inputCls, 'h-auto py-2', f.type === 'longtext' && 'font-mono')} rows={f.type === 'longtext' ? 10 : 3} {...props} />
              ) : (
                <input className={cx(inputCls, 'disabled:bg-stone-100 disabled:text-stone-500')} pattern={f.pattern} {...props} />
              )}
            </Field>
          )
        })}
        <Notice error={error} />
        <div className="flex justify-end gap-2">
          <Button variant="ghost" onClick={onClose} disabled={busy}>Cancel</Button>
          <Button type="submit" loading={busy}>Save</Button>
        </div>
      </form>
    </Modal>
  )
}

function RowActions({ onEdit, onDelete, label }) {
  return (
    <span className="flex shrink-0 gap-0.5">
      <button onClick={onEdit} aria-label={`Edit ${label}`} title="Edit" className="rounded-lg p-2 text-stone-500 hover:bg-stone-100 hover:text-ink"><Pencil className="size-4" /></button>
      <button onClick={onDelete} aria-label={`Delete ${label}`} title="Delete" className="rounded-lg p-2 text-stone-500 hover:bg-red-50 hover:text-red-700"><Trash2 className="size-4" /></button>
    </span>
  )
}

const toLevels = (text) => String(text || '').split(',').map((s) => s.trim()).filter(Boolean)

/** Confirms in-page, deletes via the admin API, then refreshes. */
function useAdminDelete() {
  const confirmDelete = useConfirmDelete()
  return async (what, path, after) => {
    if (await confirmDelete(what, () => api.del(path))) after()
  }
}

/* ---------------------------------------------------------- overview */

function Overview() {
  const { data, error, loading, reload } = useLoad(() => api.get('/admin/overview'))
  if (loading) return <Spinner label="Loading metrics…" />
  if (error) return <Notice error={error} onRetry={reload} />

  const { students } = data
  const metrics = [
    { icon: Users, label: 'Total students', value: students.total },
    { icon: BookOpen, label: 'Active subjects & courses', value: data.active_subjects },
    { icon: NotebookPen, label: 'Notes created', value: data.notes_created },
    { icon: Bot, label: 'AI requests', value: data.ai_requests, note: data.ai_errors ? `${data.ai_errors} failed` : null },
  ]
  const tiers = [['Primary', students.primary], ['Secondary', students.secondary], ['Tertiary', students.tertiary], ['Not onboarded', students.not_onboarded]]
  const peak = Math.max(1, ...data.ai_requests_by_day.map((d) => d.count))

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        {metrics.map(({ icon: Icon, label, value, note }) => (
          <Card key={label} className="p-4 sm:p-5">
            <Icon className="size-5 text-accent-600" />
            <p className="mt-3 text-3xl font-bold tabular-nums">{value}</p>
            <p className="text-sm text-stone-600">{label}</p>
            {note && <p className="mt-1 text-xs font-medium text-amber-700">{note}</p>}
          </Card>
        ))}
      </div>

      <div className="grid gap-4 lg:grid-cols-2">
        <Card className="p-5">
          <h2 className="mb-4 font-display text-lg font-semibold">Students by education tier</h2>
          <ul className="space-y-3">
            {tiers.map(([label, count]) => (
              <li key={label}>
                <div className="mb-1 flex justify-between text-sm">
                  <span className="font-medium">{label}</span>
                  <span className="tabular-nums text-stone-600">{count}</span>
                </div>
                <div className="h-2 rounded-full bg-stone-100">
                  <div className="h-2 rounded-full bg-brand-600" style={{ width: `${students.total ? (count / students.total) * 100 : 0}%` }} />
                </div>
              </li>
            ))}
          </ul>
        </Card>

        <Card className="p-5">
          <h2 className="font-display text-lg font-semibold">AI requests, last 7 days</h2>
          <div className="mt-4 flex h-36 items-end gap-2" role="img" aria-label={`AI requests per day: ${data.ai_requests_by_day.map((d) => `${d.date} ${d.count}`).join(', ')}`}>
            {data.ai_requests_by_day.map((d) => (
              <div key={d.date} className="flex h-full flex-1 flex-col items-center justify-end gap-1" title={`${d.date}: ${d.count}`}>
                <span className="text-xs font-semibold tabular-nums text-stone-700">{d.count}</span>
                <div className="w-full max-w-10 rounded-t-md bg-brand-600" style={{ height: `${Math.max(2, (d.count / peak) * 100)}%`, opacity: d.count ? 1 : 0.25 }} />
                <span className="text-[11px] text-stone-500">{parseDate(`${d.date}T12:00:00`).toLocaleDateString('en-NG', { weekday: 'short' })}</span>
              </div>
            ))}
          </div>
        </Card>
      </div>

      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        {[['Stages, tracks & departments', data.groups], ['Library resources', data.library_books], ['Chat threads', data.chat_threads], ['Chat messages', data.chat_messages]].map(([label, value]) => (
          <Card key={label} className="p-4">
            <p className="text-xl font-bold tabular-nums">{value}</p>
            <p className="text-xs font-medium text-stone-600">{label}</p>
          </Card>
        ))}
      </div>

      <Card className="p-5">
        <h2 className="mb-3 font-display text-lg font-semibold">Recent activity</h2>
        <ActivityList rows={data.recent_activity} showUser />
      </Card>
    </div>
  )
}

function ActivityList({ rows, showUser }) {
  if (!rows.length) return <p className="py-4 text-sm text-stone-500">No activity yet.</p>
  return (
    <ul className="divide-y divide-line text-sm">
      {rows.map((row) => (
        <li key={row.id} className="flex flex-wrap items-center gap-x-3 gap-y-1 py-2.5">
          <Badge tone={row.category === 'ai' ? 'brand' : row.category === 'ai_error' ? 'sun' : 'stone'}>{row.category.replace('_', ' ')}</Badge>
          {showUser && <span className="font-semibold">{row.username}</span>}
          <span className="min-w-0 flex-1 truncate text-stone-700">
            {row.action.replaceAll('_', ' ')}{row.detail ? `: ${row.detail}` : ''}
          </span>
          <span className="shrink-0 text-xs text-stone-500">{timeAgo(row.created_at)}</span>
        </li>
      ))}
    </ul>
  )
}

/* -------------------------------------------------------- curriculum */

const GROUP_KINDS = [['stage', 'Stage (e.g. JSS)'], ['core', 'Core / compulsory'], ['track', 'SSS track'], ['department', 'Department']]

function Curriculum() {
  const { data: tiers, error, loading, reload } = useLoad(() => api.get('/curriculum'))
  const [tierId, setTierId] = useState(null)
  const [groupId, setGroupId] = useState(null)
  const [form, setForm] = useState(null) // {title, fields, initial, onSubmit}
  const confirmDelete = useAdminDelete()

  const tier = tiers?.find((t) => t.id === tierId) ?? tiers?.[0]
  const group = tier?.groups.find((g) => g.id === groupId) ?? tier?.groups[0]
  const isTertiary = tier?.key === 'tertiary'

  useEffect(() => setGroupId(null), [tierId])

  if (loading && !tiers) return <Spinner label="Loading curriculum…" />
  if (error) return <Notice error={error} onRetry={reload} />

  const done = () => reload()

  const tierForm = (existing) => setForm({
    title: existing ? `Edit ${existing.name}` : 'Add education level',
    initial: existing ? { ...existing, levels: existing.levels.join(', ') } : { key: '', name: '', description: '', levels: '' },
    fields: [
      { name: 'name', label: 'Name', required: true },
      { name: 'key', label: 'Key', required: true, disabled: Boolean(existing), pattern: '[a-z0-9_\\-]+', hint: 'Lowercase id, e.g. primary. Cannot be changed later.' },
      { name: 'levels', label: 'Classes / levels', hint: 'Comma-separated, e.g. Basic 1, Basic 2' },
      { name: 'description', label: 'Description', type: 'text' },
    ],
    onSubmit: async (v) => {
      const body = { key: v.key, name: v.name, description: v.description, levels: toLevels(v.levels) }
      const saved = existing ? await api.put(`/admin/tiers/${existing.id}`, body) : await api.post('/admin/tiers', body)
      setTierId(saved.id)
      done()
    },
  })

  const groupForm = (existing) => setForm({
    title: existing ? `Edit ${existing.name}` : `Add group to ${tier.name}`,
    initial: existing ? { ...existing, levels: existing.levels.join(', ') } : { name: '', kind: isTertiary ? 'department' : 'stage', faculty: '', levels: tier.levels.join(', ') },
    fields: [
      { name: 'name', label: 'Name', required: true, hint: 'A stage, SSS track or department, e.g. Science, Nursing Science' },
      { name: 'kind', label: 'Type', type: 'select', options: GROUP_KINDS },
      { name: 'faculty', label: 'Faculty / School', hint: 'Tertiary departments only' },
      { name: 'levels', label: 'Classes / levels covered', hint: 'Comma-separated' },
    ],
    onSubmit: async (v) => {
      const body = { tier_id: tier.id, name: v.name, kind: v.kind, faculty: v.faculty, levels: toLevels(v.levels) }
      const saved = existing ? await api.put(`/admin/groups/${existing.id}`, body) : await api.post('/admin/groups', body)
      setGroupId(saved.id)
      done()
    },
  })

  const subjectForm = (existing) => setForm({
    title: existing ? `Edit ${existing.name}` : `Add ${isTertiary ? 'course' : 'subject'} to ${group.name}`,
    initial: existing ?? { name: '', code: '', level: '', semester: '', description: '' },
    fields: [
      { name: 'name', label: isTertiary ? 'Course title' : 'Subject name', required: true },
      ...(isTertiary ? [
        { name: 'code', label: 'Course code', hint: 'e.g. CSC 201' },
        { name: 'level', label: 'Level', type: 'select', options: [['', 'Not set'], ...tier.levels.map((l) => [l, l])] },
        { name: 'semester', label: 'Semester', type: 'select', options: [['', 'Not set'], ['First', 'First'], ['Second', 'Second']] },
      ] : []),
      { name: 'description', label: 'Description', type: 'text', hint: 'Guides the AI when it builds the topic list' },
    ],
    onSubmit: async (v) => {
      const body = { group_id: group.id, name: v.name, code: v.code, level: v.level, semester: v.semester, description: v.description }
      await (existing ? api.put(`/admin/subjects/${existing.id}`, body) : api.post('/admin/subjects', body))
      done()
    },
  })

  return (
    <div className="space-y-5">
      {/* Education levels */}
      <section>
        <div className="mb-3 flex items-center justify-between">
          <h2 className="font-display text-lg font-semibold">Education levels</h2>
          <Button size="sm" variant="secondary" icon={Plus} onClick={() => tierForm()}>Add level</Button>
        </div>
        <div className="grid gap-3 sm:grid-cols-3">
          {tiers.map((t) => (
            <Card key={t.id} className={cx('flex items-start gap-2 p-4', t.id === tier?.id && 'border-brand-500 ring-2 ring-brand-500/15')}>
              <button className="min-w-0 flex-1 text-left" onClick={() => setTierId(t.id)}>
                <span className="flex items-center gap-2 font-semibold"><GraduationCap className="size-4 text-accent-600" />{t.name}</span>
                <span className="mt-1 block text-xs text-stone-600">
                  {t.groups.length} groups · {t.groups.reduce((n, g) => n + g.subjects.length, 0)} subjects · {t.levels.length} levels
                </span>
              </button>
              <RowActions label={t.name} onEdit={() => tierForm(t)} onDelete={() => confirmDelete(`${t.name} and everything in it`, `/admin/tiers/${t.id}`, done)} />
            </Card>
          ))}
        </div>
      </section>

      {tier && (
        <div className="grid items-start gap-5 lg:grid-cols-[20rem_1fr]">
          {/* Groups */}
          <Card className="p-4">
            <div className="mb-2 flex items-center justify-between">
              <h2 className="font-semibold">{isTertiary ? 'Departments' : 'Stages & tracks'}</h2>
              <Button size="sm" variant="soft" icon={Plus} onClick={() => groupForm()}>Add</Button>
            </div>
            {tier.groups.length === 0 && <p className="py-4 text-sm text-stone-500">No groups yet.</p>}
            <ul className="max-h-[32rem] space-y-1 overflow-y-auto">
              {tier.groups.map((g) => (
                <li key={g.id} className={cx('flex items-center rounded-xl', g.id === group?.id ? 'bg-brand-50' : 'hover:bg-stone-100')}>
                  <button className="min-w-0 flex-1 px-3 py-2 text-left" onClick={() => setGroupId(g.id)}>
                    <span className="block truncate text-sm font-semibold">{g.name}</span>
                    <span className="block truncate text-xs text-stone-500">{[g.kind, g.faculty, `${g.subjects.length} items`].filter(Boolean).join(' · ')}</span>
                  </button>
                  <RowActions label={g.name} onEdit={() => groupForm(g)} onDelete={() => confirmDelete(`${g.name} and its subjects`, `/admin/groups/${g.id}`, done)} />
                </li>
              ))}
            </ul>
          </Card>

          {/* Subjects */}
          <Card className="min-w-0 p-4">
            {group ? (
              <>
                <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                  <h2 className="font-semibold">{group.name} <span className="font-normal text-stone-500">· {group.subjects.length} {isTertiary ? 'courses' : 'subjects'}</span></h2>
                  <Button size="sm" icon={Plus} onClick={() => subjectForm()}>Add {isTertiary ? 'course' : 'subject'}</Button>
                </div>
                {group.subjects.length === 0 && <p className="py-4 text-sm text-stone-500">Nothing here yet.</p>}
                <ul className="divide-y divide-line">
                  {group.subjects.map((s) => (
                    <li key={s.id} className="flex items-center gap-3 py-2">
                      <div className="min-w-0 flex-1">
                        <p className="truncate text-sm font-semibold">{s.code && <span className="mr-2 text-accent-700">{s.code}</span>}{s.name}</p>
                        <p className="truncate text-xs text-stone-500">{[s.level, s.semester && `${s.semester} semester`, s.description].filter(Boolean).join(' · ') || 'No description'}</p>
                      </div>
                      <RowActions label={s.name} onEdit={() => subjectForm(s)} onDelete={() => confirmDelete(s.name, `/admin/subjects/${s.id}`, done)} />
                    </li>
                  ))}
                </ul>
              </>
            ) : (
              <EmptyState icon={Layers} title="Add a group first" text="Subjects live inside a stage, track or department." />
            )}
          </Card>
        </div>
      )}

      {form && <FormModal {...form} onClose={() => setForm(null)} />}
    </div>
  )
}

/* ----------------------------------------------------------- library */

const BOOK_FIELDS = [
  { name: 'title', label: 'Title', required: true },
  { name: 'author', label: 'Author / publisher' },
  { name: 'kind', label: 'Type', type: 'select', options: Object.entries(BOOK_KINDS) },
  { name: 'tier', label: 'Education level', type: 'select', options: [['', 'Any'], ...Object.entries(TIER_LABEL)] },
  { name: 'level', label: 'Class / level', hint: 'e.g. SSS 1–3, 200L' },
  { name: 'subject', label: 'Subject / course' },
  { name: 'description', label: 'Description', type: 'text' },
  { name: 'content', label: 'Reader content (Markdown)', type: 'longtext', hint: 'Optional. Shown in the in-app reader. Leave empty to let students generate an AI study companion.' },
]

function Books() {
  const [query, setQuery] = useState('')
  const { data: books, error, loading, reload } = useLoad(() => api.get('/library'))
  const [form, setForm] = useState(null)
  const confirmDelete = useAdminDelete()

  const q = query.trim().toLowerCase()
  const shown = (books || []).filter((b) => !q || `${b.title} ${b.author} ${b.subject}`.toLowerCase().includes(q))

  const edit = async (book) => {
    const initial = book ? await api.get(`/admin/books/${book.id}`) : { title: '', author: '', kind: 'textbook', tier: '', level: '', subject: '', description: '', content: '' }
    setForm({
      title: book ? 'Edit resource' : 'Add library resource',
      initial,
      onSubmit: async (v) => {
        const body = Object.fromEntries(BOOK_FIELDS.map((f) => [f.name, v[f.name] ?? '']))
        await (book ? api.put(`/admin/books/${book.id}`, body) : api.post('/admin/books', body))
        reload()
      },
    })
  }

  return (
    <div>
      <div className="mb-4 flex flex-wrap items-center gap-3">
        <div className="relative min-w-0 flex-1">
          <Search className="pointer-events-none absolute left-3 top-1/2 size-4 -translate-y-1/2 text-stone-400" />
          <input type="search" className={cx(inputCls, 'pl-9')} placeholder="Filter resources…" value={query} onChange={(e) => setQuery(e.target.value)} />
        </div>
        <Button icon={Plus} onClick={() => edit(null)}>Add resource</Button>
      </div>
      {loading && !books && <Spinner />}
      <Notice error={error} onRetry={reload} />
      {books && (
        <Card className="overflow-x-auto">
          <table className="w-full min-w-[40rem] text-left text-sm">
            <thead className="border-b border-line bg-stone-50 text-xs uppercase tracking-wide text-stone-500">
              <tr><th className="px-4 py-3">Title</th><th className="px-4 py-3">Type</th><th className="px-4 py-3">Level</th><th className="px-4 py-3">Subject</th><th className="px-4 py-3">Reader</th><th /></tr>
            </thead>
            <tbody className="divide-y divide-line">
              {shown.map((b) => (
                <tr key={b.id}>
                  <td className="max-w-xs px-4 py-2.5"><p className="truncate font-semibold">{b.title}</p><p className="truncate text-xs text-stone-500">{b.author}</p></td>
                  <td className="px-4 py-2.5"><Badge tone={b.is_ai_generated ? 'sun' : 'brand'}>{b.is_ai_generated ? 'AI guide' : BOOK_KINDS[b.kind]}</Badge></td>
                  <td className="whitespace-nowrap px-4 py-2.5 text-stone-600">{[TIER_LABEL[b.tier], b.level].filter(Boolean).join(' · ')}</td>
                  <td className="px-4 py-2.5 text-stone-600">{b.subject}</td>
                  <td className="px-4 py-2.5 text-stone-600">{b.has_content ? 'Has content' : '—'}</td>
                  <td className="px-2 py-1"><RowActions label={b.title} onEdit={() => edit(b)} onDelete={() => confirmDelete(b.title, `/admin/books/${b.id}`, reload)} /></td>
                </tr>
              ))}
            </tbody>
          </table>
          {shown.length === 0 && <p className="px-4 py-6 text-center text-sm text-stone-500">No resources match.</p>}
        </Card>
      )}
      {form && <FormModal {...form} fields={BOOK_FIELDS} onClose={() => setForm(null)} />}
    </div>
  )
}

/* ------------------------------------------------------------- users */

function UsersTab() {
  const { data: users, error, loading, reload } = useLoad(() => api.get('/admin/users'))
  const [query, setQuery] = useState('')
  const [openId, setOpenId] = useState(null)

  if (loading) return <Spinner label="Loading students…" />
  if (error) return <Notice error={error} onRetry={reload} />

  const q = query.trim().toLowerCase()
  const shown = users.filter((u) => !q || `${u.full_name} ${u.username} ${u.email} ${u.profile?.department} ${u.profile?.class_level}`.toLowerCase().includes(q))

  return (
    <div>
      <div className="relative mb-4">
        <Search className="pointer-events-none absolute left-3 top-1/2 size-4 -translate-y-1/2 text-stone-400" />
        <input type="search" className={cx(inputCls, 'pl-9')} placeholder="Search by name, email, class or department…" value={query} onChange={(e) => setQuery(e.target.value)} />
      </div>
      <Card className="overflow-x-auto">
        <table className="w-full min-w-[44rem] text-left text-sm">
          <thead className="border-b border-line bg-stone-50 text-xs uppercase tracking-wide text-stone-500">
            <tr><th className="px-4 py-3">Student</th><th className="px-4 py-3">Academic level</th><th className="px-4 py-3 text-right">Notes</th><th className="px-4 py-3 text-right">AI requests</th><th className="px-4 py-3">Last active</th></tr>
          </thead>
          <tbody className="divide-y divide-line">
            {shown.map((u) => (
              <tr key={u.id} tabIndex={0} role="button" onClick={() => setOpenId(u.id)} onKeyDown={(e) => e.key === 'Enter' && setOpenId(u.id)} className="hover:bg-brand-50/50">
                <td className="px-4 py-2.5"><p className="font-semibold">{u.full_name || u.username}</p><p className="text-xs text-stone-500">@{u.username} · {u.email}</p></td>
                <td className="px-4 py-2.5">
                  {u.profile?.onboarded ? <><Badge tone="brand">{TIER_LABEL[u.profile.tier]}</Badge> <span className="text-stone-600">{describeProfile(u.profile)}</span></> : <Badge tone="sun">Not onboarded</Badge>}
                </td>
                <td className="px-4 py-2.5 text-right tabular-nums">{u.notes}</td>
                <td className="px-4 py-2.5 text-right tabular-nums">{u.ai_requests}</td>
                <td className="whitespace-nowrap px-4 py-2.5 text-stone-600">{timeAgo(u.last_active)}</td>
              </tr>
            ))}
          </tbody>
        </table>
        {shown.length === 0 && <p className="px-4 py-6 text-center text-sm text-stone-500">No students match.</p>}
      </Card>
      {openId && <UserModal id={openId} onClose={() => setOpenId(null)} />}
    </div>
  )
}

function UserModal({ id, onClose }) {
  const { data, error, loading } = useLoad(() => api.get(`/admin/users/${id}`), [id])
  const p = data?.user.profile
  const rows = p && [
    ['Education tier', TIER_LABEL[p.tier] || 'Not set'], ['Class / level', p.class_level], ['Track', p.track],
    ['Institution', [p.institution, p.institution_type].filter(Boolean).join(' · ')], ['Faculty', p.faculty],
    ['Department', p.department], ['Semester', p.semester], ['Goals', p.goals.join(', ')], ['Study style', p.study_styles.join(', ')],
  ].filter(([, value]) => value)

  return (
    <Modal open onClose={onClose} title={data ? data.user.full_name || data.user.username : 'Student'} wide>
      {loading && <Spinner />}
      <Notice error={error} />
      {data && (
        <div className="space-y-5">
          <p className="text-sm text-stone-600">
            @{data.user.username} · {data.user.email} · joined {parseDate(data.user.created_at).toLocaleDateString('en-NG', { day: 'numeric', month: 'short', year: 'numeric' })}
          </p>
          <div className="grid grid-cols-3 gap-3">
            {[['Notes', data.notes], ['Chat threads', data.chat_threads], ['AI requests', data.ai_requests]].map(([label, value]) => (
              <div key={label} className="rounded-xl bg-stone-50 p-3 text-center">
                <p className="text-xl font-bold tabular-nums">{value}</p>
                <p className="text-xs text-stone-600">{label}</p>
              </div>
            ))}
          </div>
          <dl className="grid gap-x-6 gap-y-2 text-sm sm:grid-cols-2">
            {rows.map(([label, value]) => (
              <div key={label}><dt className="text-xs font-medium text-stone-500">{label}</dt><dd className="font-medium">{value}</dd></div>
            ))}
          </dl>
          <div>
            <h3 className="mb-1 font-display text-lg font-semibold">Activity log</h3>
            <ActivityList rows={data.activity} />
          </div>
        </div>
      )}
    </Modal>
  )
}
