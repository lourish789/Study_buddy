import { useEffect, useMemo, useRef, useState } from 'react'
import { useLocation, useNavigate, useSearchParams } from 'react-router-dom'
import {
  ArrowLeft, Bold, Check, Code, Copy, Eye, Heading2, Italic, Lightbulb, List, ListChecks, ListOrdered,
  NotebookPen, Pencil, Plus, Quote, Search, Sparkles, TextSelect, Trash2, X,
} from 'lucide-react'
import { useConfirmDelete, useFeedback } from '../components/feedback'
import { Button, Card, Chip, EmptyState, Md, Notice, Spinner, cx, inputCls } from '../components/ui'
import { api, timeAgo } from '../lib/api'
import { useLoad } from '../lib/hooks'
import { useOpenTask } from '../lib/tasks'

const TOOLS = [
  { icon: Heading2, label: 'Heading', prefix: '## ', line: true },
  { icon: Bold, label: 'Bold', prefix: '**', suffix: '**' },
  { icon: Italic, label: 'Italic', prefix: '_', suffix: '_' },
  { icon: List, label: 'Bullet list', prefix: '- ', line: true },
  { icon: ListOrdered, label: 'Numbered list', prefix: '1. ', line: true },
  { icon: Quote, label: 'Quote', prefix: '> ', line: true },
  { icon: Code, label: 'Code', prefix: '`', suffix: '`' },
]

const AI_ACTIONS = [
  { action: 'summarize', label: 'Summarise my note', icon: Sparkles, title: 'Summary' },
  { action: 'quiz', label: '5 quiz questions', icon: ListChecks, title: 'Quiz from your note' },
  { action: 'explain', label: 'Explain highlighted', icon: Lightbulb, title: 'Explanation' },
]

export default function Jotter() {
  const [params, setParams] = useSearchParams()
  const location = useLocation()
  const navigate = useNavigate()
  const { toast } = useFeedback()
  const confirmDelete = useConfirmDelete()
  const { data: notes, error, loading, reload, setData: setNotes } = useLoad(() => api.get('/notes'))
  const [activeId, setActiveId] = useState(null)
  const [draft, setDraft] = useState(null) // {title, subject, content}
  const [status, setStatus] = useState('saved') // saved | dirty | saving | error
  const [mode, setMode] = useState('write')
  const [filter, setFilter] = useState('')
  const [query, setQuery] = useState('')
  const [selection, setSelection] = useState('')
  const [ai, setAi] = useState({ loading: false, error: null, result: null, title: '' })
  const editor = useRef(null)
  const latest = useRef({ activeId, draft })
  latest.current = { activeId, draft }
  useOpenTask(activeId && draft && { key: `note-${activeId}`, kind: 'note', label: draft.title || 'Untitled note', to: `/jotter?note=${activeId}` })

  const subjects = useMemo(() => [...new Set((notes || []).map((n) => n.subject).filter(Boolean))].sort(), [notes])
  const visible = useMemo(() => {
    const q = query.trim().toLowerCase()
    return (notes || []).filter(
      (n) => (!filter || n.subject === filter) && (!q || `${n.title} ${n.content}`.toLowerCase().includes(q)),
    )
  }, [notes, filter, query])

  const open = (note) => {
    setActiveId(note.id)
    setDraft({ title: note.title, subject: note.subject, content: note.content })
    setStatus('saved')
    setMode('write')
    setSelection('')
    setAi({ loading: false, error: null, result: null, title: '' })
  }

  // Open the note named in ?note=ID (dashboard, taskbar and search links).
  useEffect(() => {
    const wanted = Number(params.get('note'))
    if (!notes || !wanted) return
    const note = notes.find((n) => n.id === wanted)
    setParams({}, { replace: true })
    if (note && note.id !== latest.current.activeId) flush().then(() => open(note))
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [notes, params])

  // "New note" from the search palette.
  useEffect(() => {
    if (!notes || !location.state?.create) return
    navigate('.', { replace: true, state: null })
    create()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [notes, location.state])

  const save = async (id, data) => {
    setStatus('saving')
    try {
      const updated = await api.put(`/notes/${id}`, data)
      setNotes((list) => [updated, ...list.filter((n) => n.id !== id)])
      // Only mark clean if nothing changed while the request was in flight.
      if (latest.current.activeId === id && latest.current.draft === data) setStatus('saved')
    } catch {
      setStatus('error')
    }
  }

  // Autosave shortly after the student stops typing.
  useEffect(() => {
    if (status !== 'dirty' || !activeId) return
    const id = setTimeout(() => save(activeId, draft), 900)
    return () => clearTimeout(id)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [draft, status, activeId])

  const edit = (changes) => {
    setDraft((d) => ({ ...d, ...changes }))
    setStatus('dirty')
  }

  const flush = async () => {
    const { activeId: id, draft: data } = latest.current
    if (id && status !== 'saved') await save(id, data)
  }

  const create = async () => {
    await flush()
    const note = await api.post('/notes', { title: 'Untitled note', subject: filter, content: '' })
    setNotes((list) => [note, ...list])
    open(note)
  }

  const remove = async () => {
    const id = activeId
    const deleted = await confirmDelete('this note', () => api.del(`/notes/${id}`))
    if (!deleted) return
    setNotes((list) => list.filter((n) => n.id !== id))
    setActiveId(null)
    setDraft(null)
  }

  const close = async () => {
    await flush()
    setActiveId(null)
    setDraft(null)
  }

  const applyTool = ({ prefix, suffix = '', line }) => {
    const el = editor.current
    if (!el) return
    const { selectionStart: start, selectionEnd: end, value } = el
    let next, cursorStart, cursorEnd
    if (line) {
      const lineStart = value.lastIndexOf('\n', start - 1) + 1
      next = value.slice(0, lineStart) + prefix + value.slice(lineStart)
      cursorStart = start + prefix.length
      cursorEnd = end + prefix.length
    } else {
      const picked = value.slice(start, end) || 'text'
      next = value.slice(0, start) + prefix + picked + suffix + value.slice(end)
      cursorStart = start + prefix.length
      cursorEnd = cursorStart + picked.length
    }
    edit({ content: next })
    requestAnimationFrame(() => {
      el.focus()
      el.setSelectionRange(cursorStart, cursorEnd)
    })
  }

  const trackSelection = () => {
    const el = editor.current
    if (el) setSelection(el.value.slice(el.selectionStart, el.selectionEnd).trim())
  }

  const runAi = async ({ action, title }) => {
    setAi({ loading: true, error: null, result: null, title })
    try {
      const res = await api.post('/notes/ai', { action, content: draft.content, selection, subject: draft.subject })
      setAi({ loading: false, error: null, result: res.result, title })
    } catch (err) {
      setAi({ loading: false, error: err, result: null, title })
    }
  }

  const insertResult = () => {
    edit({ content: `${draft.content.trimEnd()}\n\n---\n\n## ${ai.title}\n\n${ai.result}\n` })
    setAi({ loading: false, error: null, result: null, title: '' })
    setMode('preview')
  }

  return (
    <div className="grid items-start gap-5 lg:grid-cols-[19rem_1fr]">
      {/* Note list */}
      <aside className={cx(draft && 'hidden lg:block')}>
        <div className="mb-4 flex items-center justify-between">
          <h1 className="font-display text-2xl font-semibold tracking-tight">Jotter</h1>
          <Button size="sm" icon={Plus} onClick={create}>New note</Button>
        </div>
        <div className="relative mb-3">
          <Search className="pointer-events-none absolute left-3 top-1/2 size-4 -translate-y-1/2 text-stone-400" />
          <input type="search" className={cx(inputCls, 'pl-9')} placeholder="Search notes…" value={query} onChange={(e) => setQuery(e.target.value)} />
        </div>
        {subjects.length > 0 && (
          <div className="mb-3 flex flex-wrap gap-1.5">
            <Chip className="!px-3 !py-1 !text-xs" active={!filter} onClick={() => setFilter('')}>All</Chip>
            {subjects.map((s) => (
              <Chip key={s} className="!px-3 !py-1 !text-xs" active={filter === s} onClick={() => setFilter(s)}>{s}</Chip>
            ))}
          </div>
        )}
        {loading && <Spinner />}
        <Notice error={error} onRetry={reload} />
        <ul className="space-y-2">
          {visible.map((note) => (
            <li key={note.id}>
              <button
                onClick={async () => { await flush(); open(note) }}
                className={cx(
                  'w-full rounded-xl border p-3 text-left transition-colors',
                  note.id === activeId ? 'border-brand-500 bg-brand-50' : 'border-line bg-surface hover:border-brand-300',
                )}
              >
                <span className="block truncate text-sm font-semibold">{note.title}</span>
                <span className="mt-0.5 line-clamp-1 block text-xs text-stone-600">
                  {note.content.replace(/[#*_>`-]/g, '').trim() || 'Empty note'}
                </span>
                <span className="mt-1.5 block text-[11px] font-medium text-stone-500">
                  {[note.subject, timeAgo(note.updated_at)].filter(Boolean).join(' · ')}
                </span>
              </button>
            </li>
          ))}
        </ul>
        {notes && visible.length === 0 && (
          <p className="py-6 text-center text-sm text-stone-500">{notes.length ? 'No notes match.' : 'No notes yet.'}</p>
        )}
      </aside>

      {/* Editor */}
      {!draft ? (
        <Card className="hidden lg:block">
          <EmptyState icon={NotebookPen} title="Your digital workbook" text="Write notes in your own words, organise them by subject, and let Study Buddy summarise or quiz you on them.">
            <Button icon={Plus} onClick={create}>New note</Button>
          </EmptyState>
        </Card>
      ) : (
        <div className="min-w-0 space-y-4">
          <Card className="overflow-hidden">
            <div className="flex items-center gap-2 border-b border-line px-3 py-2">
              <button onClick={close} aria-label="Back to notes" className="rounded-lg p-2 text-stone-600 hover:bg-stone-100 lg:hidden">
                <ArrowLeft className="size-4" />
              </button>
              <span className="flex-1 text-xs font-medium text-stone-500" aria-live="polite">
                {status === 'saved' && <span className="inline-flex items-center gap-1 text-accent-700"><Check className="size-3.5" /> Saved</span>}
                {status === 'dirty' && 'Unsaved changes…'}
                {status === 'saving' && 'Saving…'}
                {status === 'error' && (
                  <button className="font-semibold text-red-700 underline" onClick={() => save(activeId, draft)}>Could not save. Tap to retry</button>
                )}
              </span>
              <div className="flex rounded-lg bg-stone-100 p-0.5 text-xs font-semibold">
                {[['write', 'Write', Pencil], ['preview', 'Preview', Eye]].map(([key, label, Icon]) => (
                  <button key={key} onClick={() => setMode(key)} className={cx('flex items-center gap-1.5 rounded-md px-2.5 py-1.5', mode === key ? 'bg-surface shadow-sm' : 'text-stone-600')}>
                    <Icon className="size-3.5" />{label}
                  </button>
                ))}
              </div>
              <button onClick={remove} aria-label="Delete note" title="Delete note" className="rounded-lg p-2 text-stone-500 hover:bg-red-50 hover:text-red-700">
                <Trash2 className="size-4" />
              </button>
            </div>

            <div className="px-4 pt-4 sm:px-6">
              <input
                className="w-full bg-transparent font-display text-2xl font-semibold placeholder:text-stone-300 focus:outline-none"
                placeholder="Note title" aria-label="Note title" maxLength={200}
                value={draft.title} onChange={(e) => edit({ title: e.target.value })}
              />
              <input
                className="mt-1 w-full bg-transparent text-sm font-medium text-accent-800 placeholder:text-stone-400 focus:outline-none"
                placeholder="Subject or course (e.g. Chemistry, GST 111)" aria-label="Subject" list="note-subjects" maxLength={120}
                value={draft.subject} onChange={(e) => edit({ subject: e.target.value })}
              />
              <datalist id="note-subjects">{subjects.map((s) => <option key={s} value={s} />)}</datalist>
            </div>

            {mode === 'write' ? (
              <>
                <div className="mt-3 flex flex-wrap gap-0.5 border-y border-line bg-stone-50 px-3 py-1.5" role="toolbar" aria-label="Formatting">
                  {TOOLS.map((tool) => (
                    <button key={tool.label} title={tool.label} aria-label={tool.label} onClick={() => applyTool(tool)} className="rounded-md p-2 text-stone-600 hover:bg-surface hover:text-ink">
                      <tool.icon className="size-4" />
                    </button>
                  ))}
                </div>
                <textarea
                  ref={editor}
                  className="block min-h-[45dvh] w-full resize-y bg-transparent px-4 py-4 font-mono text-[0.93rem] leading-relaxed placeholder:text-stone-400 focus:outline-none sm:px-6"
                  placeholder={'Start writing… Markdown works here:\n## Heading\n- bullet point\n**bold**'}
                  aria-label="Note content"
                  value={draft.content}
                  onChange={(e) => edit({ content: e.target.value })}
                  onSelect={trackSelection}
                />
              </>
            ) : (
              <div className="mt-3 min-h-[45dvh] border-t border-line px-4 py-5 sm:px-6">
                {draft.content.trim() ? <Md reading>{draft.content}</Md> : <p className="text-sm text-stone-500">Nothing to preview yet.</p>}
              </div>
            )}
          </Card>

          {/* AI helpers */}
          <Card className="p-4">
            <div className="flex flex-wrap items-center gap-2">
              <span className="mr-1 flex items-center gap-1.5 text-sm font-semibold text-accent-800"><Sparkles className="size-4" /> AI helpers</span>
              {AI_ACTIONS.map((item) => (
                <Button
                  key={item.action} variant="soft" size="sm" icon={item.icon}
                  disabled={ai.loading || (item.action === 'explain' && !selection)}
                  title={item.action === 'explain' && !selection ? 'Highlight some text in Write mode first' : undefined}
                  onClick={() => runAi(item)}
                >
                  {item.label}
                </Button>
              ))}
            </div>
            <p className="mt-2 flex items-center gap-1.5 text-xs text-stone-500">
              <TextSelect className="size-3.5" />
              {selection
                ? <>Highlighted: <span className="truncate font-medium text-stone-700">“{selection.slice(0, 70)}{selection.length > 70 ? '…' : ''}”</span></>
                : 'Highlight any word or sentence in your note to have it explained.'}
            </p>

            {ai.loading && <Spinner label="Study Buddy is thinking…" className="py-6" />}
            <Notice error={ai.error} className="mt-3" />
            {ai.result && (
              <div className="mt-4 rounded-xl border border-brand-200 bg-brand-50/50 p-4">
                <div className="mb-2 flex items-center justify-between gap-2">
                  <h3 className="font-display text-lg font-semibold text-accent-900">{ai.title}</h3>
                  <button aria-label="Dismiss" onClick={() => setAi({ loading: false, error: null, result: null, title: '' })} className="rounded-lg p-1.5 text-stone-500 hover:bg-surface">
                    <X className="size-4" />
                  </button>
                </div>
                <Md>{ai.result}</Md>
                <div className="mt-4 flex flex-wrap gap-2">
                  <Button size="sm" icon={Plus} onClick={insertResult}>Add to my note</Button>
                  <Button size="sm" variant="secondary" icon={Copy} onClick={() => navigator.clipboard?.writeText(ai.result).then(() => toast('Copied'), () => toast('Copy is blocked here. Select the text instead.', 'error'))}>Copy</Button>
                </div>
              </div>
            )}
          </Card>
        </div>
      )}
    </div>
  )
}
