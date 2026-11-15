import { useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { BookMarked, BookText, FileQuestion, Feather, Search, SearchX, Sparkles } from 'lucide-react'
import { Badge, Button, Chip, EmptyState, Field, Modal, Notice, PageHeader, Spinner, cx, inputCls } from '../components/ui'
import { api } from '../lib/api'
import { useAuth } from '../lib/auth'
import { BOOK_KINDS, TIER_LABEL } from '../lib/constants'
import { useDebounced, useLoad } from '../lib/hooks'

const KIND_ICONS = { textbook: BookText, past_questions: FileQuestion, study_guide: BookMarked, literature: Feather }

export default function LibraryPage() {
  const { user } = useAuth()
  const [query, setQuery] = useState('')
  const [tier, setTier] = useState(user.profile.tier || '')
  const [kind, setKind] = useState('')
  const [generating, setGenerating] = useState(false)
  const q = useDebounced(query)

  const books = useLoad(
    () => api.get(`/library?${new URLSearchParams({ q, tier, kind })}`),
    [q, tier, kind],
  )

  return (
    <div>
      <PageHeader title="E-Library" subtitle="Textbooks, past questions and study guides for the Nigerian curriculum.">
        <Button icon={Sparkles} onClick={() => setGenerating(true)}>Generate with AI</Button>
      </PageHeader>

      <div className="relative mb-3">
        <Search className="pointer-events-none absolute left-3 top-1/2 size-4 -translate-y-1/2 text-stone-400" />
        <input
          type="search"
          className={cx(inputCls, 'h-11 pl-9')}
          placeholder="Search by title, author, subject or level…"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
        />
      </div>
      <div className="mb-6 flex flex-wrap items-center gap-2">
        <select className={cx(inputCls, 'h-9 w-auto')} aria-label="Education level" value={tier} onChange={(e) => setTier(e.target.value)}>
          <option value="">All levels</option>
          {Object.entries(TIER_LABEL).map(([key, label]) => <option key={key} value={key}>{label}</option>)}
        </select>
        <Chip active={!kind} onClick={() => setKind('')}>Everything</Chip>
        {Object.entries(BOOK_KINDS).map(([key, label]) => (
          <Chip key={key} active={kind === key} onClick={() => setKind(key)}>{label}</Chip>
        ))}
      </div>

      {books.loading && !books.data && <Spinner />}
      <Notice error={books.error} onRetry={books.reload} />
      {books.data?.length === 0 && (
        <EmptyState icon={SearchX} title="No resources found" text="Try another search, or have Study Buddy write a guide on the topic you need.">
          <Button icon={Sparkles} onClick={() => setGenerating(true)}>Generate a study guide</Button>
        </EmptyState>
      )}
      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-3">
        {books.data?.map((book) => {
          const Icon = KIND_ICONS[book.kind] || BookText
          return (
            <Link key={book.id} to={`/library/${book.id}`} className="flex gap-4 rounded-2xl border border-line bg-surface p-4 transition-colors hover:border-brand-400">
              <span className={cx('grid h-20 w-14 shrink-0 place-items-center rounded-lg', book.is_ai_generated ? 'bg-amber-100 text-amber-800' : 'bg-brand-100 text-accent-800')}>
                <Icon className="size-6" />
              </span>
              <span className="min-w-0 flex-1">
                <span className="line-clamp-2 block font-semibold leading-snug">{book.title}</span>
                <span className="mt-0.5 block truncate text-sm text-stone-600">{book.author}</span>
                <span className="mt-2 flex flex-wrap gap-1.5">
                  <Badge tone={book.is_ai_generated ? 'sun' : 'brand'}>{book.is_ai_generated ? 'AI guide' : BOOK_KINDS[book.kind]}</Badge>
                  {book.subject && <Badge>{book.subject}</Badge>}
                  {book.level && <Badge>{book.level}</Badge>}
                </span>
              </span>
            </Link>
          )
        })}
      </div>

      <GenerateModal open={generating} onClose={() => setGenerating(false)} seed={query} />
    </div>
  )
}

function GenerateModal({ open, onClose, seed }) {
  const navigate = useNavigate()
  const [mode, setMode] = useState('study_guide')
  const [form, setForm] = useState({ title: '', author: '', subject: '' })
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(null)
  const isSummary = mode === 'book_summary'
  const title = form.title || seed

  const submit = async (e) => {
    e.preventDefault()
    setBusy(true)
    setError(null)
    try {
      const book = await api.post('/library/generate', { ...form, title: title.trim(), mode })
      navigate(`/library/${book.id}`)
    } catch (err) {
      setError(err)
      setBusy(false)
    }
  }
  const field = (name) => ({ value: form[name], onChange: (e) => setForm((f) => ({ ...f, [name]: e.target.value })) })

  return (
    <Modal open={open} onClose={busy ? () => {} : onClose} title="Generate with AI">
      <form onSubmit={submit} className="space-y-4">
        <div className="grid grid-cols-2 gap-2">
          {[['study_guide', 'Study guide', 'On any topic'], ['book_summary', 'Book summary', 'For a textbook or novel']].map(([key, label, hint]) => (
            <button
              key={key}
              type="button"
              aria-pressed={mode === key}
              onClick={() => setMode(key)}
              className={cx('rounded-xl border-2 p-3 text-left', mode === key ? 'border-brand-600 bg-brand-50' : 'border-line')}
            >
              <span className="block text-sm font-semibold">{label}</span>
              <span className="block text-xs text-stone-600">{hint}</span>
            </button>
          ))}
        </div>
        <Field label={isSummary ? 'Book title' : 'Topic'}>
          <input
            className={inputCls} required minLength={2} maxLength={200}
            placeholder={isSummary ? 'e.g. The Lion and the Jewel' : 'e.g. Photosynthesis, Law of Contract, Fractions'}
            value={title} onChange={(e) => setForm((f) => ({ ...f, title: e.target.value }))}
          />
        </Field>
        {isSummary && (
          <Field label="Author" hint="Optional, but it helps the AI find the right book">
            <input className={inputCls} maxLength={200} {...field('author')} />
          </Field>
        )}
        <Field label="Subject / course" hint="Optional">
          <input className={inputCls} maxLength={120} placeholder="e.g. Biology" {...field('subject')} />
        </Field>
        <p className="text-xs text-stone-500">
          The guide is written for your level and saved to the library. AI summaries can contain mistakes, so check key facts against your textbook.
        </p>
        <Notice error={error} />
        <div className="flex justify-end gap-2">
          <Button variant="ghost" onClick={onClose} disabled={busy}>Cancel</Button>
          <Button type="submit" icon={Sparkles} loading={busy}>{busy ? 'Writing…' : 'Generate'}</Button>
        </div>
      </form>
    </Modal>
  )
}
