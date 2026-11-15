import { useEffect, useMemo, useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import {
  BookOpen, CornerDownLeft, House, Library, MessageCircle, Moon, NotebookPen, Plus, Search, ShieldCheck, Timer, UserRound,
} from 'lucide-react'
import { api } from '../lib/api'
import { useFocus } from '../lib/focus'
import { useTheme } from '../lib/theme'
import { cx } from './ui'

const PAGES = [
  { label: 'Home', to: '/', icon: House },
  { label: 'Learn: curriculum explorer', to: '/learn', icon: BookOpen },
  { label: 'E-Library', to: '/library', icon: Library },
  { label: 'Jotter', to: '/jotter', icon: NotebookPen },
  { label: 'Ask Study Buddy', to: '/chat', icon: MessageCircle },
  { label: 'Profile', to: '/profile', icon: UserRound },
  { label: 'Admin view', to: '/admin', icon: ShieldCheck },
]

/** Ctrl+K search across pages, quick actions, subjects/courses and the student's notes. */
export default function CommandPalette({ open, onClose }) {
  const navigate = useNavigate()
  const { cycle } = useTheme()
  const focus = useFocus()
  const [query, setQuery] = useState('')
  const [index, setIndex] = useState(0)
  const [data, setData] = useState({ subjects: [], notes: [] })
  const input = useRef(null)
  const list = useRef(null)

  useEffect(() => {
    if (!open) return
    setQuery('')
    setIndex(0)
    requestAnimationFrame(() => input.current?.focus())
    Promise.all([api.get('/curriculum'), api.get('/notes')])
      .then(([tiers, notes]) =>
        setData({
          subjects: tiers.flatMap((t) => t.groups.flatMap((g) => g.subjects.map((s) => ({ ...s, group: g.name, tier: t.name })))),
          notes,
        }),
      )
      .catch(() => {})
  }, [open])

  const items = useMemo(() => {
    const q = query.trim().toLowerCase()
    const match = (text) => !q || text.toLowerCase().includes(q)
    const pages = PAGES.filter((p) => match(p.label)).map((p) => ({ ...p, group: 'Go to', run: () => navigate(p.to) }))
    const actions = [
      { label: 'New note', icon: Plus, run: () => navigate('/jotter', { state: { create: Date.now() } }) },
      { label: 'New chat with Study Buddy', icon: MessageCircle, run: () => navigate('/chat', { state: { fresh: Date.now() } }) },
      { label: focus.running ? 'Pause focus timer' : 'Start focus timer', icon: Timer, run: () => (focus.running ? focus.pause() : focus.start()) },
      { label: 'Switch theme (system, light, dark)', icon: Moon, run: cycle },
    ]
      .filter((a) => match(a.label))
      .map((a) => ({ ...a, group: 'Actions' }))
    if (!q) return [...pages, ...actions]

    const subjects = data.subjects
      .filter((s) => match(`${s.code} ${s.name} ${s.group}`))
      .slice(0, 8)
      .map((s) => ({
        label: `${s.code ? `${s.code} ` : ''}${s.name}`,
        hint: `${s.tier} · ${s.group}${s.level ? ` · ${s.level}` : ''}`,
        icon: BookOpen,
        group: 'Subjects & courses',
        run: () => navigate(`/learn/${s.id}`),
      }))
    const notes = data.notes
      .filter((n) => match(`${n.title} ${n.subject} ${n.content}`))
      .slice(0, 5)
      .map((n) => ({ label: n.title, hint: n.subject, icon: NotebookPen, group: 'Your notes', run: () => navigate(`/jotter?note=${n.id}`) }))
    return [...pages, ...actions, ...subjects, ...notes]
  }, [query, data, focus, cycle, navigate])

  useEffect(() => setIndex(0), [query])
  useEffect(() => {
    list.current?.querySelector(`[data-index="${index}"]`)?.scrollIntoView({ block: 'nearest' })
  }, [index])

  if (!open) return null

  const run = (item) => {
    onClose()
    item.run()
  }

  const onKeyDown = (e) => {
    if (e.key === 'ArrowDown') {
      e.preventDefault()
      setIndex((i) => Math.min(items.length - 1, i + 1))
    } else if (e.key === 'ArrowUp') {
      e.preventDefault()
      setIndex((i) => Math.max(0, i - 1))
    } else if (e.key === 'Enter' && items[index]) {
      e.preventDefault()
      run(items[index])
    } else if (e.key === 'Escape') {
      onClose()
    }
  }

  let lastGroup = null
  return (
    <div className="fixed inset-0 z-[60] flex items-start justify-center bg-black/50 px-4 pt-[10vh]" onMouseDown={onClose}>
      <div
        role="dialog"
        aria-modal="true"
        aria-label="Search Study Buddy"
        onMouseDown={(e) => e.stopPropagation()}
        className="flex max-h-[70vh] w-full max-w-xl flex-col overflow-hidden rounded-2xl border border-line bg-surface shadow-2xl"
      >
        <div className="flex items-center gap-3 border-b border-line px-4">
          <Search className="size-5 shrink-0 text-stone-400" />
          <input
            ref={input}
            id="command-search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={onKeyDown}
            placeholder="Search pages, subjects, courses, notes…"
            className="h-14 min-w-0 flex-1 bg-transparent text-base placeholder:text-stone-400 focus:outline-none"
            role="combobox"
            aria-expanded="true"
            aria-controls="command-results"
            aria-activedescendant={items[index] ? `command-${index}` : undefined}
          />
          <kbd className="hidden rounded border border-line px-1.5 py-0.5 text-[11px] font-semibold text-stone-500 sm:block">Esc</kbd>
        </div>
        <ul ref={list} id="command-results" role="listbox" className="overflow-y-auto p-2">
          {items.map((item, i) => {
            const heading = item.group !== lastGroup ? item.group : null
            lastGroup = item.group
            const Icon = item.icon
            return (
              <li key={`${item.group}-${item.label}-${i}`} role="presentation">
                {heading && <p className="px-3 pb-1 pt-3 text-[11px] font-semibold uppercase tracking-wider text-stone-500 first:pt-1">{heading}</p>}
                <button
                  id={`command-${i}`}
                  data-index={i}
                  role="option"
                  aria-selected={i === index}
                  onMouseMove={() => setIndex(i)}
                  onClick={() => run(item)}
                  className={cx('flex w-full items-center gap-3 rounded-xl px-3 py-2.5 text-left', i === index ? 'bg-brand-50 text-accent-900' : 'text-ink')}
                >
                  <Icon className={cx('size-4 shrink-0', i === index ? 'text-accent-700' : 'text-stone-500')} />
                  <span className="min-w-0 flex-1">
                    <span className="block truncate text-sm font-medium">{item.label}</span>
                    {item.hint && <span className="block truncate text-xs text-stone-500">{item.hint}</span>}
                  </span>
                  {i === index && <CornerDownLeft className="size-4 shrink-0 text-stone-400" />}
                </button>
              </li>
            )
          })}
          {items.length === 0 && <li className="px-3 py-8 text-center text-sm text-stone-500">Nothing matches “{query}”.</li>}
        </ul>
      </div>
    </div>
  )
}
