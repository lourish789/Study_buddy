import { useEffect, useRef, useState } from 'react'
import { useLocation, useSearchParams } from 'react-router-dom'
import { GraduationCap, History, MessageCircle, Plus, Send, Trash2, X } from 'lucide-react'
import { useConfirmDelete } from '../components/feedback'
import { Badge, Button, Md, Notice, Spinner, cx, inputCls } from '../components/ui'
import { api, timeAgo } from '../lib/api'
import { useAuth } from '../lib/auth'
import { describeProfile } from '../lib/constants'
import { useLoad } from '../lib/hooks'
import { useOpenTask } from '../lib/tasks'

const STARTERS = {
  primary: ['Explain fractions with an example', 'Help me with my spelling words', 'What are living and non-living things?'],
  secondary: ['Explain this topic step by step: ', 'Give me 5 likely WAEC questions on ', 'What is the difference between '],
  tertiary: ['Break down this concept for my exam: ', 'Help me outline an assignment on ', 'Give me practice questions on '],
}

export default function Chat() {
  const { user } = useAuth()
  const location = useLocation()
  const [params, setParams] = useSearchParams()
  const threads = useLoad(() => api.get('/chat/threads'))
  const rec = useLoad(() => api.get('/curriculum/recommended'))
  const [threadId, setThreadId] = useState(null)
  const [messages, setMessages] = useState([])
  const [subject, setSubject] = useState('')
  const [input, setInput] = useState('')
  const [loadingThread, setLoadingThread] = useState(false)
  const [sending, setSending] = useState(false)
  const [error, setError] = useState(null)
  const [showThreads, setShowThreads] = useState(false)
  const bottom = useRef(null)
  const box = useRef(null)
  const confirmDelete = useConfirmDelete()

  const active = threads.data?.find((t) => t.id === threadId)
  useOpenTask(active && { key: `chat-${active.id}`, kind: 'chat', label: active.title, to: `/chat?thread=${active.id}` })
  const subjectOptions = [...new Set((rec.data?.subjects ?? []).map((s) => (s.code ? `${s.code} ${s.name}` : s.name)))]

  const openThread = async (id) => {
    setShowThreads(false)
    setError(null)
    setThreadId(id)
    setLoadingThread(true)
    try {
      const thread = await api.get(`/chat/threads/${id}`)
      setMessages(thread.messages)
      setSubject(thread.subject)
    } catch (err) {
      setError(err)
    } finally {
      setLoadingThread(false)
    }
  }

  const newChat = () => {
    setShowThreads(false)
    setThreadId(null)
    setMessages([])
    setSubject('')
    setError(null)
    box.current?.focus()
  }

  // Open the thread named in ?thread=ID (dashboard, taskbar and search links).
  useEffect(() => {
    const wanted = Number(params.get('thread'))
    if (wanted) {
      openThread(wanted)
      setParams({}, { replace: true })
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [params])

  // Start a fresh chat when asked to (Ask AI buttons), optionally about a subject with a drafted question.
  useEffect(() => {
    const state = location.state
    if (!state || !(state.fresh || state.subject !== undefined || state.draft)) return
    newChat()
    setSubject(state.subject || '')
    setInput(state.draft || '')
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [location.key])

  useEffect(() => {
    bottom.current?.scrollIntoView({ behavior: 'smooth', block: 'end' })
  }, [messages, sending])

  const send = async (e) => {
    e?.preventDefault()
    const content = input.trim()
    if (!content || sending) return
    setSending(true)
    setError(null)
    setInput('')
    const pending = { id: `pending-${Date.now()}`, role: 'user', content }
    setMessages((m) => [...m, pending])
    try {
      let id = threadId
      if (!id) {
        const thread = await api.post('/chat/threads', { subject })
        id = thread.id
        setThreadId(id)
        threads.setData((list) => [thread, ...(list || [])])
      }
      const res = await api.post(`/chat/threads/${id}/messages`, { content })
      setMessages((m) => [...m.filter((x) => x.id !== pending.id), res.user_message, res.assistant_message])
      threads.setData((list) => [res.thread, ...(list || []).filter((t) => t.id !== id)])
    } catch (err) {
      // Nothing was saved server-side: put the question back so it can be resent.
      setMessages((m) => m.filter((x) => x.id !== pending.id))
      setInput(content)
      setError(err)
    } finally {
      setSending(false)
    }
  }

  const removeThread = async (id) => {
    const deleted = await confirmDelete('this chat', () => api.del(`/chat/threads/${id}`))
    if (!deleted) return
    threads.setData((list) => list.filter((t) => t.id !== id))
    if (id === threadId) newChat()
  }

  const onKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) send(e)
  }

  return (
    <div className="flex h-full">
      {/* Thread list */}
      <aside
        className={cx(
          'fixed inset-0 z-40 flex-col border-r border-line bg-surface md:static md:z-auto md:flex md:w-72 md:shrink-0',
          showThreads ? 'flex' : 'hidden',
        )}
      >
        <div className="flex items-center gap-2 border-b border-line p-3">
          <Button icon={Plus} className="flex-1" onClick={newChat}>New chat</Button>
          <button aria-label="Close" onClick={() => setShowThreads(false)} className="rounded-lg p-2 text-stone-500 md:hidden"><X className="size-5" /></button>
        </div>
        <div className="flex-1 overflow-y-auto p-2">
          {threads.loading && <Spinner className="py-6" />}
          {threads.data?.length === 0 && <p className="px-3 py-6 text-center text-sm text-stone-500">Your chats will appear here.</p>}
          {threads.data?.map((t) => (
            <div key={t.id} className={cx('group flex items-center rounded-xl', t.id === threadId ? 'bg-brand-50' : 'hover:bg-stone-100')}>
              <button onClick={() => openThread(t.id)} className="min-w-0 flex-1 px-3 py-2.5 text-left">
                <span className="block truncate text-sm font-semibold">{t.title}</span>
                <span className="block truncate text-xs text-stone-500">{t.subject || 'General'} · {timeAgo(t.updated_at)}</span>
              </button>
              <button aria-label={`Delete chat ${t.title}`} onClick={() => removeThread(t.id)} className="mr-1 rounded-lg p-2 text-stone-400 hover:bg-surface hover:text-red-700 md:opacity-0 md:focus:opacity-100 md:group-hover:opacity-100">
                <Trash2 className="size-4" />
              </button>
            </div>
          ))}
        </div>
      </aside>

      {/* Conversation */}
      <section className="flex min-w-0 flex-1 flex-col">
        <header className="flex items-center gap-3 border-b border-line bg-surface px-4 py-3">
          <button aria-label="Chat history" onClick={() => setShowThreads(true)} className="rounded-lg p-2 text-stone-600 hover:bg-stone-100 md:hidden">
            <History className="size-5" />
          </button>
          <div className="min-w-0 flex-1">
            <h1 className="truncate font-display text-lg font-semibold">{active?.title || 'Ask Study Buddy'}</h1>
            <p className="truncate text-xs text-stone-500">Answers pitched for {describeProfile(user.profile)}</p>
          </div>
          {threadId ? (
            <Badge tone="brand">{subject || 'General'}</Badge>
          ) : (
            <select className={cx(inputCls, 'h-9 w-40 sm:w-56')} aria-label="Subject for this chat" value={subject} onChange={(e) => setSubject(e.target.value)}>
              <option value="">General (any subject)</option>
              {subject && !subjectOptions.includes(subject) && <option value={subject}>{subject}</option>}
              {subjectOptions.map((s) => <option key={s} value={s}>{s}</option>)}
            </select>
          )}
        </header>

        <div className="flex-1 overflow-y-auto px-4 py-5">
          <div className="mx-auto max-w-3xl space-y-5">
            {loadingThread && <Spinner />}
            {!loadingThread && messages.length === 0 && (
              <div className="flex flex-col items-center py-10 text-center">
                <span className="grid size-14 place-items-center rounded-2xl bg-brand-700 text-white"><GraduationCap className="size-7" /></span>
                <h2 className="mt-4 font-display text-2xl font-semibold">What are we studying today?</h2>
                <p className="mt-1 max-w-md text-sm text-stone-600">
                  Ask anything from your syllabus. Pick a subject above to keep this chat focused on one course.
                </p>
                <div className="mt-6 flex flex-wrap justify-center gap-2">
                  {(STARTERS[user.profile.tier] || STARTERS.secondary).map((s) => (
                    <button key={s} onClick={() => { setInput(s); box.current?.focus() }} className="rounded-full border border-line bg-surface px-4 py-2 text-sm font-medium text-stone-700 hover:border-brand-300 hover:bg-brand-50">
                      {s.trim().replace(/:$/, '')}…
                    </button>
                  ))}
                </div>
              </div>
            )}
            {messages.map((m) =>
              m.role === 'user' ? (
                <div key={m.id} className="flex justify-end">
                  <p className="max-w-[85%] whitespace-pre-wrap rounded-2xl rounded-br-md bg-brand-700 px-4 py-2.5 text-white">{m.content}</p>
                </div>
              ) : (
                <div key={m.id} className="flex gap-3">
                  <span className="mt-1 grid size-8 shrink-0 place-items-center rounded-full bg-brand-100 text-accent-800"><GraduationCap className="size-4" /></span>
                  <div className="min-w-0 flex-1 rounded-2xl rounded-tl-md border border-line bg-surface px-4 py-3"><Md>{m.content}</Md></div>
                </div>
              ),
            )}
            {sending && (
              <div className="flex gap-3" role="status" aria-label="Study Buddy is typing">
                <span className="grid size-8 shrink-0 place-items-center rounded-full bg-brand-100 text-accent-800"><GraduationCap className="size-4" /></span>
                <div className="typing rounded-2xl rounded-tl-md border border-line bg-surface px-4 py-3.5"><span /><span /><span /></div>
              </div>
            )}
            <Notice error={error} onRetry={error?.isAI ? send : undefined} />
            <div ref={bottom} />
          </div>
        </div>

        <form onSubmit={send} className="border-t border-line bg-surface px-4 py-3">
          <div className="mx-auto flex max-w-3xl items-end gap-2">
            <textarea
              ref={box}
              rows={1}
              className="max-h-40 min-h-11 flex-1 resize-none rounded-xl border border-line bg-surface px-4 py-2.5 text-[0.95rem] placeholder:text-stone-400 focus:border-brand-500 focus:outline-none focus:ring-2 focus:ring-brand-500/20 [field-sizing:content]"
              placeholder="Type your question…"
              aria-label="Your question"
              maxLength={8000}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={onKeyDown}
            />
            <Button type="submit" size="lg" className="!h-11 !px-4" icon={sending ? undefined : Send} loading={sending} disabled={!input.trim()} aria-label="Send" />
          </div>
        </form>
      </section>
    </div>
  )
}
