import { useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import { ArrowLeft, BookOpen, Check, NotebookPen, RefreshCw, Sparkles } from 'lucide-react'
import { Badge, Button, Card, EmptyState, Md, Notice, Spinner } from '../components/ui'
import { api } from '../lib/api'
import { BOOK_KINDS } from '../lib/constants'
import { useLoad } from '../lib/hooks'
import { useOpenTask } from '../lib/tasks'

/** Distraction-free reader for library content, with an AI study companion for catalogue entries. */
export default function BookReader() {
  const { bookId } = useParams()
  const { data: book, error, loading, reload, setData } = useLoad(() => api.get(`/library/${bookId}`), [bookId])
  useOpenTask(book && { key: `book-${book.id}`, kind: 'book', label: book.title, to: `/library/${book.id}` })
  const [busy, setBusy] = useState(false)
  const [aiError, setAiError] = useState(null)
  const [saved, setSaved] = useState(false)

  const generate = async () => {
    setBusy(true)
    setAiError(null)
    try {
      setData(await api.post(`/library/${bookId}/guide`))
      setSaved(false)
    } catch (err) {
      setAiError(err)
    } finally {
      setBusy(false)
    }
  }

  const saveToJotter = async () => {
    await api.post('/notes', { title: book.title, subject: book.subject, content: book.content })
    setSaved(true)
  }

  if (loading) return <Spinner label="Opening…" />
  if (error) return <Notice error={error} onRetry={reload} />

  return (
    <div className="mx-auto max-w-3xl">
      <Link to="/library" className="mb-4 inline-flex items-center gap-1.5 text-sm font-semibold text-stone-600 hover:text-accent-800">
        <ArrowLeft className="size-4" /> Library
      </Link>

      <header className="mb-6">
        <div className="mb-2 flex flex-wrap gap-1.5">
          <Badge tone={book.is_ai_generated ? 'sun' : 'brand'}>{book.is_ai_generated ? 'AI guide' : BOOK_KINDS[book.kind]}</Badge>
          {book.subject && <Badge>{book.subject}</Badge>}
          {book.level && <Badge>{book.level}</Badge>}
        </div>
        <h1 className="font-display text-2xl font-semibold leading-tight sm:text-3xl">{book.title}</h1>
        {book.author && <p className="mt-1 text-stone-600">{book.author}</p>}
        {book.description && <p className="mt-3 text-sm leading-relaxed text-stone-700">{book.description}</p>}
      </header>

      <Notice error={aiError} onRetry={generate} className="mb-4" />

      {busy ? (
        <Card><Spinner label="Writing your study companion… this takes a few seconds." className="py-16" /></Card>
      ) : book.has_content ? (
        <>
          <Card className="p-5 sm:p-10">
            {!book.is_ai_generated && book.kind !== 'study_guide' && (
              <p className="mb-6 rounded-lg bg-stone-50 px-3 py-2 text-xs text-stone-600">
                This is a study companion, not the full text of the book. Read it alongside your own copy.
              </p>
            )}
            <Md reading>{book.content}</Md>
          </Card>
          <div className="mt-4 flex flex-wrap gap-2">
            <Button icon={saved ? Check : NotebookPen} disabled={saved} onClick={saveToJotter}>
              {saved ? 'Saved to Jotter' : 'Save to Jotter'}
            </Button>
            {!book.is_ai_generated && <Button variant="ghost" icon={RefreshCw} onClick={generate}>Regenerate with AI</Button>}
          </div>
        </>
      ) : (
        <Card>
          <EmptyState
            icon={BookOpen}
            title="No in-app text for this title yet"
            text="Study Buddy can write a study companion for it: a summary of what it covers, key ideas, likely exam questions and study tips, pitched at your level."
          >
            <Button icon={Sparkles} onClick={generate}>Generate study companion</Button>
          </EmptyState>
        </Card>
      )}
    </div>
  )
}
