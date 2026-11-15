import { useState } from 'react'
import { Save } from 'lucide-react'
import { api } from '../lib/api'
import { useFeedback } from './feedback'
import { Button, inputCls } from './ui'

/** Capture a thought without leaving the current page; it lands in the Jotter. */
export default function QuickNote({ onDone }) {
  const { toast } = useFeedback()
  const [draft, setDraft] = useState({ title: '', subject: '', content: '' })
  const [busy, setBusy] = useState(false)

  const save = async (e) => {
    e.preventDefault()
    if (!draft.content.trim()) return
    setBusy(true)
    try {
      await api.post('/notes', {
        title: draft.title.trim() || draft.content.trim().split('\n')[0].slice(0, 60),
        subject: draft.subject.trim(),
        content: draft.content,
      })
      setDraft({ title: '', subject: '', content: '' })
      toast('Saved to Jotter')
      onDone?.()
    } catch (err) {
      toast(err.message, 'error')
    } finally {
      setBusy(false)
    }
  }

  return (
    <form onSubmit={save} className="space-y-2">
      <p className="text-xs font-semibold uppercase tracking-wider text-stone-500">Quick note</p>
      <input id="quick-note-title" className={inputCls} placeholder="Title (optional)" maxLength={200} value={draft.title} onChange={(e) => setDraft({ ...draft, title: e.target.value })} />
      <input id="quick-note-subject" className={inputCls} placeholder="Subject (optional)" maxLength={120} value={draft.subject} onChange={(e) => setDraft({ ...draft, subject: e.target.value })} />
      <textarea
        id="quick-note-content"
        autoFocus
        rows={4}
        className={`${inputCls} h-auto resize-none py-2`}
        placeholder="Write it down before you forget…"
        value={draft.content}
        onChange={(e) => setDraft({ ...draft, content: e.target.value })}
      />
      <Button type="submit" icon={Save} loading={busy} disabled={!draft.content.trim()} className="w-full">
        Save to Jotter
      </Button>
    </form>
  )
}
