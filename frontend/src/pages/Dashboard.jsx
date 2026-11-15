import { useState } from 'react'
import { Link } from 'react-router-dom'
import { BookOpen, Flame, Library, MessageCircle, NotebookPen, Sparkles, Target } from 'lucide-react'
import SubjectCard from '../components/SubjectCard'
import { Button, Card, EmptyState, Notice, Spinner } from '../components/ui'
import { api, timeAgo } from '../lib/api'
import { useAuth } from '../lib/auth'
import { describeProfile } from '../lib/constants'
import { useLoad } from '../lib/hooks'

function greeting() {
  const hour = new Date().getHours()
  return hour < 12 ? 'Good morning' : hour < 17 ? 'Good afternoon' : 'Good evening'
}

export default function Dashboard() {
  const { user } = useAuth()
  const profile = user.profile
  const rec = useLoad(() => api.get('/curriculum/recommended'))
  const stats = useLoad(() => api.get('/profile/stats'))
  const notes = useLoad(() => api.get('/notes'))
  const threads = useLoad(() => api.get('/chat/threads'))
  const health = useLoad(() => api.get('/health'))
  const [suggesting, setSuggesting] = useState(false)
  const [suggestError, setSuggestError] = useState(null)

  const suggest = async () => {
    setSuggesting(true)
    setSuggestError(null)
    try {
      rec.setData(await api.post('/curriculum/suggest'))
    } catch (err) {
      setSuggestError(err)
    } finally {
      setSuggesting(false)
    }
  }

  const s = stats.data
  const tiles = [
    { icon: Flame, label: 'Day streak', value: s?.streak_days },
    { icon: BookOpen, label: 'Lessons studied', value: s?.lessons_studied },
    { icon: NotebookPen, label: 'Notes written', value: s?.notes },
    { icon: MessageCircle, label: 'Questions asked', value: s?.questions_asked },
  ]
  const subjects = rec.data?.subjects ?? []
  const heading = profile.tier === 'tertiary' ? 'Your courses' : 'Your subjects'

  return (
    <div className="space-y-8">
      <header>
        <p className="text-sm font-semibold text-accent-700">{describeProfile(profile)}</p>
        <h1 className="mt-1 font-display text-3xl font-semibold tracking-tight">
          {greeting()}, {(user.full_name || user.username).split(' ')[0]}
        </h1>
        {profile.goals.length > 0 && (
          <p className="mt-2 flex flex-wrap items-center gap-x-2 gap-y-1 text-sm text-stone-600">
            <Target className="size-4 text-accent-600" />
            Working towards: {profile.goals.join(', ')}
          </p>
        )}
      </header>

      {health.data && !health.data.ai_configured && (
        <Notice error={{ message: 'AI features are switched off because no Groq API key is set.', code: 'ai_not_configured' }} />
      )}

      <section className="grid grid-cols-2 gap-3 lg:grid-cols-4" aria-label="Your study stats">
        {tiles.map(({ icon: Icon, label, value }) => (
          <Card key={label} className="p-4">
            <Icon className="size-5 text-accent-600" />
            <p className="mt-3 text-2xl font-bold tabular-nums">{value ?? '–'}</p>
            <p className="text-sm text-stone-600">{label}</p>
          </Card>
        ))}
      </section>

      <section>
        <div className="mb-3 flex items-end justify-between gap-3">
          <div>
            <h2 className="font-display text-xl font-semibold">{heading}</h2>
            <p className="text-sm text-stone-600">Picked for {describeProfile(profile)}. Open one to get lesson notes and a quiz.</p>
          </div>
          <Link to="/learn" className="shrink-0 text-sm font-semibold text-accent-700 hover:underline">Browse all</Link>
        </div>

        {rec.loading && <Spinner />}
        <Notice error={rec.error} onRetry={rec.reload} />
        {rec.data?.can_suggest && (
          <Card className="mb-3 flex flex-wrap items-center justify-between gap-3 border-brand-200 bg-brand-50 p-4">
            <p className="min-w-0 flex-1 text-sm text-accent-900">
              We don't have a ready-made course list for <strong>{profile.department}</strong> at {profile.class_level} yet.
              Let the AI build one from the Nigerian minimum standards.
            </p>
            <Button icon={Sparkles} loading={suggesting} onClick={suggest}>Build my course list</Button>
          </Card>
        )}
        <Notice error={suggestError} onRetry={suggest} className="mb-3" />
        {subjects.length > 0 && (
          <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-3">
            {subjects.map((subject) => <SubjectCard key={subject.id} subject={subject} />)}
          </div>
        )}
        {rec.data && subjects.length === 0 && !rec.data.can_suggest && (
          <Card>
            <EmptyState icon={BookOpen} title="No subjects matched your profile" text="Browse the full curriculum, or update your class details.">
              <Link to="/learn"><Button>Browse curriculum</Button></Link>
              <Link to="/profile"><Button variant="secondary">Edit profile</Button></Link>
            </EmptyState>
          </Card>
        )}
      </section>

      <section className="grid gap-4 lg:grid-cols-2">
        <Recent
          title="Recent notes" to="/jotter" icon={NotebookPen} items={notes.data} loading={notes.loading}
          empty="Your jotter is empty. Write your first note."
          render={(n) => ({ key: n.id, to: `/jotter?note=${n.id}`, title: n.title, meta: [n.subject, timeAgo(n.updated_at)] })}
        />
        <Recent
          title="Recent chats" to="/chat" icon={MessageCircle} items={threads.data} loading={threads.loading}
          empty="Ask Study Buddy your first question."
          render={(t) => ({ key: t.id, to: `/chat?thread=${t.id}`, title: t.title, meta: [t.subject || 'General', timeAgo(t.updated_at)] })}
        />
      </section>

      <Link to="/library" className="flex items-center gap-4 rounded-2xl bg-brand-800 p-5 text-white transition-colors hover:bg-brand-900">
        <span className="grid size-11 shrink-0 place-items-center rounded-xl bg-white/10"><Library className="size-5" /></span>
        <span className="min-w-0 flex-1">
          <span className="block font-semibold">Visit the e-library</span>
          <span className="block text-sm text-accent-100">Textbooks, past questions and AI study guides for your level.</span>
        </span>
      </Link>
    </div>
  )
}

function Recent({ title, to, icon: Icon, items, loading, empty, render }) {
  return (
    <Card className="p-5">
      <div className="mb-3 flex items-center justify-between">
        <h2 className="flex items-center gap-2 font-display text-lg font-semibold"><Icon className="size-4 text-accent-600" />{title}</h2>
        <Link to={to} className="text-sm font-semibold text-accent-700 hover:underline">Open</Link>
      </div>
      {loading && <Spinner className="py-4" />}
      {items?.length === 0 && <p className="py-3 text-sm text-stone-500">{empty}</p>}
      <ul className="divide-y divide-line">
        {items?.slice(0, 4).map((item) => {
          const row = render(item)
          return (
            <li key={row.key}>
              <Link to={row.to} className="flex items-center justify-between gap-3 py-2.5 hover:text-accent-800">
                <span className="truncate text-sm font-medium">{row.title}</span>
                <span className="shrink-0 text-xs text-stone-500">{row.meta.filter(Boolean).join(' · ')}</span>
              </Link>
            </li>
          )
        })}
      </ul>
    </Card>
  )
}
