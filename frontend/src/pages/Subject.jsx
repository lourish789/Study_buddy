import { useCallback, useEffect, useState } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import {
  ArrowLeft, BookOpen, Check, Lightbulb, ListChecks, MapPin, MessageCircle, NotebookPen, RefreshCw, Sparkles, Target,
} from 'lucide-react'
import Quiz from '../components/Quiz'
import { Badge, Button, Card, Chip, EmptyState, Md, Notice, Spinner, cx, inputCls } from '../components/ui'
import { api, scrollWorkspaceTop } from '../lib/api'
import { useLoad } from '../lib/hooks'
import { useOpenTask } from '../lib/tasks'

/** Turns a lesson into Markdown so it can be saved to the Jotter. */
function lessonToMarkdown(lesson) {
  const lines = [`# ${lesson.title}`, '', lesson.overview, '']
  lesson.sections.forEach((s) => lines.push(`## ${s.heading}`, '', s.content, ''))
  if (lesson.key_concepts.length) {
    lines.push('## Key concepts', '')
    lesson.key_concepts.forEach((k) => lines.push(`- **${k.term}**: ${k.definition}`))
    lines.push('')
  }
  if (lesson.nigerian_examples.length) {
    lines.push('## Examples', '')
    lesson.nigerian_examples.forEach((e) => lines.push(`**${e.title}**`, '', e.explanation, ''))
  }
  if (lesson.summary) lines.push('## Summary', '', lesson.summary, '')
  if (lesson.exam_tips.length) {
    lines.push('## Exam tips', '')
    lesson.exam_tips.forEach((t) => lines.push(`- ${t}`))
  }
  return lines.join('\n')
}

export default function Subject() {
  const { subjectId } = useParams()
  const navigate = useNavigate()
  const subject = useLoad(() => api.get(`/subjects/${subjectId}`), [subjectId])
  const [level, setLevel] = useState('')
  const [topics, setTopics] = useState({ items: null, loading: false, error: null })
  const [topic, setTopic] = useState('')
  const [lesson, setLesson] = useState({ data: null, loading: false, error: null })
  const [custom, setCustom] = useState('')
  const [saved, setSaved] = useState(false)

  const info = subject.data
  const label = info ? `${info.code ? `${info.code} ` : ''}${info.name}` : ''
  useOpenTask(info && { key: `lesson-${info.id}`, kind: 'lesson', label, to: `/learn/${info.id}` })

  useEffect(() => {
    if (info) setLevel(info.default_level)
  }, [info])

  const loadTopics = useCallback(async (refresh = false) => {
    setTopics((t) => ({ ...t, loading: true, error: null }))
    try {
      const res = await api.post(`/subjects/${subjectId}/topics`, { level, refresh })
      setTopics({ items: res.topics, loading: false, error: null })
    } catch (error) {
      setTopics({ items: null, loading: false, error })
    }
  }, [subjectId, level])

  useEffect(() => {
    if (!info || !level) return
    setTopic('')
    setLesson({ data: null, loading: false, error: null })
    loadTopics()
  }, [info, level, loadTopics])

  const openLesson = async (title, refresh = false) => {
    setTopic(title)
    setSaved(false)
    setLesson({ data: null, loading: true, error: null })
    scrollWorkspaceTop()
    try {
      const res = await api.post(`/subjects/${subjectId}/lesson`, { topic: title, level, refresh })
      setLesson({ data: res.lesson, loading: false, error: null })
    } catch (error) {
      setLesson({ data: null, loading: false, error })
    }
  }

  const saveToJotter = async () => {
    await api.post('/notes', { title: lesson.data.title, subject: info.name, content: lessonToMarkdown(lesson.data) })
    setSaved(true)
  }

  const askAbout = () =>
    navigate('/chat', { state: { subject: label, draft: topic ? `I am studying "${topic}" in ${info.name}. ` : '' } })

  if (subject.loading) return <Spinner label="Opening subject…" />
  if (subject.error) return <Notice error={subject.error} onRetry={subject.reload} />

  const data = lesson.data
  return (
    <div>
      <Link to="/learn" className="mb-4 inline-flex items-center gap-1.5 text-sm font-semibold text-stone-600 hover:text-accent-800">
        <ArrowLeft className="size-4" /> Curriculum
      </Link>
      <div className="mb-6">
        <div className="mb-2 flex flex-wrap gap-1.5">
          <Badge tone="brand">{info.group_name}</Badge>
          {info.semester && <Badge>{info.semester} semester</Badge>}
        </div>
        <h1 className="font-display text-2xl font-semibold tracking-tight sm:text-3xl">{label}</h1>
        {info.description && <p className="mt-1 max-w-3xl text-sm text-stone-600">{info.description}</p>}
        {info.levels.length > 1 && (
          <div className="mt-4 flex flex-wrap gap-2">
            {info.levels.map((l) => <Chip key={l} active={l === level} onClick={() => setLevel(l)}>{l}</Chip>)}
          </div>
        )}
      </div>

      <div className="grid items-start gap-6 lg:grid-cols-[19rem_1fr]">
        {/* Topic list: hidden on mobile while a lesson is open */}
        <Card className={cx('p-4 lg:sticky lg:top-6', topic && 'hidden lg:block')}>
          <div className="mb-3 flex items-center justify-between">
            <h2 className="font-semibold">Topics{level ? ` · ${level}` : ''}</h2>
            {topics.items && (
              <button onClick={() => loadTopics(true)} title="Regenerate topic list" aria-label="Regenerate topic list" className="rounded-lg p-1.5 text-stone-500 hover:bg-stone-100">
                <RefreshCw className="size-4" />
              </button>
            )}
          </div>
          {topics.loading && <Spinner label="Building your syllabus…" className="py-6" />}
          <Notice error={topics.error} onRetry={() => loadTopics()} />
          <ol className="space-y-1">
            {topics.items?.map((t, i) => (
              <li key={t.title}>
                <button
                  onClick={() => openLesson(t.title)}
                  className={cx(
                    'flex w-full gap-3 rounded-xl px-3 py-2.5 text-left transition-colors',
                    topic === t.title ? 'bg-brand-50 text-accent-900' : 'hover:bg-stone-100',
                  )}
                >
                  <span className="mt-0.5 text-xs font-bold tabular-nums text-accent-700">{String(i + 1).padStart(2, '0')}</span>
                  <span className="min-w-0">
                    <span className="block text-sm font-semibold leading-snug">{t.title}</span>
                    {t.description && <span className="mt-0.5 line-clamp-2 block text-xs text-stone-600">{t.description}</span>}
                  </span>
                </button>
              </li>
            ))}
          </ol>
          <form
            className="mt-4 border-t border-line pt-4"
            onSubmit={(e) => { e.preventDefault(); if (custom.trim().length > 1) { openLesson(custom.trim()); setCustom('') } }}
          >
            <label className="mb-1.5 block text-xs font-semibold text-stone-600" htmlFor="custom-topic">Study any other topic</label>
            <div className="flex gap-2">
              <input id="custom-topic" className={inputCls} placeholder="e.g. Quadratic equations" value={custom} maxLength={200} onChange={(e) => setCustom(e.target.value)} />
              <Button type="submit" variant="soft" icon={Sparkles} aria-label="Generate lesson" />
            </div>
          </form>
        </Card>

        <div className="min-w-0">
          {topic && (
            <button onClick={() => setTopic('')} className="mb-3 inline-flex items-center gap-1.5 text-sm font-semibold text-accent-700 lg:hidden">
              <ArrowLeft className="size-4" /> All topics
            </button>
          )}
          {!topic && (
            <Card className="hidden lg:block">
              <EmptyState icon={BookOpen} title="Pick a topic to start" text="Study Buddy will write a lesson note with Nigerian examples and a 5-question quiz for you." />
            </Card>
          )}
          {lesson.loading && (
            <Card><Spinner label={`Writing your lesson on “${topic}”… this takes a few seconds.`} className="py-16" /></Card>
          )}
          {lesson.error && <Notice error={lesson.error} onRetry={() => openLesson(topic)} />}

          {data && (
            <article className="space-y-6">
              <Card className="p-5 sm:p-8">
                <h2 className="font-display text-2xl font-semibold leading-tight">{data.title}</h2>
                {data.overview && <p className="mt-3 text-[1.04rem] leading-relaxed text-stone-700">{data.overview}</p>}
                {data.objectives.length > 0 && (
                  <div className="mt-5 rounded-xl bg-brand-50 p-4">
                    <h3 className="mb-2 flex items-center gap-2 text-sm font-bold text-accent-900"><Target className="size-4" /> By the end you should be able to</h3>
                    <ul className="space-y-1.5 text-sm text-accent-950">
                      {data.objectives.map((o) => (
                        <li key={o} className="flex gap-2"><Check className="mt-0.5 size-4 shrink-0 text-accent-600" />{o}</li>
                      ))}
                    </ul>
                  </div>
                )}
                {data.sections.map((s, i) => (
                  <section key={i} className="mt-7">
                    {s.heading && <h3 className="mb-2 font-display text-xl font-semibold text-accent-900">{s.heading}</h3>}
                    <Md reading>{s.content}</Md>
                  </section>
                ))}
              </Card>

              {data.key_concepts.length > 0 && (
                <section>
                  <h3 className="mb-3 flex items-center gap-2 font-display text-lg font-semibold"><Lightbulb className="size-5 text-sun" /> Key concepts</h3>
                  <dl className="grid gap-3 sm:grid-cols-2">
                    {data.key_concepts.map((k) => (
                      <Card key={k.term} className="p-4">
                        <dt className="font-semibold text-accent-900">{k.term}</dt>
                        <dd className="mt-1 text-sm leading-relaxed text-stone-700">{k.definition}</dd>
                      </Card>
                    ))}
                  </dl>
                </section>
              )}

              {data.nigerian_examples.length > 0 && (
                <section>
                  <h3 className="mb-3 flex items-center gap-2 font-display text-lg font-semibold"><MapPin className="size-5 text-accent-600" /> Examples from everyday Nigeria</h3>
                  <div className="space-y-3">
                    {data.nigerian_examples.map((e, i) => (
                      <Card key={i} className="border-l-4 border-l-brand-500 p-4">
                        {e.title && <h4 className="mb-1 font-semibold">{e.title}</h4>}
                        <Md className="text-sm text-stone-700">{e.explanation}</Md>
                      </Card>
                    ))}
                  </div>
                </section>
              )}

              {data.quiz.length > 0 && (
                <section>
                  <h3 className="mb-3 flex items-center gap-2 font-display text-lg font-semibold"><ListChecks className="size-5 text-accent-600" /> Quick self-check</h3>
                  <Quiz key={data.title} questions={data.quiz} />
                </section>
              )}

              {(data.summary || data.exam_tips.length > 0) && (
                <Card className="p-5 sm:p-6">
                  {data.summary && (
                    <>
                      <h3 className="font-display text-lg font-semibold">Summary</h3>
                      <p className="mt-2 leading-relaxed text-stone-700">{data.summary}</p>
                    </>
                  )}
                  {data.exam_tips.length > 0 && (
                    <>
                      <h3 className="mt-5 font-display text-lg font-semibold">Exam tips</h3>
                      <ul className="mt-2 list-disc space-y-1.5 pl-5 text-stone-700">
                        {data.exam_tips.map((t) => <li key={t}>{t}</li>)}
                      </ul>
                    </>
                  )}
                </Card>
              )}

              <div className="flex flex-wrap gap-2">
                <Button icon={saved ? Check : NotebookPen} disabled={saved} onClick={saveToJotter}>
                  {saved ? 'Saved to Jotter' : 'Save to Jotter'}
                </Button>
                <Button variant="secondary" icon={MessageCircle} onClick={askAbout}>Ask about this topic</Button>
                <Button variant="ghost" icon={RefreshCw} onClick={() => openLesson(topic, true)}>Regenerate</Button>
              </div>
            </article>
          )}
        </div>
      </div>
    </div>
  )
}
