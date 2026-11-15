import { useState } from 'react'
import { Link, Navigate, useNavigate } from 'react-router-dom'
import { BookOpen, GraduationCap, MessageCircle, NotebookPen, ShieldCheck } from 'lucide-react'
import GoogleButton from '../components/GoogleButton'
import { Button, Field, Notice, Spinner, cx, inputCls } from '../components/ui'
import { useAuth } from '../lib/auth'

const POINTS = [
  { icon: BookOpen, text: 'Lesson notes for every subject, from Basic 1 to 600 Level' },
  { icon: MessageCircle, text: 'A tutor that explains at your level, step by step' },
  { icon: NotebookPen, text: 'A jotter that summarises and quizzes you on your own notes' },
]

export default function Login() {
  const { user, loading, login, register, loginWithGoogle } = useAuth()
  const navigate = useNavigate()
  const [mode, setMode] = useState('login')
  const [form, setForm] = useState({ full_name: '', username: '', email: '', identifier: '', password: '' })
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(null)

  if (loading) return <Spinner className="min-h-full" />
  if (user) return <Navigate to="/" replace />

  const field = (name) => ({
    id: `auth-${name}`,
    value: form[name],
    onChange: (e) => setForm((f) => ({ ...f, [name]: e.target.value })),
  })

  const run = async (action) => {
    setBusy(true)
    setError(null)
    try {
      await action()
      navigate('/')
    } catch (err) {
      setError(err)
      setBusy(false)
    }
  }

  const submit = (e) => {
    e.preventDefault()
    run(() =>
      mode === 'login'
        ? login(form.identifier.trim(), form.password)
        : register({
            full_name: form.full_name.trim(),
            username: form.username.trim(),
            email: form.email.trim(),
            password: form.password,
          }),
    )
  }

  return (
    <div className="grid min-h-full lg:grid-cols-[1.05fr_1fr]">
      <section className="relative hidden flex-col justify-between overflow-hidden bg-brand-800 p-12 text-white lg:flex">
        <div className="flex items-center gap-2.5">
          <span className="grid size-10 place-items-center rounded-xl bg-white/15">
            <GraduationCap className="size-6" />
          </span>
          <span className="font-display text-2xl font-bold">Study Buddy</span>
        </div>
        <div>
          <h1 className="max-w-md font-display text-4xl font-semibold leading-tight">
            Read smarter for school, WAEC, JAMB and your semester exams.
          </h1>
          <ul className="mt-8 space-y-4">
            {POINTS.map(({ icon: Icon, text }) => (
              <li key={text} className="flex items-center gap-3 text-accent-50">
                <span className="grid size-9 shrink-0 place-items-center rounded-lg bg-white/10">
                  <Icon className="size-[18px]" />
                </span>
                {text}
              </li>
            ))}
          </ul>
        </div>
        <p className="text-sm text-accent-200">Built around the Nigerian curriculum: Primary, Secondary and Tertiary.</p>
        <div aria-hidden className="absolute -bottom-24 -right-24 size-80 rounded-full border-[40px] border-white/5" />
      </section>

      <section className="flex flex-col justify-center px-5 py-10 sm:px-12">
        <div className="mx-auto w-full max-w-sm">
          <div className="mb-8 flex items-center gap-2.5 lg:hidden">
            <span className="grid size-9 place-items-center rounded-xl bg-brand-700 text-white">
              <GraduationCap className="size-5" />
            </span>
            <span className="font-display text-xl font-bold">Study Buddy</span>
          </div>

          <h2 className="font-display text-2xl font-semibold">
            {mode === 'login' ? 'Welcome back' : 'Create your account'}
          </h2>
          <p className="mt-1 text-sm text-stone-600">
            {mode === 'login' ? 'Log in to continue studying.' : 'It takes a minute. Then we set up your class and subjects.'}
          </p>

          <div className="mt-6 grid grid-cols-2 rounded-xl bg-stone-200/60 p-1 text-sm font-semibold">
            {[['login', 'Log in'], ['register', 'Sign up']].map(([key, label]) => (
              <button
                key={key}
                type="button"
                onClick={() => { setMode(key); setError(null) }}
                className={cx('rounded-lg py-2', mode === key ? 'bg-surface shadow-sm' : 'text-stone-600')}
              >
                {label}
              </button>
            ))}
          </div>

          <div className="mt-6">
            <GoogleButton
              disabled={busy}
              onCredential={(credential) => run(() => loginWithGoogle(credential))}
              onError={setError}
            />
          </div>
          <div className="my-5 flex items-center gap-3 text-xs font-medium text-stone-500">
            <span className="h-px flex-1 bg-line" />
            or with your email
            <span className="h-px flex-1 bg-line" />
          </div>

          <form onSubmit={submit} className="space-y-4">
            {mode === 'register' ? (
              <>
                <Field label="Full name">
                  <input className={inputCls} autoComplete="name" required maxLength={120} placeholder="Adaeze Okafor" {...field('full_name')} />
                </Field>
                <Field label="Username" hint="Letters, numbers, dots, dashes or underscores">
                  <input className={inputCls} autoComplete="username" required minLength={3} maxLength={60} pattern="[A-Za-z0-9_.\-]+" {...field('username')} />
                </Field>
                <Field label="Email">
                  <input className={inputCls} type="email" autoComplete="email" required {...field('email')} />
                </Field>
              </>
            ) : (
              <Field label="Username or email">
                <input className={inputCls} autoComplete="username" required {...field('identifier')} />
              </Field>
            )}
            <Field label="Password" hint={mode === 'register' ? 'At least 6 characters' : undefined}>
              <input
                className={inputCls}
                type="password"
                required
                minLength={mode === 'register' ? 6 : 1}
                autoComplete={mode === 'login' ? 'current-password' : 'new-password'}
                {...field('password')}
              />
            </Field>
            <Notice error={error} />
            <Button type="submit" size="lg" loading={busy} className="w-full">
              {mode === 'login' ? 'Log in' : 'Create account'}
            </Button>
          </form>

          <Button variant="soft" className="mt-3 w-full" disabled={busy} onClick={() => run(() => login('demo', 'demo1234'))}>
            Try the demo student (SSS 2 Science)
          </Button>

          <Link to="/admin" className="mt-8 flex items-center justify-center gap-2 text-sm font-medium text-stone-500 hover:text-accent-800">
            <ShieldCheck className="size-4" />
            Open Admin view
          </Link>
        </div>
      </section>
    </div>
  )
}
