import { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { Check, LogOut, Save } from 'lucide-react'
import AcademicFields, { TierPicker, academicComplete } from '../components/AcademicFields'
import { Button, Card, Chip, Field, Notice, PageHeader, Spinner, inputCls } from '../components/ui'
import { api, parseDate } from '../lib/api'
import { useAuth } from '../lib/auth'
import { GOALS, STUDY_STYLES, describeProfile } from '../lib/constants'
import { useCurriculum, useLoad } from '../lib/hooks'
import { toggle } from './Onboarding'

export default function Profile() {
  const { user, saveProfile, logout } = useAuth()
  const navigate = useNavigate()
  const { data: tiers, error: loadError, loading } = useCurriculum()
  const stats = useLoad(() => api.get('/profile/stats'))
  const [form, setForm] = useState({ full_name: user.full_name, ...user.profile })
  const [state, setState] = useState({ saving: false, saved: false, error: null })

  const change = (next) => {
    setForm(next)
    setState({ saving: false, saved: false, error: null })
  }
  const pickTier = (tier) =>
    form.tier !== tier && change({ ...form, tier, class_level: '', track: '', goals: [] })

  const save = async () => {
    setState({ saving: true, saved: false, error: null })
    try {
      const { onboarded, ...changes } = form
      await saveProfile(changes)
      setState({ saving: false, saved: true, error: null })
    } catch (error) {
      setState({ saving: false, saved: false, error })
    }
  }

  const s = stats.data
  const figures = [
    ['Day streak', s?.streak_days], ['Days active', s?.active_days], ['Lessons studied', s?.lessons_studied],
    ['Notes written', s?.notes], ['Questions asked', s?.questions_asked], ['AI requests', s?.ai_requests],
  ]
  const joined = parseDate(user.created_at)?.toLocaleDateString('en-NG', { month: 'long', year: 'numeric' })

  return (
    <div className="mx-auto max-w-3xl">
      <PageHeader title="Your profile" subtitle="Study Buddy uses these details to pick your subjects and pitch every answer at your level.">
        <Button variant="secondary" icon={LogOut} onClick={async () => { await logout(); navigate('/login') }}>Log out</Button>
      </PageHeader>

      <Card className="mb-5 flex flex-wrap items-center gap-4 p-5">
        <span className="grid size-14 shrink-0 place-items-center rounded-full bg-brand-100 font-display text-2xl font-bold text-accent-800">
          {(user.full_name || user.username).charAt(0).toUpperCase()}
        </span>
        <div className="min-w-0 flex-1">
          <p className="truncate text-lg font-semibold">{user.full_name || user.username}</p>
          <p className="truncate text-sm text-stone-600">@{user.username} · {user.email}</p>
          <p className="text-sm font-medium text-accent-700">{describeProfile(user.profile)} · Joined {joined}</p>
        </div>
      </Card>

      <section className="mb-5" aria-label="Study stats">
        <div className="grid grid-cols-3 gap-3 sm:grid-cols-6">
          {figures.map(([label, value]) => (
            <Card key={label} className="p-3 text-center">
              <p className="text-xl font-bold tabular-nums">{value ?? '–'}</p>
              <p className="text-[11px] font-medium leading-tight text-stone-600">{label}</p>
            </Card>
          ))}
        </div>
      </section>

      {loading && <Spinner />}
      <Notice error={loadError} />
      {tiers && (
        <Card className="space-y-8 p-5 sm:p-8">
          <Field label="Full name">
            <input className={inputCls} maxLength={120} value={form.full_name} onChange={(e) => change({ ...form, full_name: e.target.value })} />
          </Field>

          <div>
            <h2 className="mb-3 font-display text-lg font-semibold">Academic details</h2>
            <TierPicker tiers={tiers} value={form.tier} onChange={pickTier} />
            <div className="mt-6">
              <AcademicFields tiers={tiers} value={form} onChange={change} />
            </div>
          </div>

          <div>
            <h2 className="mb-3 font-display text-lg font-semibold">Learning goals</h2>
            <div className="flex flex-wrap gap-2">
              {[...new Set([...(GOALS[form.tier] || []), ...form.goals])].map((goal) => (
                <Chip key={goal} active={form.goals.includes(goal)} onClick={() => change({ ...form, goals: toggle(form.goals, goal) })}>{goal}</Chip>
              ))}
            </div>
          </div>

          <div>
            <h2 className="mb-3 font-display text-lg font-semibold">Preferred study style</h2>
            <div className="flex flex-wrap gap-2">
              {STUDY_STYLES.map(({ label }) => (
                <Chip key={label} active={form.study_styles.includes(label)} onClick={() => change({ ...form, study_styles: toggle(form.study_styles, label) })}>{label}</Chip>
              ))}
            </div>
          </div>

          <Notice error={state.error} />
          <div className="flex items-center gap-3 border-t border-line pt-5">
            <Button icon={Save} loading={state.saving} disabled={!academicComplete(form)} onClick={save}>Save changes</Button>
            {state.saved && <span className="flex items-center gap-1.5 text-sm font-medium text-accent-700"><Check className="size-4" /> Profile updated</span>}
            {!academicComplete(form) && <span className="text-sm text-stone-500">Complete your academic details to save.</span>}
          </div>
        </Card>
      )}
    </div>
  )
}
