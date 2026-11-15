import { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { ArrowLeft, ArrowRight, Check, LogOut } from 'lucide-react'
import AcademicFields, { TierPicker, academicComplete } from '../components/AcademicFields'
import { Logo } from '../components/Layout'
import { Button, Card, Chip, Notice, Spinner, cx } from '../components/ui'
import { useAuth } from '../lib/auth'
import { GOALS, STUDY_STYLES } from '../lib/constants'
import { useCurriculum } from '../lib/hooks'

const STEPS = ['Your level', 'Your class', 'Your goals', 'How you learn']

export const toggle = (list, item) => (list.includes(item) ? list.filter((x) => x !== item) : [...list, item])

export default function Onboarding() {
  const { user, saveProfile, logout } = useAuth()
  const navigate = useNavigate()
  const { data: tiers, error: loadError, loading, reload } = useCurriculum()
  const [step, setStep] = useState(0)
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState(null)
  const [draft, setDraft] = useState({
    tier: '', class_level: '', track: '', institution_type: '', institution: '',
    faculty: '', department: '', semester: '', goals: [], study_styles: [],
  })

  const firstName = (user.full_name || user.username).split(' ')[0]
  const canContinue = [
    Boolean(draft.tier),
    academicComplete(draft),
    draft.goals.length > 0,
    draft.study_styles.length > 0,
  ][step]

  const pickTier = (tier) =>
    setDraft((d) => (d.tier === tier ? d : { ...d, tier, class_level: '', track: '', goals: [] }))

  const finish = async () => {
    setSaving(true)
    setError(null)
    try {
      await saveProfile({ ...draft, onboarded: true })
      navigate('/')
    } catch (err) {
      setError(err)
      setSaving(false)
    }
  }

  return (
    <div className="mx-auto flex min-h-full w-full max-w-2xl flex-col px-4 py-6 sm:py-10">
      <div className="flex items-center justify-between">
        <Logo />
        <Button variant="ghost" size="sm" icon={LogOut} onClick={logout}>Log out</Button>
      </div>

      <ol className="mt-8 grid grid-cols-4 gap-2" aria-label="Setup progress">
        {STEPS.map((label, i) => (
          <li key={label} aria-current={i === step ? 'step' : undefined}>
            <div className={cx('h-1.5 rounded-full', i <= step ? 'bg-brand-600' : 'bg-stone-200')} />
            <span className={cx('mt-2 hidden text-xs font-semibold sm:block', i <= step ? 'text-accent-800' : 'text-stone-400')}>
              {label}
            </span>
          </li>
        ))}
      </ol>

      <Card className="mt-6 flex-1 p-5 sm:flex-none sm:p-8">
        {loading && <Spinner label="Loading the curriculum…" />}
        {loadError && <Notice error={loadError} onRetry={reload} />}
        {tiers && (
          <>
            {step === 0 && (
              <Step title={`Welcome, ${firstName}. Where are you schooling?`} text="We use this to pick the right subjects and explain things at your level.">
                <TierPicker tiers={tiers} value={draft.tier} onChange={pickTier} />
              </Step>
            )}
            {step === 1 && (
              <Step title="Tell us about your class" text="You can change any of this later from your profile.">
                <AcademicFields tiers={tiers} value={draft} onChange={setDraft} />
              </Step>
            )}
            {step === 2 && (
              <Step title="What are you studying for?" text="Pick everything that applies.">
                <div className="flex flex-wrap gap-2">
                  {GOALS[draft.tier].map((goal) => (
                    <Chip key={goal} active={draft.goals.includes(goal)} onClick={() => setDraft((d) => ({ ...d, goals: toggle(d.goals, goal) }))}>
                      {goal}
                    </Chip>
                  ))}
                </div>
              </Step>
            )}
            {step === 3 && (
              <Step title="How do you like to learn?" text="Study Buddy will shape lessons and answers around this. Pick one or more.">
                <div className="grid gap-2 sm:grid-cols-2">
                  {STUDY_STYLES.map(({ label, hint }) => {
                    const active = draft.study_styles.includes(label)
                    return (
                      <button
                        key={label}
                        type="button"
                        aria-pressed={active}
                        onClick={() => setDraft((d) => ({ ...d, study_styles: toggle(d.study_styles, label) }))}
                        className={cx(
                          'flex items-start gap-3 rounded-xl border-2 p-3 text-left',
                          active ? 'border-brand-600 bg-brand-50' : 'border-line bg-surface hover:border-brand-300',
                        )}
                      >
                        <span className={cx('mt-0.5 grid size-5 shrink-0 place-items-center rounded-md border', active ? 'border-brand-700 bg-brand-700 text-white' : 'border-stone-300')}>
                          {active && <Check className="size-3.5" />}
                        </span>
                        <span>
                          <span className="block text-sm font-semibold">{label}</span>
                          <span className="block text-xs text-stone-600">{hint}</span>
                        </span>
                      </button>
                    )
                  })}
                </div>
              </Step>
            )}

            <Notice error={error} className="mt-6" />
            <div className="mt-8 flex justify-between gap-3">
              <Button variant="ghost" icon={ArrowLeft} className={step === 0 ? 'invisible' : ''} onClick={() => setStep(step - 1)}>
                Back
              </Button>
              {step < STEPS.length - 1 ? (
                <Button disabled={!canContinue} onClick={() => setStep(step + 1)}>
                  Continue <ArrowRight className="size-4" />
                </Button>
              ) : (
                <Button disabled={!canContinue} loading={saving} onClick={finish}>
                  Start studying
                </Button>
              )}
            </div>
          </>
        )}
      </Card>
    </div>
  )
}

function Step({ title, text, children }) {
  return (
    <div>
      <h1 className="font-display text-2xl font-semibold">{title}</h1>
      <p className="mb-6 mt-1 text-sm text-stone-600">{text}</p>
      {children}
    </div>
  )
}
