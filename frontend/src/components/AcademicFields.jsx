import { Baby, Building2, School } from 'lucide-react'
import { INSTITUTION_TYPES, SEMESTERS, SSS_TRACKS, levelsFor } from '../lib/constants'
import { Chip, Field, cx, inputCls } from './ui'

const TIER_ICONS = { primary: Baby, secondary: School, tertiary: Building2 }

export function academicComplete(p) {
  if (!p.tier || !p.class_level) return false
  if (p.tier === 'secondary') return p.class_level.startsWith('JSS') || Boolean(p.track)
  if (p.tier === 'tertiary') return Boolean(p.institution_type && p.department?.trim())
  return true
}

export function TierPicker({ tiers, value, onChange }) {
  return (
    <div className="grid gap-3 sm:grid-cols-3">
      {tiers.map((tier) => {
        const Icon = TIER_ICONS[tier.key] || School
        const active = value === tier.key
        return (
          <button
            key={tier.key}
            type="button"
            aria-pressed={active}
            onClick={() => onChange(tier.key)}
            className={cx(
              'rounded-2xl border-2 p-4 text-left transition-colors',
              active ? 'border-brand-600 bg-brand-50' : 'border-line bg-surface hover:border-brand-300',
            )}
          >
            <Icon className={cx('size-6', active ? 'text-accent-700' : 'text-stone-500')} />
            <span className="mt-3 block font-semibold">{tier.name}</span>
            <span className="mt-1 block text-xs leading-relaxed text-stone-600">{tier.description}</span>
          </button>
        )
      })}
    </div>
  )
}

/** Class / track / institution fields for whichever tier is selected. */
export default function AcademicFields({ tiers, value, onChange }) {
  const tier = tiers.find((t) => t.key === value.tier)
  if (!tier) return null
  const set = (changes) => onChange({ ...value, ...changes })

  if (tier.key === 'primary') {
    return (
      <Field label="Which class are you in?">
        <div className="flex flex-wrap gap-2">
          {tier.levels.map((level) => (
            <Chip key={level} active={value.class_level === level} onClick={() => set({ class_level: level })}>
              {level}
            </Chip>
          ))}
        </div>
      </Field>
    )
  }

  if (tier.key === 'secondary') {
    const isSenior = value.class_level?.startsWith('SSS')
    return (
      <div className="space-y-6">
        <Field label="Which class are you in?">
          <div className="flex flex-wrap gap-2">
            {tier.levels.map((level) => (
              <Chip key={level} active={value.class_level === level} onClick={() => set({ class_level: level })}>
                {level}
              </Chip>
            ))}
          </div>
        </Field>
        {isSenior && (
          <Field label="Which track are you in?">
            <div className="grid gap-2 sm:grid-cols-3">
              {SSS_TRACKS.map((track) => (
                <button
                  key={track.name}
                  type="button"
                  aria-pressed={value.track === track.name}
                  onClick={() => set({ track: track.name })}
                  className={cx(
                    'rounded-xl border-2 p-3 text-left',
                    value.track === track.name ? 'border-brand-600 bg-brand-50' : 'border-line bg-surface hover:border-brand-300',
                  )}
                >
                  <span className="block text-sm font-semibold">{track.name}</span>
                  <span className="mt-0.5 block text-xs text-stone-600">{track.hint}</span>
                </button>
              ))}
            </div>
          </Field>
        )}
      </div>
    )
  }

  // Tertiary
  const departments = tier.groups.filter((g) => g.kind === 'department')
  const faculties = [...new Set(departments.map((d) => d.faculty).filter(Boolean))]
  const inFaculty = departments.filter((d) => d.faculty === value.faculty)
  const departmentOptions = inFaculty.length ? inFaculty : departments
  const levels = levelsFor(value.institution_type, tier.levels)

  const pickDepartment = (name) => {
    const match = departments.find((d) => d.name.toLowerCase() === name.trim().toLowerCase())
    set({ department: name, ...(match && !value.faculty ? { faculty: match.faculty } : {}) })
  }

  return (
    <div className="space-y-5">
      <Field label="Type of institution">
        <div className="flex flex-wrap gap-2">
          {INSTITUTION_TYPES.map((type) => (
            <Chip
              key={type}
              active={value.institution_type === type}
              onClick={() =>
                set({
                  institution_type: type,
                  class_level: levelsFor(type, tier.levels).includes(value.class_level) ? value.class_level : '',
                })
              }
            >
              {type}
            </Chip>
          ))}
        </div>
      </Field>
      <Field label="Name of institution" hint="Optional, e.g. University of Lagos, Yabatech, FCE Zaria">
        <input className={inputCls} value={value.institution || ''} maxLength={160} onChange={(e) => set({ institution: e.target.value })} />
      </Field>
      <div className="grid gap-5 sm:grid-cols-2">
        <Field label="Faculty / School" hint="Pick from the list or type your own">
          <input className={inputCls} list="faculty-options" value={value.faculty || ''} maxLength={120} onChange={(e) => set({ faculty: e.target.value })} />
          <datalist id="faculty-options">
            {faculties.map((f) => <option key={f} value={f} />)}
          </datalist>
        </Field>
        <Field label="Department / Course of study" hint="Not listed? Type it and the AI will build your course list">
          <input className={inputCls} list="department-options" value={value.department || ''} maxLength={120} onChange={(e) => pickDepartment(e.target.value)} />
          <datalist id="department-options">
            {departmentOptions.map((d) => <option key={d.id} value={d.name} />)}
          </datalist>
        </Field>
      </div>
      {value.institution_type && (
        <div className="grid gap-5 sm:grid-cols-2">
          <Field label="Level">
            <div className="flex flex-wrap gap-2">
              {levels.map((level) => (
                <Chip key={level} active={value.class_level === level} onClick={() => set({ class_level: level })}>
                  {level}
                </Chip>
              ))}
            </div>
          </Field>
          <Field label="Current semester">
            <div className="flex flex-wrap gap-2">
              {SEMESTERS.map((s) => (
                <Chip key={s} active={value.semester === s} onClick={() => set({ semester: s })}>
                  {s}
                </Chip>
              ))}
            </div>
          </Field>
        </div>
      )}
    </div>
  )
}
