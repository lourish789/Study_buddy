import { useEffect, useMemo, useState } from 'react'
import { Search, SearchX } from 'lucide-react'
import SubjectCard from '../components/SubjectCard'
import { Badge, Chip, EmptyState, Notice, PageHeader, Spinner, cx, inputCls } from '../components/ui'
import { useAuth } from '../lib/auth'
import { useCurriculum } from '../lib/hooks'

/** Syllabus browser: every tier, stage/track/department and subject in the curriculum. */
export default function Explore() {
  const { user } = useAuth()
  const { data: tiers, error, loading, reload } = useCurriculum()
  const [tierKey, setTierKey] = useState(user.profile.tier || 'secondary')
  const [query, setQuery] = useState('')
  const [level, setLevel] = useState('')

  useEffect(() => setLevel(''), [tierKey])

  const tier = tiers?.find((t) => t.key === tierKey) ?? tiers?.[0]
  const isTertiary = tier?.key === 'tertiary'

  const groups = useMemo(() => {
    if (!tier) return []
    const q = query.trim().toLowerCase()
    return tier.groups
      .map((group) => ({
        ...group,
        subjects: group.subjects.filter(
          (s) =>
            (!q || `${s.name} ${s.code} ${group.name} ${group.faculty}`.toLowerCase().includes(q)) &&
            (!level || !s.level || s.level === level),
        ),
      }))
      .filter((group) => group.subjects.length > 0 && (!level || isTertiary || group.levels.includes(level)))
  }, [tier, query, level, isTertiary])

  // Only offer level filters that actually have content.
  const levels = useMemo(() => {
    if (!tier) return []
    const used = new Set(tier.groups.flatMap((g) => (isTertiary ? g.subjects.map((s) => s.level) : g.levels)))
    return tier.levels.filter((l) => used.has(l))
  }, [tier, isTertiary])

  return (
    <div>
      <PageHeader title="Curriculum explorer" subtitle="Open any subject or course to get AI lesson notes, examples and a self-check quiz." />

      {loading && <Spinner label="Loading curriculum…" />}
      <Notice error={error} onRetry={reload} />

      {tier && (
        <>
          <div className="mb-4 inline-flex max-w-full gap-1 overflow-x-auto rounded-xl bg-stone-200/60 p-1">
            {tiers.map((t) => (
              <button
                key={t.key}
                onClick={() => setTierKey(t.key)}
                className={cx('whitespace-nowrap rounded-lg px-4 py-2 text-sm font-semibold', t.key === tier.key ? 'bg-surface shadow-sm' : 'text-stone-600')}
              >
                {t.name}
              </button>
            ))}
          </div>

          <div className="relative mb-3">
            <Search className="pointer-events-none absolute left-3 top-1/2 size-4 -translate-y-1/2 text-stone-400" />
            <input
              type="search"
              className={cx(inputCls, 'h-11 pl-9')}
              placeholder={isTertiary ? 'Search courses, codes or departments…' : 'Search subjects…'}
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
          </div>
          <div className="mb-6 flex flex-wrap gap-2">
            <Chip active={!level} onClick={() => setLevel('')}>All levels</Chip>
            {levels.map((l) => <Chip key={l} active={level === l} onClick={() => setLevel(l)}>{l}</Chip>)}
          </div>

          <div className="space-y-8">
            {groups.map((group) => (
              <section key={group.id}>
                <div className="mb-3 flex flex-wrap items-baseline gap-x-3 gap-y-1">
                  <h2 className="font-display text-xl font-semibold">{group.name}</h2>
                  {group.faculty && <span className="text-sm text-stone-500">{group.faculty}</span>}
                  <Badge>{group.subjects.length} {isTertiary ? 'courses' : 'subjects'}</Badge>
                </div>
                <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-3">
                  {group.subjects.map((s) => <SubjectCard key={s.id} subject={s} groupName="" />)}
                </div>
              </section>
            ))}
            {groups.length === 0 && (
              <EmptyState icon={SearchX} title="Nothing matches" text="Try a different search word or clear the level filter." />
            )}
          </div>
        </>
      )}
    </div>
  )
}
