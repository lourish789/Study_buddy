import { Link } from 'react-router-dom'
import { ChevronRight } from 'lucide-react'
import { Badge } from './ui'

export default function SubjectCard({ subject, groupName }) {
  const group = groupName ?? subject.group_name
  return (
    <Link
      to={`/learn/${subject.id}`}
      className="group flex items-start gap-3 rounded-2xl border border-line bg-surface p-4 transition-colors hover:border-brand-400 hover:bg-brand-50/40"
    >
      <div className="min-w-0 flex-1">
        <div className="mb-1.5 flex flex-wrap items-center gap-1.5">
          {subject.code && <Badge tone="brand">{subject.code}</Badge>}
          {subject.level && <Badge>{subject.level}</Badge>}
          {subject.semester && <Badge>{subject.semester} sem.</Badge>}
          {!subject.code && group && <Badge>{group}</Badge>}
        </div>
        <h3 className="font-semibold leading-snug">{subject.name}</h3>
        {subject.description && <p className="mt-1 line-clamp-2 text-sm text-stone-600">{subject.description}</p>}
      </div>
      <ChevronRight className="mt-1 size-4 shrink-0 text-stone-400 transition-transform group-hover:translate-x-0.5 group-hover:text-accent-700" />
    </Link>
  )
}
