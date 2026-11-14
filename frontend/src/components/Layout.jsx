import { NavLink, Outlet, Link, useNavigate } from 'react-router-dom'
import {
  BookOpen, GraduationCap, LayoutDashboard, Library, LogOut, MessageCircle, NotebookPen, ShieldCheck, UserRound,
} from 'lucide-react'
import { useAuth } from '../lib/auth'
import { describeProfile } from '../lib/constants'
import { cx } from './ui'

const NAV = [
  { to: '/', label: 'Home', icon: LayoutDashboard, end: true },
  { to: '/learn', label: 'Learn', icon: BookOpen },
  { to: '/library', label: 'Library', icon: Library },
  { to: '/jotter', label: 'Jotter', icon: NotebookPen },
  { to: '/chat', label: 'Ask AI', icon: MessageCircle },
]

export function Logo({ className }) {
  return (
    <Link to="/" className={cx('flex items-center gap-2.5', className)}>
      <span className="grid size-9 place-items-center rounded-xl bg-brand-700 text-white">
        <GraduationCap className="size-5" />
      </span>
      <span className="font-display text-xl font-bold tracking-tight">Study Buddy</span>
    </Link>
  )
}

export default function Layout() {
  const { user, logout } = useAuth()
  const navigate = useNavigate()
  const initial = (user.full_name || user.username).trim().charAt(0).toUpperCase()

  const signOut = async () => {
    await logout()
    navigate('/login')
  }

  return (
    <div className="min-h-dvh md:pl-64">
      {/* Desktop sidebar */}
      <aside className="fixed inset-y-0 left-0 hidden w-64 flex-col border-r border-line bg-white px-4 py-5 md:flex">
        <Logo className="px-2" />
        <nav className="mt-8 flex flex-1 flex-col gap-1" aria-label="Main">
          {NAV.map(({ to, label, icon: Icon, end }) => (
            <NavLink
              key={to}
              to={to}
              end={end}
              className={({ isActive }) =>
                cx(
                  'flex items-center gap-3 rounded-xl px-3 py-2.5 text-sm font-semibold transition-colors',
                  isActive ? 'bg-brand-50 text-brand-800' : 'text-stone-600 hover:bg-stone-100 hover:text-ink',
                )
              }
            >
              <Icon className="size-[18px]" />
              {label === 'Ask AI' ? 'Ask Study Buddy' : label}
            </NavLink>
          ))}
        </nav>

        <Link
          to="/admin"
          className="mb-3 flex items-center gap-3 rounded-xl border border-dashed border-line px-3 py-2.5 text-sm font-medium text-stone-600 hover:border-brand-300 hover:text-brand-800"
        >
          <ShieldCheck className="size-[18px]" />
          Switch to Admin view
        </Link>
        <div className="flex items-center gap-2 border-t border-line pt-3">
          <Link to="/profile" className="flex min-w-0 flex-1 items-center gap-3 rounded-xl p-2 hover:bg-stone-100">
            <span className="grid size-9 shrink-0 place-items-center rounded-full bg-brand-100 font-semibold text-brand-800">
              {initial}
            </span>
            <span className="min-w-0">
              <span className="block truncate text-sm font-semibold">{user.full_name || user.username}</span>
              <span className="block truncate text-xs text-stone-500">{describeProfile(user.profile)}</span>
            </span>
          </Link>
          <button onClick={signOut} aria-label="Log out" title="Log out" className="rounded-lg p-2 text-stone-500 hover:bg-stone-100 hover:text-ink">
            <LogOut className="size-[18px]" />
          </button>
        </div>
      </aside>

      {/* Mobile top bar */}
      <header className="sticky top-0 z-30 flex items-center justify-between border-b border-line bg-white/95 px-4 py-3 backdrop-blur md:hidden">
        <Logo />
        <div className="flex items-center gap-1">
          <Link to="/admin" aria-label="Admin view" className="rounded-lg p-2 text-stone-500">
            <ShieldCheck className="size-5" />
          </Link>
          <Link to="/profile" aria-label="Profile" className="grid size-9 place-items-center rounded-full bg-brand-100 font-semibold text-brand-800">
            {initial || <UserRound className="size-4" />}
          </Link>
        </div>
      </header>

      <main className="mx-auto w-full max-w-6xl px-4 pb-28 pt-6 sm:px-6 md:pb-12 md:pt-10">
        <Outlet />
      </main>

      {/* Mobile tab bar */}
      <nav
        aria-label="Main"
        className="fixed inset-x-0 bottom-0 z-30 grid grid-cols-5 border-t border-line bg-white pb-[env(safe-area-inset-bottom)] md:hidden"
      >
        {NAV.map(({ to, label, icon: Icon, end }) => (
          <NavLink
            key={to}
            to={to}
            end={end}
            className={({ isActive }) =>
              cx('flex flex-col items-center gap-1 py-2.5 text-[11px] font-semibold', isActive ? 'text-brand-700' : 'text-stone-500')
            }
          >
            <Icon className="size-5" />
            {label}
          </NavLink>
        ))}
      </nav>
    </div>
  )
}
