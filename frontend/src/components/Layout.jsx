import { useEffect, useState } from 'react'
import { Link, NavLink, Outlet, useLocation, useNavigate } from 'react-router-dom'
import {
  BookOpen, ChevronRight, GraduationCap, House, Library, LogOut, MessageCircle, Monitor, Moon, NotebookPen,
  PanelLeftClose, PanelLeftOpen, Search, ShieldCheck, Sparkles, Sun, Timer, UserRound, X,
} from 'lucide-react'
import { DEMO } from '@transport'
import { api, scrollWorkspaceTop } from '../lib/api'
import { useAuth } from '../lib/auth'
import { describeProfile } from '../lib/constants'
import { formatClock, useFocus } from '../lib/focus'
import { useLoad } from '../lib/hooks'
import { store } from '../lib/storage'
import { useTasks } from '../lib/tasks'
import { useTheme } from '../lib/theme'
import CommandPalette from './CommandPalette'
import FocusPanel from './FocusTimer'
import QuickNote from './QuickNote'
import { Badge, Button, IconButton, Popover, cx } from './ui'

const NAV = [
  { to: '/', label: 'Home', icon: House, end: true },
  { to: '/learn', label: 'Learn', icon: BookOpen },
  { to: '/library', label: 'Library', icon: Library },
  { to: '/jotter', label: 'Jotter', icon: NotebookPen },
  { to: '/chat', label: 'Ask Study Buddy', icon: MessageCircle },
]

const SECTIONS = [
  ['/learn', 'Learn'],
  ['/library', 'E-Library'],
  ['/jotter', 'Jotter'],
  ['/chat', 'Ask Study Buddy'],
  ['/profile', 'Profile'],
]

const TASK_ICONS = { lesson: BookOpen, book: Library, note: NotebookPen, chat: MessageCircle }
const SIDEBAR_KEY = 'studybuddy_sidebar_collapsed'

export function Logo({ className, compact }) {
  return (
    <Link to="/" aria-label="Study Buddy home" className={cx('flex items-center gap-2.5', className)}>
      <span className="grid size-9 shrink-0 place-items-center rounded-xl bg-brand-700 text-white">
        <GraduationCap className="size-5" />
      </span>
      {!compact && <span className="whitespace-nowrap font-display text-xl font-bold tracking-tight">Study Buddy</span>}
    </Link>
  )
}

/**
 * App shell. Desktop: collapsible sidebar, top navigation bar, scrolling workspace and a
 * bottom taskbar. Phones: top bar, workspace and a bottom navigation bar.
 */
export default function Layout() {
  const location = useLocation()
  const [collapsed, setCollapsed] = useState(() => store.get(SIDEBAR_KEY) === '1')
  const [palette, setPalette] = useState(false)
  const fullBleed = location.pathname.startsWith('/chat')

  useEffect(() => {
    const onKey = (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault()
        setPalette((p) => !p)
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  useEffect(() => scrollWorkspaceTop(false), [location.pathname])

  const toggleSidebar = () =>
    setCollapsed((c) => {
      store.set(SIDEBAR_KEY, c ? null : '1')
      return !c
    })

  return (
    <div className="flex h-full overflow-hidden bg-paper">
      <Sidebar collapsed={collapsed} />
      <div className="flex min-w-0 flex-1 flex-col">
        <TopBar collapsed={collapsed} onToggleSidebar={toggleSidebar} onSearch={() => setPalette(true)} />
        <main id="workspace" className={cx('relative min-h-0 flex-1', fullBleed ? 'overflow-hidden' : 'overflow-y-auto')}>
          {fullBleed ? (
            <Outlet />
          ) : (
            <div className="mx-auto w-full max-w-6xl px-4 py-6 sm:px-6 lg:py-8">
              <Outlet />
            </div>
          )}
        </main>
        <Taskbar />
        <BottomNav />
      </div>
      <CommandPalette open={palette} onClose={() => setPalette(false)} />
    </div>
  )
}

/* -------------------------------------------------------------- sidebar */

function Sidebar({ collapsed }) {
  return (
    <aside
      className={cx(
        'hidden shrink-0 flex-col border-r border-line bg-surface py-4 transition-[width] duration-200 md:flex',
        collapsed ? 'w-[4.5rem] px-3' : 'w-60 px-3',
      )}
    >
      <Logo compact={collapsed} className={collapsed ? 'justify-center' : 'px-1.5'} />
      <nav className="mt-7 flex flex-1 flex-col gap-1" aria-label="Main">
        {!collapsed && <p className="px-3 pb-1 text-[11px] font-semibold uppercase tracking-wider text-stone-500">Study</p>}
        {NAV.map(({ to, label, icon: Icon, end }) => (
          <NavLink
            key={to}
            to={to}
            end={end}
            title={collapsed ? label : undefined}
            aria-label={collapsed ? label : undefined}
            className={({ isActive }) =>
              cx(
                'flex items-center gap-3 rounded-xl py-2.5 text-sm font-semibold transition-colors',
                collapsed ? 'justify-center' : 'px-3',
                isActive ? 'bg-brand-50 text-accent-800' : 'text-stone-600 hover:bg-stone-100 hover:text-ink',
              )
            }
          >
            <Icon className="size-[18px] shrink-0" />
            {!collapsed && label}
          </NavLink>
        ))}
      </nav>
      <Link
        to="/admin"
        title={collapsed ? 'Admin view' : undefined}
        aria-label={collapsed ? 'Admin view' : undefined}
        className={cx(
          'flex items-center gap-3 rounded-xl border border-dashed border-line py-2.5 text-sm font-medium text-stone-600 hover:border-brand-300 hover:text-accent-800',
          collapsed ? 'justify-center' : 'px-3',
        )}
      >
        <ShieldCheck className="size-[18px] shrink-0" />
        {!collapsed && 'Admin view'}
      </Link>
    </aside>
  )
}

/* ------------------------------------------------------- top navigation */

function TopBar({ collapsed, onToggleSidebar, onSearch }) {
  const location = useLocation()
  const navigate = useNavigate()
  const { tasks, current } = useTasks()
  const focus = useFocus()
  const [timerOpen, setTimerOpen] = useState(false)

  const section =
    location.pathname === '/' ? 'Home' : SECTIONS.find(([path]) => location.pathname.startsWith(path))?.[1] ?? 'Study Buddy'
  const currentTask = tasks.find((t) => t.key === current)

  return (
    <header className="flex h-14 shrink-0 items-center gap-1.5 border-b border-line bg-surface px-3 sm:px-4">
      <IconButton
        className="!hidden md:!inline-grid"
        icon={collapsed ? PanelLeftOpen : PanelLeftClose}
        label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
        onClick={onToggleSidebar}
      />
      <Logo className="md:hidden" />
      <nav aria-label="Breadcrumb" className="ml-1 hidden min-w-0 items-center gap-1.5 text-sm md:flex">
        <span className="shrink-0 font-semibold">{section}</span>
        {currentTask && (
          <>
            <ChevronRight className="size-4 shrink-0 text-stone-400" />
            <span className="truncate text-stone-600">{currentTask.label}</span>
          </>
        )}
        {DEMO && (
          <span title="Preview build: data is sample content kept in this browser tab, and AI answers are pre-written.">
            <Badge tone="sun">Preview</Badge>
          </span>
        )}
      </nav>

      <div className="flex-1" />

      <button
        onClick={onSearch}
        className="hidden h-9 w-64 items-center gap-2 rounded-lg border border-line bg-paper px-3 text-sm text-stone-500 transition-colors hover:border-brand-300 lg:flex"
      >
        <Search className="size-4" />
        <span className="min-w-0 flex-1 truncate text-left">Search subjects, notes…</span>
        <kbd className="rounded border border-line bg-surface px-1.5 text-[11px] font-semibold">Ctrl K</kbd>
      </button>
      <IconButton className="lg:!hidden" icon={Search} label="Search" onClick={onSearch} />

      {/* On phones the focus timer lives here; on desktop it sits in the taskbar. */}
      <div className="relative md:hidden">
        {focus.running ? (
          <button
            onClick={() => setTimerOpen((o) => !o)}
            aria-label="Focus timer"
            className="flex h-8 items-center gap-1.5 rounded-full bg-brand-50 px-2.5 text-xs font-semibold tabular-nums text-accent-800"
          >
            <Timer className="size-3.5" />
            {formatClock(focus.remaining)}
          </button>
        ) : (
          <IconButton icon={Timer} label="Focus timer" active={timerOpen} onClick={() => setTimerOpen((o) => !o)} />
        )}
        <Popover open={timerOpen} onClose={() => setTimerOpen(false)} label="Focus timer">
          <FocusPanel />
        </Popover>
      </div>

      <Button size="sm" icon={Sparkles} className="ml-1 !hidden md:!inline-flex" onClick={() => navigate('/chat', { state: { fresh: Date.now() } })}>
        Ask AI
      </Button>
      <ThemeButton className="!hidden sm:!inline-grid" />
      <ProfileMenu />
    </header>
  )
}

const THEME_META = {
  system: { icon: Monitor, label: 'System' },
  light: { icon: Sun, label: 'Light' },
  dark: { icon: Moon, label: 'Dark' },
}

function ThemeButton({ className }) {
  const { theme, cycle } = useTheme()
  const meta = THEME_META[theme]
  return <IconButton className={className} icon={meta.icon} label={`Theme: ${meta.label}. Click to switch`} onClick={cycle} />
}

function ProfileMenu() {
  const { user, logout } = useAuth()
  const { theme, setTheme } = useTheme()
  const navigate = useNavigate()
  const [open, setOpen] = useState(false)
  const name = user.full_name || user.username
  const close = () => setOpen(false)

  const signOut = async () => {
    close()
    await logout()
    navigate('/login')
  }

  const item = 'flex w-full items-center gap-3 rounded-lg px-3 py-2 text-sm font-medium text-stone-700 hover:bg-stone-100 hover:text-ink'

  return (
    <div className="relative ml-1">
      <button
        onClick={() => setOpen((o) => !o)}
        aria-label="Account menu"
        aria-expanded={open}
        className="grid size-9 place-items-center rounded-full bg-brand-100 font-semibold text-accent-800 transition-shadow hover:ring-2 hover:ring-brand-300"
      >
        {name.trim().charAt(0).toUpperCase()}
      </button>
      <Popover open={open} onClose={close} label="Account" className="!p-2">
        <div className="px-3 pb-3 pt-2">
          <p className="truncate font-semibold">{name}</p>
          <p className="truncate text-xs text-stone-500">{user.email}</p>
          <p className="mt-1 truncate text-xs font-medium text-accent-700">{describeProfile(user.profile)}</p>
        </div>
        <div className="border-t border-line pt-1">
          <Link to="/profile" onClick={close} className={item}><UserRound className="size-4" />Profile & preferences</Link>
          <Link to="/admin" onClick={close} className={item}><ShieldCheck className="size-4" />Admin view</Link>
        </div>
        <div className="mt-1 border-t border-line px-3 pb-2 pt-3">
          <p className="mb-2 text-xs font-medium text-stone-500">Theme</p>
          <div className="grid grid-cols-3 gap-1 rounded-lg bg-stone-100 p-1" role="radiogroup" aria-label="Theme">
            {Object.entries(THEME_META).map(([key, { icon: Icon, label }]) => (
              <button
                key={key}
                role="radio"
                aria-checked={theme === key}
                onClick={() => setTheme(key)}
                className={cx(
                  'flex items-center justify-center gap-1.5 rounded-md py-1.5 text-xs font-semibold',
                  theme === key ? 'bg-surface text-ink shadow-sm' : 'text-stone-600',
                )}
              >
                <Icon className="size-3.5" />
                {label}
              </button>
            ))}
          </div>
        </div>
        <div className="border-t border-line pt-1">
          <button onClick={signOut} className={item}><LogOut className="size-4" />Log out</button>
        </div>
      </Popover>
    </div>
  )
}

/* -------------------------------------------------------------- taskbar */

function useClock() {
  const [now, setNow] = useState(() => new Date())
  useEffect(() => {
    const id = setInterval(() => setNow(new Date()), 15000)
    return () => clearInterval(id)
  }, [])
  return now
}

function Taskbar() {
  const location = useLocation()
  const navigate = useNavigate()
  const { tasks, current, closeTask } = useTasks()
  const focus = useFocus()
  const health = useLoad(() => api.get('/health'))
  const [panel, setPanel] = useState(null) // 'note' | 'timer'
  const now = useClock()
  const atHome = location.pathname === '/'
  const aiReady = health.data?.ai_configured
  const toggle = (name) => setPanel((p) => (p === name ? null : name))

  return (
    <footer aria-label="Taskbar" className="hidden h-12 shrink-0 items-center gap-2 border-t border-line bg-surface px-3 md:flex">
      <Link
        to="/"
        aria-current={atHome ? 'page' : undefined}
        className={cx(
          'flex h-9 shrink-0 items-center gap-2 rounded-lg px-3 text-sm font-semibold transition-colors',
          atHome ? 'bg-brand-700 text-white' : 'bg-brand-50 text-accent-800 hover:bg-brand-100',
        )}
      >
        <House className="size-4" />
        Home
      </Link>
      <span className="h-6 w-px shrink-0 bg-line" />

      <div className="no-scrollbar flex min-w-0 flex-1 items-center gap-1.5 overflow-x-auto" aria-label="Open tasks">
        {tasks.length === 0 ? (
          <p className="truncate px-1 text-xs text-stone-500">Lessons, books, notes and chats you open appear here.</p>
        ) : (
          tasks.map((task) => {
            const Icon = TASK_ICONS[task.kind] || BookOpen
            const active = task.key === current
            return (
              <div
                key={task.key}
                className={cx(
                  'flex h-9 max-w-[13rem] shrink-0 items-center rounded-lg border text-sm transition-colors',
                  active ? 'border-brand-300 bg-brand-50 text-accent-900' : 'border-line text-ink hover:bg-stone-50',
                )}
              >
                <button onClick={() => navigate(task.to)} title={task.label} aria-current={active ? 'page' : undefined} className="flex h-full min-w-0 items-center gap-2 pl-2.5 pr-1">
                  <Icon className="size-4 shrink-0 text-accent-600" />
                  <span className="truncate font-medium">{task.label}</span>
                </button>
                <button
                  onClick={() => closeTask(task.key)}
                  aria-label={`Close ${task.label}`}
                  className="mr-1 grid size-6 shrink-0 place-items-center rounded-md text-stone-400 hover:bg-stone-200 hover:text-ink"
                >
                  <X className="size-3.5" />
                </button>
              </div>
            )
          })
        )}
      </div>

      <div className="relative">
        <Button variant={panel === 'note' ? 'soft' : 'ghost'} size="sm" icon={NotebookPen} aria-expanded={panel === 'note'} onClick={() => toggle('note')}>
          Quick note
        </Button>
        <Popover open={panel === 'note'} onClose={() => setPanel(null)} side="top" label="Quick note" className="w-80">
          <QuickNote onDone={() => setPanel(null)} />
        </Popover>
      </div>
      <div className="relative">
        <button
          onClick={() => toggle('timer')}
          aria-expanded={panel === 'timer'}
          aria-label="Focus timer"
          className={cx(
            'flex h-8 items-center gap-1.5 rounded-lg px-2.5 text-sm font-semibold tabular-nums transition-colors',
            focus.running || panel === 'timer' ? 'bg-brand-50 text-accent-800' : 'text-stone-600 hover:bg-stone-100',
          )}
        >
          <Timer className="size-4" />
          {focus.running || focus.remaining < focus.total ? formatClock(focus.remaining) : 'Focus'}
        </button>
        <Popover open={panel === 'timer'} onClose={() => setPanel(null)} side="top" label="Focus timer">
          <FocusPanel />
        </Popover>
      </div>
      <span className="h-6 w-px shrink-0 bg-line" />
      <span
        className="flex shrink-0 items-center gap-1.5 text-xs font-medium text-stone-600"
        title={aiReady ? `AI ready (${health.data.model})` : 'AI is off: add GROQ_API_KEY to backend/.env'}
      >
        <span className={cx('size-2 rounded-full', health.loading ? 'bg-stone-300' : aiReady ? 'bg-brand-500' : 'bg-sun')} />
        {health.loading ? 'AI' : aiReady ? 'AI ready' : 'AI off'}
      </span>
      <time dateTime={now.toISOString()} className="shrink-0 pl-1 text-right text-[11px] leading-tight tabular-nums text-stone-600">
        <span className="block text-xs font-semibold text-ink">
          {now.toLocaleTimeString('en-NG', { hour: 'numeric', minute: '2-digit' })}
        </span>
        {now.toLocaleDateString('en-NG', { weekday: 'short', day: 'numeric', month: 'short' })}
      </time>
    </footer>
  )
}

/* ------------------------------------------------ mobile bottom navigation */

function BottomNav() {
  const tab = ({ isActive }) =>
    cx('flex flex-col items-center gap-1 pb-2 pt-2.5 text-[11px] font-semibold', isActive ? 'text-accent-700' : 'text-stone-500')
  return (
    <nav
      aria-label="Main"
      className="grid shrink-0 grid-cols-5 border-t border-line bg-surface md:hidden"
      style={{ paddingBottom: 'env(safe-area-inset-bottom, 0px)' }}
    >
      <NavLink to="/" end className={tab}><House className="size-5" />Home</NavLink>
      <NavLink to="/learn" className={tab}><BookOpen className="size-5" />Learn</NavLink>
      <NavLink to="/chat" className="flex flex-col items-center gap-1 pb-2 text-[11px] font-semibold text-accent-700">
        {({ isActive }) => (
          <>
            <span className={cx('-mt-5 grid size-13 place-items-center rounded-full text-white shadow-lg ring-4 ring-paper', isActive ? 'bg-brand-800' : 'bg-brand-700')}>
              <Sparkles className="size-6" />
            </span>
            Ask AI
          </>
        )}
      </NavLink>
      <NavLink to="/library" className={tab}><Library className="size-5" />Library</NavLink>
      <NavLink to="/jotter" className={tab}><NotebookPen className="size-5" />Jotter</NavLink>
    </nav>
  )
}
