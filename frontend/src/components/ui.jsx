import { useEffect, useRef } from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { CircleAlert, LoaderCircle, RefreshCw, X } from 'lucide-react'

export const cx = (...parts) => parts.filter(Boolean).join(' ')

const VARIANTS = {
  primary: 'bg-brand-700 text-white hover:bg-brand-800 shadow-sm',
  secondary: 'bg-surface text-ink border border-line hover:border-brand-300 hover:bg-brand-50',
  soft: 'bg-brand-50 text-accent-800 hover:bg-brand-100',
  ghost: 'text-stone-600 hover:bg-stone-200/60 hover:text-ink',
  danger: 'bg-surface text-red-700 border border-red-200 hover:bg-red-50',
  dangerSolid: 'bg-danger text-white hover:opacity-90 shadow-sm',
}
const SIZES = {
  sm: 'h-8 px-3 text-sm gap-1.5',
  md: 'h-10 px-4 text-sm gap-2',
  lg: 'h-12 px-6 text-base gap-2',
}

export function Button({ variant = 'primary', size = 'md', loading, icon: Icon, className, children, ...props }) {
  return (
    <button
      type="button"
      {...props}
      disabled={props.disabled || loading}
      className={cx(
        'inline-flex shrink-0 items-center justify-center rounded-lg font-semibold transition-colors',
        'disabled:cursor-not-allowed disabled:opacity-55',
        VARIANTS[variant],
        SIZES[size],
        className,
      )}
    >
      {loading ? <LoaderCircle className="size-4 animate-spin" /> : Icon ? <Icon className="size-4" /> : null}
      {children}
    </button>
  )
}

/** Square icon-only control for bars and toolbars. Always pass a `label`. */
export function IconButton({ icon: Icon, label, active, className, children, ...props }) {
  return (
    <button
      type="button"
      aria-label={label}
      title={label}
      {...props}
      className={cx(
        'relative inline-grid size-9 shrink-0 place-items-center rounded-lg transition-colors',
        active ? 'bg-brand-50 text-accent-800' : 'text-stone-600 hover:bg-stone-100 hover:text-ink',
        className,
      )}
    >
      <Icon className="size-[18px]" />
      {children}
    </button>
  )
}

/**
 * Small floating panel anchored to its trigger. Wrap trigger + Popover in a `relative` element;
 * clicks outside that wrapper or Escape close it.
 */
export function Popover({ open, onClose, side = 'bottom', align = 'right', className, children, label }) {
  const ref = useRef(null)
  useEffect(() => {
    if (!open) return
    const onDown = (e) => {
      const wrapper = ref.current?.parentElement
      if (wrapper && !wrapper.contains(e.target)) onClose()
    }
    const onKey = (e) => e.key === 'Escape' && onClose()
    document.addEventListener('mousedown', onDown)
    document.addEventListener('touchstart', onDown)
    document.addEventListener('keydown', onKey)
    return () => {
      document.removeEventListener('mousedown', onDown)
      document.removeEventListener('touchstart', onDown)
      document.removeEventListener('keydown', onKey)
    }
  }, [open, onClose])

  if (!open) return null
  return (
    <div
      ref={ref}
      role="dialog"
      aria-label={label}
      className={cx(
        'absolute z-50 w-72 max-w-[calc(100vw-2rem)] rounded-2xl border border-line bg-surface p-3 text-ink shadow-xl',
        side === 'top' ? 'bottom-full mb-2' : 'top-full mt-2',
        align === 'right' ? 'right-0' : 'left-0',
        className,
      )}
    >
      {children}
    </div>
  )
}

export function Card({ className, children, ...props }) {
  return (
    <div {...props} className={cx('rounded-2xl border border-line bg-surface', className)}>
      {children}
    </div>
  )
}

export function Spinner({ label, className }) {
  return (
    <div className={cx('flex items-center justify-center gap-3 py-10 text-stone-500', className)} role="status">
      <LoaderCircle className="size-5 animate-spin text-accent-600" />
      {label && <span className="text-sm">{label}</span>}
    </div>
  )
}

export function EmptyState({ icon: Icon, title, text, children }) {
  return (
    <div className="flex flex-col items-center px-6 py-12 text-center">
      {Icon && (
        <div className="mb-4 grid size-12 place-items-center rounded-full bg-brand-50 text-accent-700">
          <Icon className="size-6" />
        </div>
      )}
      <h3 className="font-display text-lg font-semibold">{title}</h3>
      {text && <p className="mt-1 max-w-sm text-sm text-stone-600">{text}</p>}
      {children && <div className="mt-5 flex flex-wrap justify-center gap-2">{children}</div>}
    </div>
  )
}

/** Inline error. AI failures get setup guidance instead of a bare message. */
export function Notice({ error, onRetry, className }) {
  if (!error) return null
  const message = typeof error === 'string' ? error : error.message
  const needsKey = error.code === 'ai_not_configured' || error.code === 'ai_auth'
  return (
    <div
      role="alert"
      className={cx('flex items-start gap-3 rounded-xl border border-amber-200 bg-amber-50 p-4 text-sm text-amber-950', className)}
    >
      <CircleAlert className="mt-0.5 size-4 shrink-0 text-amber-600" />
      <div className="min-w-0 flex-1">
        <p className="font-medium">{message}</p>
        {needsKey && (
          <p className="mt-1 text-amber-900/80">
            Create a free key at console.groq.com/keys, put it in <code className="font-mono">backend/.env</code> as{' '}
            <code className="font-mono">GROQ_API_KEY</code>, then restart the backend.
          </p>
        )}
      </div>
      {onRetry && !needsKey && (
        <Button variant="secondary" size="sm" icon={RefreshCw} onClick={onRetry}>
          Retry
        </Button>
      )}
    </div>
  )
}

export function Modal({ open, title, onClose, children, footer, wide }) {
  useEffect(() => {
    if (!open) return
    const onKey = (e) => e.key === 'Escape' && onClose()
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [open, onClose])

  if (!open) return null
  return (
    <div className="fixed inset-0 z-50 flex items-end justify-center bg-black/50 p-0 sm:items-center sm:p-4" onMouseDown={onClose}>
      <div
        role="dialog"
        aria-modal="true"
        aria-label={title}
        onMouseDown={(e) => e.stopPropagation()}
        className={cx(
          'flex max-h-[92dvh] w-full flex-col rounded-t-2xl bg-surface shadow-xl sm:rounded-2xl',
          wide ? 'sm:max-w-3xl' : 'sm:max-w-lg',
        )}
      >
        <div className="flex items-center justify-between border-b border-line px-5 py-4">
          <h2 className="font-display text-lg font-semibold">{title}</h2>
          <button onClick={onClose} aria-label="Close" className="rounded-lg p-1.5 text-stone-500 hover:bg-stone-100">
            <X className="size-5" />
          </button>
        </div>
        <div className="overflow-y-auto px-5 py-4">{children}</div>
        {footer && <div className="flex flex-wrap justify-end gap-2 border-t border-line px-5 py-3">{footer}</div>}
      </div>
    </div>
  )
}

export function Md({ children, reading, className }) {
  return (
    <div className={cx('md', reading && 'reading', className)}>
      <ReactMarkdown remarkPlugins={[remarkGfm]}>{children || ''}</ReactMarkdown>
    </div>
  )
}

export const inputCls =
  'w-full rounded-lg border border-line bg-surface px-3 h-10 text-sm text-ink placeholder:text-stone-400 ' +
  'focus:border-brand-500 focus:outline-none focus:ring-2 focus:ring-brand-500/20'

export function Field({ label, hint, children, className }) {
  return (
    <label className={cx('block', className)}>
      <span className="mb-1.5 block text-sm font-medium text-stone-700">{label}</span>
      {children}
      {hint && <span className="mt-1 block text-xs text-stone-500">{hint}</span>}
    </label>
  )
}

export function Chip({ active, children, className, ...props }) {
  return (
    <button
      type="button"
      aria-pressed={active}
      {...props}
      className={cx(
        'rounded-full border px-3.5 py-1.5 text-sm font-medium transition-colors',
        active
          ? 'border-brand-700 bg-brand-700 text-white'
          : 'border-line bg-surface text-stone-700 hover:border-brand-300 hover:bg-brand-50',
        className,
      )}
    >
      {children}
    </button>
  )
}

export function Badge({ children, tone = 'stone' }) {
  const tones = {
    stone: 'bg-stone-100 text-stone-700',
    brand: 'bg-brand-50 text-accent-800',
    sun: 'bg-amber-100 text-amber-900',
  }
  return (
    <span className={cx('inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-xs font-medium', tones[tone])}>
      {children}
    </span>
  )
}

export function PageHeader({ title, subtitle, children }) {
  return (
    <div className="mb-6 flex flex-wrap items-end justify-between gap-3">
      <div className="min-w-0">
        <h1 className="font-display text-2xl font-semibold tracking-tight sm:text-3xl">{title}</h1>
        {subtitle && <p className="mt-1 text-sm text-stone-600">{subtitle}</p>}
      </div>
      {children && <div className="flex flex-wrap gap-2">{children}</div>}
    </div>
  )
}
