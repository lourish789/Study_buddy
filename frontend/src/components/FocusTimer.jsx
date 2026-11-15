import { Pause, Play, RotateCcw, SkipForward } from 'lucide-react'
import { PRESETS, formatClock, useFocus } from '../lib/focus'
import { Button, Chip, cx } from './ui'

/** Focus timer controls, shown inside a popover from the taskbar or mobile top bar. */
export default function FocusPanel() {
  const f = useFocus()
  const progress = 1 - f.remaining / f.total
  const isFocus = f.phase === 'focus'

  return (
    <div>
      <div className="flex items-center justify-between">
        <p className="text-xs font-semibold uppercase tracking-wider text-stone-500">Focus timer</p>
        <p className="text-xs text-stone-500">{f.sessions} session{f.sessions === 1 ? '' : 's'} done</p>
      </div>
      <div className="mt-3 text-center">
        <p className={cx('text-sm font-semibold', isFocus ? 'text-accent-700' : 'text-amber-700')}>
          {isFocus ? 'Focus' : 'Break'}
        </p>
        <p className="font-display text-5xl font-semibold tabular-nums tracking-tight" aria-live="off">
          {formatClock(f.remaining)}
        </p>
      </div>
      <div className="mt-3 h-1.5 rounded-full bg-stone-100" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(progress * 100)}>
        <div className={cx('h-1.5 rounded-full transition-[width]', isFocus ? 'bg-brand-600' : 'bg-sun')} style={{ width: `${progress * 100}%` }} />
      </div>
      <div className="mt-4 flex items-center justify-center gap-2">
        <Button variant="ghost" size="sm" icon={RotateCcw} onClick={f.reset} aria-label="Reset timer" />
        {f.running ? (
          <Button icon={Pause} onClick={f.pause} className="w-28">Pause</Button>
        ) : (
          <Button icon={Play} onClick={f.start} className="w-28">{f.remaining < f.total ? 'Resume' : 'Start'}</Button>
        )}
        <Button variant="ghost" size="sm" icon={SkipForward} onClick={f.skip} aria-label={isFocus ? 'Skip to break' : 'Skip to focus'} />
      </div>
      <div className="mt-4 border-t border-line pt-3">
        <p className="mb-2 text-xs font-medium text-stone-500">Minutes of focus · break</p>
        <div className="flex gap-1.5">
          {PRESETS.map((p) => (
            <Chip key={p.key} active={f.preset.key === p.key} onClick={() => f.setPreset(p)} className="!px-3 !py-1 !text-xs">
              {p.label}
            </Chip>
          ))}
        </div>
      </div>
    </div>
  )
}
