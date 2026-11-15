import { createContext, useCallback, useContext, useEffect, useState } from 'react'
import { useFeedback } from '../components/feedback'

export const PRESETS = [
  { key: '25/5', label: '25 · 5', focus: 25, rest: 5 },
  { key: '50/10', label: '50 · 10', focus: 50, rest: 10 },
  { key: '15/3', label: '15 · 3', focus: 15, rest: 3 },
]

const FocusContext = createContext(null)

/** Pomodoro-style focus timer shared by the taskbar and the mobile top bar. */
export function FocusProvider({ children }) {
  const { toast } = useFeedback()
  const [preset, setPresetState] = useState(PRESETS[0])
  const [phase, setPhase] = useState('focus') // focus | rest
  const [remaining, setRemaining] = useState(PRESETS[0].focus * 60)
  const [endsAt, setEndsAt] = useState(null) // timestamp while running
  const [sessions, setSessions] = useState(0)

  const running = endsAt !== null
  const total = (phase === 'focus' ? preset.focus : preset.rest) * 60

  useEffect(() => {
    if (!running) return
    const tick = () => {
      const left = Math.max(0, Math.round((endsAt - Date.now()) / 1000))
      setRemaining(left)
      if (left === 0) {
        setEndsAt(null)
        if (phase === 'focus') {
          setSessions((n) => n + 1)
          setPhase('rest')
          setRemaining(preset.rest * 60)
          toast(`Focus session done. Take a ${preset.rest}-minute break.`)
        } else {
          setPhase('focus')
          setRemaining(preset.focus * 60)
          toast('Break over. Ready for the next focus session?')
        }
      }
    }
    tick()
    const id = setInterval(tick, 500)
    return () => clearInterval(id)
  }, [running, endsAt, phase, preset, toast])

  const start = useCallback(() => setEndsAt(Date.now() + remaining * 1000), [remaining])
  const pause = useCallback(() => setEndsAt(null), [])
  const reset = useCallback(() => {
    setEndsAt(null)
    setRemaining((phase === 'focus' ? preset.focus : preset.rest) * 60)
  }, [phase, preset])
  const skip = useCallback(() => {
    setEndsAt(null)
    const next = phase === 'focus' ? 'rest' : 'focus'
    setPhase(next)
    setRemaining((next === 'focus' ? preset.focus : preset.rest) * 60)
  }, [phase, preset])
  const setPreset = useCallback((p) => {
    setEndsAt(null)
    setPresetState(p)
    setPhase('focus')
    setRemaining(p.focus * 60)
  }, [])

  return (
    <FocusContext.Provider
      value={{ preset, phase, remaining, total, running, sessions, start, pause, reset, skip, setPreset }}
    >
      {children}
    </FocusContext.Provider>
  )
}

export const useFocus = () => useContext(FocusContext)

export const formatClock = (seconds) =>
  `${String(Math.floor(seconds / 60)).padStart(2, '0')}:${String(seconds % 60).padStart(2, '0')}`
