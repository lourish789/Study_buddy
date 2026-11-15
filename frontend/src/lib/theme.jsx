import { createContext, useCallback, useContext, useEffect, useRef, useState } from 'react'
import { store } from './storage'

const KEY = 'studybuddy_theme'
const ORDER = ['system', 'light', 'dark']
const ThemeContext = createContext(null)

/** Light / dark / system theme, applied as data-theme on <html>. "system" leaves the attribute alone. */
export function ThemeProvider({ children }) {
  const [theme, setTheme] = useState(() => {
    const saved = store.get(KEY)
    return ORDER.includes(saved) ? saved : 'system'
  })
  const applied = useRef(false)

  useEffect(() => {
    const root = document.documentElement
    if (theme === 'system') {
      if (applied.current) root.removeAttribute('data-theme')
    } else {
      root.setAttribute('data-theme', theme)
      applied.current = true
    }
    store.set(KEY, theme === 'system' ? null : theme)
  }, [theme])

  const cycle = useCallback(() => setTheme((t) => ORDER[(ORDER.indexOf(t) + 1) % ORDER.length]), [])

  return <ThemeContext.Provider value={{ theme, setTheme, cycle }}>{children}</ThemeContext.Provider>
}

export const useTheme = () => useContext(ThemeContext)
