import { createContext, useCallback, useContext, useEffect, useState } from 'react'
import { api, getToken, setToken } from './api'

const AuthContext = createContext(null)

export function AuthProvider({ children }) {
  const [user, setUser] = useState(null)
  const [loading, setLoading] = useState(Boolean(getToken()))

  useEffect(() => {
    if (getToken()) {
      api.get('/auth/me').then(setUser).catch(() => setToken(null)).finally(() => setLoading(false))
    }
    const onLogout = () => setUser(null)
    window.addEventListener('studybuddy:logout', onLogout)
    return () => window.removeEventListener('studybuddy:logout', onLogout)
  }, [])

  const start = useCallback((data) => {
    setToken(data.token)
    setUser(data.user)
    return data.user
  }, [])

  const login = useCallback(
    async (identifier, password) => start(await api.post('/auth/login', { identifier, password })),
    [start],
  )
  const register = useCallback(async (form) => start(await api.post('/auth/register', form)), [start])
  const loginWithGoogle = useCallback(
    async (credential) => start(await api.post('/auth/google', { credential })),
    [start],
  )

  const logout = useCallback(async () => {
    try {
      await api.post('/auth/logout')
    } catch {
      /* the session is cleared locally either way */
    }
    setToken(null)
    setUser(null)
  }, [])

  const saveProfile = useCallback(async (changes) => {
    const updated = await api.put('/profile', changes)
    setUser(updated)
    return updated
  }, [])

  return (
    <AuthContext.Provider value={{ user, loading, login, register, loginWithGoogle, logout, saveProfile }}>
      {children}
    </AuthContext.Provider>
  )
}

export const useAuth = () => useContext(AuthContext)
