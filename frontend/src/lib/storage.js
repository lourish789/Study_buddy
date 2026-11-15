// localStorage can be unavailable (private windows, blocked site data, sandboxed previews),
// so every read and write falls back to memory for the current session.
const memory = new Map()

export const store = {
  get(key) {
    try {
      const value = localStorage.getItem(key)
      if (value !== null) return value
    } catch {
      /* fall through to memory */
    }
    return memory.has(key) ? memory.get(key) : null
  },
  set(key, value) {
    if (value == null) memory.delete(key)
    else memory.set(key, value)
    try {
      if (value == null) localStorage.removeItem(key)
      else localStorage.setItem(key, value)
    } catch {
      /* memory copy is enough */
    }
  },
}
