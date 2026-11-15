import { send } from '@transport'
import { store } from './storage'

const TOKEN_KEY = 'studybuddy_token'

export const getToken = () => store.get(TOKEN_KEY)
export const setToken = (token) => store.set(TOKEN_KEY, token || null)

export class ApiError extends Error {
  constructor(message, status, code) {
    super(message)
    this.status = status
    this.code = code
  }
  // True when the failure came from the AI layer (missing key, rate limit, timeout...).
  get isAI() {
    return typeof this.code === 'string' && this.code.startsWith('ai_')
  }
}

function describe(detail) {
  if (typeof detail === 'string') return detail
  // FastAPI validation errors arrive as a list of {loc, msg}.
  if (Array.isArray(detail) && detail.length) {
    const first = detail[0]
    const field = Array.isArray(first.loc) ? first.loc[first.loc.length - 1] : ''
    return `${field ? `${field}: ` : ''}${first.msg || 'Invalid input'}`
  }
  return 'Something went wrong. Please try again.'
}

// Emoji (pictographs shown in colour, flags, keycaps, joined sequences) are removed from
// everything the UI displays. Text-style symbols such as ✓, ♀, ♂ and arrows are kept.
const EMOJI =
  /(?:\p{Emoji_Presentation}|\p{Extended_Pictographic}\uFE0F)(?:\u200D(?:\p{Emoji_Presentation}|\p{Extended_Pictographic}\uFE0F?))*[\u{1F3FB}-\u{1F3FF}]?[ \t]?/gu

export const noEmoji = (text) => text.replace(EMOJI, '').replace(/[\uFE0F\u20E3]/g, '')

function clean(value) {
  if (typeof value === 'string') return noEmoji(value)
  if (Array.isArray(value)) return value.map(clean)
  if (value && typeof value === 'object') {
    return Object.fromEntries(Object.entries(value).map(([k, v]) => [k, clean(v)]))
  }
  return value
}

async function request(method, path, body) {
  const token = getToken()
  let res
  try {
    res = await send(method, path, body, token)
  } catch {
    throw new ApiError('Cannot reach the Study Buddy server. Is the backend running?', 0, 'network')
  }

  const { status, data } = res
  if (status === 204) return null
  if (status >= 400) {
    if (status === 401 && token && !path.startsWith('/auth/')) {
      setToken(null)
      window.dispatchEvent(new Event('studybuddy:logout'))
    }
    throw new ApiError(describe(data?.detail), status, data?.code)
  }
  return clean(data)
}

export const api = {
  get: (path) => request('GET', path),
  post: (path, body = {}) => request('POST', path, body),
  put: (path, body = {}) => request('PUT', path, body),
  del: (path) => request('DELETE', path),
}

// The API returns naive UTC timestamps; tag them so the browser converts to local time.
export function parseDate(value) {
  if (!value) return null
  return new Date(/[zZ]|[+-]\d\d:\d\d$/.test(value) ? value : `${value}Z`)
}

export function timeAgo(value) {
  const date = parseDate(value)
  if (!date) return ''
  const seconds = Math.max(0, (Date.now() - date.getTime()) / 1000)
  if (seconds < 60) return 'just now'
  if (seconds < 3600) return `${Math.floor(seconds / 60)}m ago`
  if (seconds < 86400) return `${Math.floor(seconds / 3600)}h ago`
  if (seconds < 604800) return `${Math.floor(seconds / 86400)}d ago`
  return date.toLocaleDateString('en-NG', { day: 'numeric', month: 'short', year: 'numeric' })
}

// The workspace (not the window) scrolls inside the app shell.
export function scrollWorkspaceTop(smooth = true) {
  const el = document.getElementById('workspace')
  if (el) el.scrollTo({ top: 0, behavior: smooth ? 'smooth' : 'auto' })
  else window.scrollTo({ top: 0 })
}
