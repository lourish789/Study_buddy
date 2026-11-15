import { useEffect, useRef, useState } from 'react'
import { DEMO } from '@transport'
import { ApiError, api } from '../lib/api'
import { Spinner } from './ui'

const GSI_SRC = 'https://accounts.google.com/gsi/client'

function loadGoogleScript() {
  if (window.google?.accounts?.id) return Promise.resolve()
  return new Promise((resolve, reject) => {
    const existing = document.querySelector(`script[src="${GSI_SRC}"]`)
    const script = existing || Object.assign(document.createElement('script'), { src: GSI_SRC, async: true, defer: true })
    script.addEventListener('load', () => resolve())
    script.addEventListener('error', () => reject(new Error('Google sign-in could not load')))
    if (!existing) document.head.appendChild(script)
  })
}

export function GoogleMark({ className = 'size-[18px]' }) {
  return (
    <svg viewBox="0 0 48 48" className={className} aria-hidden="true">
      <path fill="#EA4335" d="M24 9.5c3.54 0 6.71 1.22 9.21 3.6l6.85-6.85C35.9 2.38 30.47 0 24 0 14.62 0 6.51 5.38 2.56 13.22l7.98 6.19C12.43 13.72 17.74 9.5 24 9.5z" />
      <path fill="#4285F4" d="M46.98 24.55c0-1.57-.15-3.09-.38-4.55H24v9.02h12.94c-.58 2.96-2.26 5.48-4.78 7.18l7.73 6c4.51-4.18 7.09-10.36 7.09-17.65z" />
      <path fill="#FBBC05" d="M10.53 28.59c-.48-1.45-.76-2.99-.76-4.59s.27-3.14.76-4.59l-7.98-6.19C.92 16.46 0 20.12 0 24c0 3.88.92 7.54 2.56 10.78l7.97-6.19z" />
      <path fill="#34A853" d="M24 48c6.48 0 11.93-2.13 15.89-5.81l-7.73-6c-2.15 1.45-4.92 2.3-8.16 2.3-6.26 0-11.57-4.22-13.47-9.91l-7.98 6.19C6.51 42.62 14.62 48 24 48z" />
    </svg>
  )
}

/**
 * "Continue with Google". When the backend has a GOOGLE_CLIENT_ID, Google's own button is
 * rendered (Google Identity Services) and the ID token it returns is sent to /auth/google.
 * Without one, a plain button explains how to switch Google sign-in on.
 */
export default function GoogleButton({ onCredential, onError, disabled }) {
  const [clientId, setClientId] = useState(null) // null = loading, '' = not configured
  const [ready, setReady] = useState(false)
  const slot = useRef(null)
  const handlers = useRef({ onCredential, onError })
  handlers.current = { onCredential, onError }

  useEffect(() => {
    api.get('/auth/config').then((c) => setClientId(c.google_client_id || '')).catch(() => setClientId(''))
  }, [])

  useEffect(() => {
    if (!clientId || DEMO) return
    let cancelled = false
    loadGoogleScript()
      .then(() => {
        if (cancelled || !slot.current) return
        window.google.accounts.id.initialize({
          client_id: clientId,
          callback: (response) =>
            response.credential
              ? handlers.current.onCredential(response.credential)
              : handlers.current.onError(new ApiError('Google sign-in was cancelled.', 400)),
        })
        window.google.accounts.id.renderButton(slot.current, {
          theme: 'outline',
          size: 'large',
          text: 'continue_with',
          shape: 'rectangular',
          logo_alignment: 'center',
          width: Math.min(400, slot.current.offsetWidth || 320),
        })
        setReady(true)
      })
      .catch(() => !cancelled && setClientId(''))
    return () => {
      cancelled = true
    }
  }, [clientId])

  if (clientId && !DEMO) {
    return (
      <div className="flex min-h-11 w-full justify-center" aria-busy={!ready}>
        <div ref={slot} className="w-full" />
        {!ready && <Spinner className="!py-2" />}
      </div>
    )
  }

  const click = () => {
    if (DEMO) return onCredential('demo-google-credential')
    onError(
      new ApiError(
        'Google sign-in is not switched on yet. Add GOOGLE_CLIENT_ID to backend/.env and restart the backend (see README).',
        503,
        'google_not_configured',
      ),
    )
  }

  return (
    <button
      type="button"
      onClick={click}
      disabled={disabled || clientId === null}
      className="flex h-11 w-full items-center justify-center gap-3 rounded-lg border border-line bg-surface text-sm font-semibold text-ink transition-colors hover:bg-stone-50 disabled:opacity-55"
    >
      <GoogleMark />
      Continue with Google
    </button>
  )
}
