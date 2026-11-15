// Real HTTP transport to the FastAPI backend. The demo build swaps this module for
// src/demo/transport.js (see vite.config.js), which answers from in-browser sample data.
export const DEMO = false

export async function send(method, path, body, token) {
  const headers = {}
  if (token) headers.Authorization = `Bearer ${token}`
  if (body !== undefined) headers['Content-Type'] = 'application/json'

  const res = await fetch(`/api${path}`, {
    method,
    headers,
    body: body !== undefined ? JSON.stringify(body) : undefined,
  })
  if (res.status === 204) return { status: 204, data: null }
  let data = null
  try {
    data = await res.json()
  } catch {
    /* non-JSON body */
  }
  return { status: res.status, data }
}
