import { fileURLToPath } from 'node:url'
import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

// `npm run build:demo` builds with --mode demo: the API transport is replaced by an in-browser
// mock so the interface can be previewed without the backend.
export default defineConfig(({ mode }) => {
  const demo = mode === 'demo'
  return {
    plugins: [react(), tailwindcss()],
    resolve: {
      alias: {
        '@transport': fileURLToPath(
          new URL(demo ? './src/demo/transport.js' : './src/lib/transport.js', import.meta.url),
        ),
      },
    },
    build: demo ? { outDir: 'dist-demo', emptyOutDir: true, chunkSizeWarningLimit: 2000 } : { chunkSizeWarningLimit: 800 },
    server: {
      port: 5173,
      // The FastAPI backend runs on :8000; proxying keeps the frontend on same-origin /api calls.
      proxy: { '/api': { target: 'http://127.0.0.1:8000', changeOrigin: true } },
    },
  }
})
