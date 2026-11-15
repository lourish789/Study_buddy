import { createRoot } from 'react-dom/client'
import { BrowserRouter, MemoryRouter } from 'react-router-dom'
import { DEMO } from '@transport'
import App from './App'
import { FeedbackProvider } from './components/feedback'
import { AuthProvider } from './lib/auth'
import { FocusProvider } from './lib/focus'
import { TasksProvider } from './lib/tasks'
import { ThemeProvider } from './lib/theme'
import './index.css'

// The preview build runs inside a sandboxed frame where URL paths can't change, so it keeps
// routes in memory. StrictMode stays off: its double-invoked effects in development would send
// every AI generation request to Groq twice.
const Router = DEMO ? MemoryRouter : BrowserRouter

createRoot(document.getElementById('root')).render(
  <Router>
    <ThemeProvider>
      <FeedbackProvider>
        <AuthProvider>
          <TasksProvider>
            <FocusProvider>
              <App />
            </FocusProvider>
          </TasksProvider>
        </AuthProvider>
      </FeedbackProvider>
    </ThemeProvider>
  </Router>,
)
