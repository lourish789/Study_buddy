import { Navigate, Route, Routes } from 'react-router-dom'
import Layout from './components/Layout'
import { Spinner } from './components/ui'
import { useAuth } from './lib/auth'
import Admin from './pages/Admin'
import BookReader from './pages/BookReader'
import Chat from './pages/Chat'
import Dashboard from './pages/Dashboard'
import Explore from './pages/Explore'
import Jotter from './pages/Jotter'
import LibraryPage from './pages/Library'
import Login from './pages/Login'
import Onboarding from './pages/Onboarding'
import Profile from './pages/Profile'
import Subject from './pages/Subject'

/** Students must be logged in, and finish onboarding before reaching the app. */
function StudentArea({ children, onboarding = false }) {
  const { user, loading } = useAuth()
  if (loading) return <Spinner label="Loading Study Buddy…" className="min-h-full" />
  if (!user) return <Navigate to="/login" replace />
  const onboarded = Boolean(user.profile?.onboarded)
  if (!onboarded && !onboarding) return <Navigate to="/onboarding" replace />
  if (onboarded && onboarding) return <Navigate to="/" replace />
  return children
}

export default function App() {
  return (
    <Routes>
      <Route path="/login" element={<Login />} />
      <Route path="/onboarding" element={<StudentArea onboarding><Onboarding /></StudentArea>} />
      {/* Admin view is intentionally open while the app is in rapid-testing mode. */}
      <Route path="/admin" element={<Admin />} />
      <Route element={<StudentArea><Layout /></StudentArea>}>
        <Route index element={<Dashboard />} />
        <Route path="learn" element={<Explore />} />
        <Route path="learn/:subjectId" element={<Subject />} />
        <Route path="library" element={<LibraryPage />} />
        <Route path="library/:bookId" element={<BookReader />} />
        <Route path="jotter" element={<Jotter />} />
        <Route path="chat" element={<Chat />} />
        <Route path="profile" element={<Profile />} />
      </Route>
      <Route path="*" element={<Navigate to="/" replace />} />
    </Routes>
  )
}
