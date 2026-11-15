import { createContext, useCallback, useContext, useEffect, useState } from 'react'

const TasksContext = createContext(null)
const MAX_TASKS = 6

/**
 * Open tasks shown in the taskbar: lessons, books, notes and chats the student has opened,
 * most recent first, so they can jump back without hunting through menus.
 */
export function TasksProvider({ children }) {
  const [tasks, setTasks] = useState([])
  const [current, setCurrent] = useState(null)

  const openTask = useCallback(
    (task) => setTasks((list) => [task, ...list.filter((t) => t.key !== task.key)].slice(0, MAX_TASKS)),
    [],
  )
  const closeTask = useCallback((key) => setTasks((list) => list.filter((t) => t.key !== key)), [])
  const clearTasks = useCallback(() => setTasks([]), [])

  return (
    <TasksContext.Provider value={{ tasks, current, setCurrent, openTask, closeTask, clearTasks }}>
      {children}
    </TasksContext.Provider>
  )
}

export const useTasks = () => useContext(TasksContext)

/** Registers the page's current item as an open task, e.g. { key, kind, label, to }. */
export function useOpenTask(task) {
  const { openTask, setCurrent } = useContext(TasksContext)
  const key = task?.key
  const label = task?.label
  useEffect(() => {
    if (!key || !label) return
    openTask(task)
    setCurrent(key)
    return () => setCurrent((c) => (c === key ? null : c))
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, label])
}
