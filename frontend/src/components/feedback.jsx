import { createContext, useCallback, useContext, useRef, useState } from 'react'
import { CircleAlert, CircleCheck } from 'lucide-react'
import { Button, Modal, cx } from './ui'

const FeedbackContext = createContext(null)

/**
 * Toasts and in-page confirmation dialogs. Browser alert()/confirm() are avoided because
 * embedded previews block them.
 */
export function FeedbackProvider({ children }) {
  const [toasts, setToasts] = useState([])
  const [dialog, setDialog] = useState(null)
  const seq = useRef(0)

  const toast = useCallback((message, tone = 'success') => {
    const id = ++seq.current
    setToasts((list) => [...list.slice(-2), { id, message, tone }])
    setTimeout(() => setToasts((list) => list.filter((t) => t.id !== id)), 3500)
  }, [])

  const confirm = useCallback(
    ({ title = 'Are you sure?', message, confirmLabel = 'Confirm', danger = false }) =>
      new Promise((resolve) => setDialog({ title, message, confirmLabel, danger, resolve })),
    [],
  )

  const close = (result) => {
    dialog?.resolve(result)
    setDialog(null)
  }

  return (
    <FeedbackContext.Provider value={{ toast, confirm }}>
      {children}
      <div
        aria-live="polite"
        className="pointer-events-none fixed inset-x-0 z-[70] flex flex-col items-center gap-2 px-4"
        style={{ bottom: 'calc(5.5rem + env(safe-area-inset-bottom, 0px))' }}
      >
        {toasts.map((t) => (
          <div
            key={t.id}
            role="status"
            className="pointer-events-auto flex max-w-md items-center gap-2.5 rounded-xl bg-ink px-4 py-2.5 text-sm font-medium text-paper shadow-lg"
          >
            {t.tone === 'error' ? <CircleAlert className="size-4 shrink-0" /> : <CircleCheck className="size-4 shrink-0" />}
            {t.message}
          </div>
        ))}
      </div>
      <Modal
        open={Boolean(dialog)}
        title={dialog?.title}
        onClose={() => close(false)}
        footer={
          <>
            <Button variant="ghost" onClick={() => close(false)}>Cancel</Button>
            <Button variant={dialog?.danger ? 'dangerSolid' : 'primary'} onClick={() => close(true)}>
              {dialog?.confirmLabel}
            </Button>
          </>
        }
      >
        <p className={cx('text-sm leading-relaxed text-stone-700')}>{dialog?.message}</p>
      </Modal>
    </FeedbackContext.Provider>
  )
}

export const useFeedback = () => useContext(FeedbackContext)

/** Asks before deleting, then runs the delete; failures become an error toast. */
export function useConfirmDelete() {
  const { confirm, toast } = useFeedback()
  return useCallback(
    async (what, action) => {
      const ok = await confirm({
        title: `Delete ${what}?`,
        message: 'This cannot be undone.',
        confirmLabel: 'Delete',
        danger: true,
      })
      if (!ok) return false
      try {
        await action()
        toast('Deleted')
        return true
      } catch (err) {
        toast(err.message, 'error')
        return false
      }
    },
    [confirm, toast],
  )
}
