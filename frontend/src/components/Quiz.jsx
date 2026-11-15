import { useState } from 'react'
import { CircleCheck, CircleX, RotateCcw } from 'lucide-react'
import { Button, cx } from './ui'

/** Self-check quiz: pick an option, see instantly whether it was right and why. */
export default function Quiz({ questions }) {
  const [answers, setAnswers] = useState({})
  const answered = Object.keys(answers).length
  const score = questions.filter((q, i) => answers[i] === q.answer_index).length

  return (
    <div className="space-y-5">
      {questions.map((q, i) => {
        const picked = answers[i]
        const done = picked !== undefined
        return (
          <fieldset key={i} className="rounded-xl border border-line bg-surface p-4">
            <legend className="float-left mb-3 w-full font-semibold">
              <span className="mr-2 text-accent-700">{i + 1}.</span>
              {q.question}
            </legend>
            <div className="clear-both grid gap-2">
              {q.options.map((option, j) => {
                const isAnswer = j === q.answer_index
                return (
                  <button
                    key={j}
                    type="button"
                    disabled={done}
                    onClick={() => setAnswers((a) => ({ ...a, [i]: j }))}
                    className={cx(
                      'flex items-center gap-3 rounded-lg border px-3 py-2.5 text-left text-sm transition-colors',
                      !done && 'border-line hover:border-brand-400 hover:bg-brand-50',
                      done && isAnswer && 'border-brand-500 bg-brand-50 font-medium text-accent-900',
                      done && !isAnswer && picked === j && 'border-red-300 bg-red-50 text-red-900',
                      done && !isAnswer && picked !== j && 'border-line text-stone-500',
                    )}
                  >
                    <span className="grid size-6 shrink-0 place-items-center rounded-full border border-current text-xs font-semibold">
                      {String.fromCharCode(65 + j)}
                    </span>
                    <span className="flex-1">{option}</span>
                    {done && isAnswer && <CircleCheck className="size-4 text-accent-600" />}
                    {done && !isAnswer && picked === j && <CircleX className="size-4 text-red-600" />}
                  </button>
                )
              })}
            </div>
            {done && q.explanation && (
              <p className="mt-3 rounded-lg bg-stone-50 px-3 py-2 text-sm text-stone-700">
                <span className="font-semibold">{picked === q.answer_index ? 'Correct. ' : 'Not quite. '}</span>
                {q.explanation}
              </p>
            )}
          </fieldset>
        )
      })}

      {answered === questions.length && questions.length > 0 && (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl bg-brand-800 px-5 py-4 text-white">
          <p className="font-semibold">
            You scored {score} out of {questions.length}.{' '}
            <span className="font-normal text-accent-100">
              {score === questions.length ? 'Excellent work!' : score >= questions.length / 2 ? 'Good effort. Review the ones you missed.' : 'Read the lesson again and retry.'}
            </span>
          </p>
          <Button variant="secondary" size="sm" icon={RotateCcw} onClick={() => setAnswers({})}>
            Try again
          </Button>
        </div>
      )}
    </div>
  )
}
