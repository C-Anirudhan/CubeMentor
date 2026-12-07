import { RefreshCw, Route, Undo2 } from 'lucide-react'
export default function ScrambleDisplay({
  scramble,
  completed,
  recovery,
  disabled,
  onNext,
}: {
  scramble: string
  completed: number
  recovery: string[] | null
  disabled: boolean
  onNext: () => void
}) {
  const moves = scramble.split(' ').filter(Boolean)
  return (
    <section className="card scramble">
      <div className="card-head">
        <h2>
          <Route />
          Scramble
        </h2>
        <button className="quiet" onClick={onNext} disabled={disabled}>
          <RefreshCw size={14} />
          New scramble
        </button>
      </div>
      <div className="tokens" aria-label="Scramble sequence">
        {moves.length ? (
          moves.map((m, i) => (
            <span className={i < completed ? 'complete' : i === completed ? 'current' : ''} key={i}>
              {m}
            </span>
          ))
        ) : (
          <small>Generating scramble…</small>
        )}
      </div>
      <footer>
        <span className="micro">3×3×3 · RANDOM STATE</span>
        <span className="mono">
          {completed} / {moves.length}
        </span>
      </footer>
      {(recovery === null || recovery.length > 0) && (
        <div className="recovery" role="status">
          <Undo2 size={15} />
          {recovery === null ? 'Finding shortest recovery…' : 'Recover  ' + recovery.join('  ')}
        </div>
      )}
    </section>
  )
}
