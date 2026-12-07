import {
  Activity,
  Archive as ArchiveIcon,
  ChevronRight,
  Clock3,
  History,
  Search,
  Trash2,
  Trophy,
} from 'lucide-react'
import { useState } from 'react'
import { averageOf } from '../utils/db'
import { displayTime, type Solve } from '../types'

export function SessionStats({ solves }: { solves: Solve[] }) {
  const today = new Date().toDateString(),
    session = solves.filter((s) => new Date(s.date).toDateString() === today)
  const values = [
    averageOf(session, 5),
    averageOf(session, 12),
    session.length ? Math.min(...session.map((s) => s.duration)) : null,
    session.length ? session.reduce((sum, s) => sum + s.duration, 0) / session.length : null,
  ]
  return (
    <section className="card stats">
      <div className="card-head">
        <h2>
          <Activity />
          Session stats
        </h2>
        <span className="micro">TODAY</span>
      </div>
      <div className="stats-grid">
        {['Ao5', 'Ao12', 'Best', 'Mean'].map((name, i) => (
          <div key={name}>
            <span>
              {i === 2 && <Trophy size={12} />} {name}
            </span>
            <strong className={i === 2 ? 'lime' : ''}>
              {values[i] === null ? '—' : displayTime(values[i]!)}
            </strong>
          </div>
        ))}
      </div>
      <footer>
        <span>Solves this session</span>
        <b className="mono">{session.length.toString().padStart(2, '0')}</b>
      </footer>
    </section>
  )
}

export function ArchiveList({
  solves,
  selected,
  onSelect,
  onDelete,
  expanded = false,
}: {
  solves: Solve[]
  selected: string | null
  onSelect: (s: Solve) => void
  onDelete: (id: string) => void
  expanded?: boolean
}) {
  const [query, setQuery] = useState(''),
    [confirm, setConfirm] = useState('')
  const filter = query.trim().toLowerCase()
  const rows = solves.filter((s) =>
    [displayTime(s.duration), s.scramble, s.algorithm, s.status, new Date(s.date).toLocaleString()]
      .join(' ')
      .toLowerCase()
      .includes(filter),
  )
  return (
    <section className={'card archive ' + (expanded ? 'expanded' : '')}>
      <div className="card-head">
        <h2>
          <History />
          Solve archive
        </h2>
        <span className="count">{solves.length}</span>
      </div>
      <label className="search">
        <Search size={14} />
        <input
          type="search"
          value={query}
          placeholder="Search solves"
          aria-label="Search solves"
          onChange={(e) => setQuery(e.target.value)}
        />
      </label>
      {rows.length ? (
        <div className="archive-list">
          {rows.map((s) => (
            <div className={'archive-row ' + (s.id === selected ? 'selected' : '')} key={s.id}>
              <button className="solve-link" onClick={() => onSelect(s)}>
                <Clock3 size={15} />
                <span>
                  <b>{displayTime(s.duration)}</b>
                  <small>
                    {new Date(s.date).toLocaleDateString(undefined, { month: 'short', day: 'numeric' })}{' '}
                    ·{' '}
                    {new Date(s.date).toLocaleTimeString(undefined, {
                      hour: '2-digit',
                      minute: '2-digit',
                    })}
                  </small>
                </span>
                <ChevronRight size={14} />
              </button>
              <button
                className="delete"
                disabled={s.status === 'processing'}
                title="Delete solve"
                aria-label={'Delete solve ' + displayTime(s.duration)}
                onClick={() => setConfirm(s.id)}
              >
                <Trash2 size={13} />
              </button>
              {confirm === s.id && (
                <div className="confirm">
                  Delete this solve?{' '}
                  <button
                    onClick={() => {
                      onDelete(s.id)
                      setConfirm('')
                    }}
                  >
                    Delete
                  </button>
                  <button onClick={() => setConfirm('')}>Keep</button>
                </div>
              )}
            </div>
          ))}
        </div>
      ) : (
        <div className="archive-empty">
          <div className="empty-icon">
            <ArchiveIcon size={22} />
          </div>
          <strong>{query ? 'No matching solves' : 'No solves yet'}</strong>
          <p>{query ? 'Try a time, date, or move.' : 'Completed solves appear here.'}</p>
        </div>
      )}
      <footer>
        <i className="dot dim" />
        Stored on this device
      </footer>
    </section>
  )
}
