import { useEffect, useRef, useState } from 'react'
import {
  ChartNoAxesColumnIncreasing,
  CheckCheck,
  Film,
  LoaderCircle,
  Pause,
  Play,
  SkipBack,
  SkipForward,
} from 'lucide-react'
import CubeView from './CubeView'
import { displayTime, type Solve } from '../types'

const colors = ['#bafa77', '#6dd6b0', '#63cbbb', '#63b5c9', '#81a4dd', '#b39de4', '#e3b376']
export default function ReconstructionViewer({
  solve,
  percent,
}: {
  solve: Solve | null
  percent: number
}) {
  const [ms, setMs] = useState(0),
    [playing, setPlaying] = useState(false),
    [speed, setSpeed] = useState(1)
  const cursor = useRef(0)
  const seek = (v: number) => {
    cursor.current = v
    setMs(v)
  }
  useEffect(() => {
    seek(0)
    setPlaying(false)
  }, [solve?.id])
  useEffect(() => {
    if (!playing || !solve) return
    const start = performance.now(),
      initial = cursor.current
    let handle = 0
    const tick = () => {
      const next = Math.min(solve.duration, initial + (performance.now() - start) * speed)
      seek(next)
      if (next >= solve.duration) setPlaying(false)
      else handle = requestAnimationFrame(tick)
    }
    handle = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(handle)
  }, [playing, speed, solve])
  const moves = solve?.moves ?? []
  const next = moves.findIndex((m) => m.ms > ms),
    index = next < 0 ? moves.length : next
  const end = next >= 0 ? moves[next].ms : 0,
    begin = index > 0 ? moves[index - 1].ms : 0
  const fraction = next < 0 ? 0 : Math.max(0, 1 - (end - ms) / Math.max(1, Math.min(220, end - begin)))
  const jump = (i: number) => {
    setPlaying(false)
    seek(i <= 0 ? 0 : moves[Math.min(moves.length, i) - 1].ms)
  }
  const verified = solve?.status === 'verified'
  const phases = ['Cross', 'F2L', 'OLL', 'PLL'].map((name) => {
    const steps = solve?.steps.filter((s) => s.name.startsWith(name)) ?? []
    const ms = steps.reduce((sum, s) => sum + s.ms, 0),
      htm = steps.reduce((sum, s) => sum + s.htm, 0)
    return { name, ms, htm, tps: ms ? (htm * 1000) / ms : 0 }
  })
  return (
    <section id="reconstruction" className="card reconstruction">
      <div className="card-head">
        <h2>
          <Film />
          Reconstruction
        </h2>
        {verified && (
          <span className="pill green">
            <CheckCheck size={13} />
            Verified
          </span>
        )}
      </div>
      {!verified ? (
        <div className="recon-empty">
          {solve?.status === 'processing' ? (
            <LoaderCircle className="spin" />
          ) : (
            <ChartNoAxesColumnIncreasing />
          )}
          <div>
            <strong>
              {!solve
                ? 'Waiting for a solve'
                : solve.status === 'processing'
                  ? 'Reconstructing solve · ' + percent + '%'
                  : 'Time recorded · ' + displayTime(solve.duration)}
            </strong>
            <p>
              {solve?.reason ||
                (solve
                  ? 'Analyzing the buffered frames.'
                  : 'Your move replay and CFOP splits appear after a verified solve.')}
            </p>
          </div>
        </div>
      ) : (
        solve && (
          <>
            <div className="replay-layout">
              <div className="replay-cube">
                <CubeView setup={solve.scramble} alg={solve.algorithm} position={index + fraction} />
              </div>
              <div className="replay-detail">
                <div className="replay-time">{displayTime(solve.duration)}</div>
                <p className="secondary">
                  {new Date(solve.date).toLocaleString()} · {solve.cross} cross
                </p>
                <input
                  aria-label="Replay timeline"
                  type="range"
                  min={0}
                  max={solve.duration}
                  value={ms}
                  onChange={(e) => {
                    setPlaying(false)
                    seek(+e.target.value)
                  }}
                />
                <div className="transport">
                  <button
                    title="Previous move"
                    aria-label="Previous move"
                    onClick={() => jump(index - 1)}
                  >
                    <SkipBack />
                  </button>
                  <button
                    className="play"
                    aria-label={playing ? 'Pause replay' : 'Play replay'}
                    onClick={() => {
                      if (ms >= solve.duration) seek(0)
                      setPlaying(!playing)
                    }}
                  >
                    {playing ? <Pause /> : <Play />}
                  </button>
                  <button title="Next move" aria-label="Next move" onClick={() => jump(index + 1)}>
                    <SkipForward />
                  </button>
                  <select
                    aria-label="Playback speed"
                    value={speed}
                    onChange={(e) => setSpeed(+e.target.value)}
                  >
                    {[0.5, 1, 2].map((s) => (
                      <option key={s} value={s}>
                        {s}×
                      </option>
                    ))}
                  </select>
                  <small>
                    {index} / {moves.length}
                  </small>
                </div>
              </div>
            </div>
            <div className="breakdown">
              <h3>CFOP breakdown</h3>
              <div className="phase-bar">
                {solve.steps.map((s, i) => (
                  <div
                    key={s.name}
                    title={s.name + ' · ' + displayTime(s.ms)}
                    style={{ width: (100 * s.ms) / solve.duration + '%', background: colors[i] }}
                  />
                ))}
              </div>
              <div className="phase-totals">
                {phases.map((p) => (
                  <div key={p.name}>
                    <b>{p.name}</b>
                    <strong>{displayTime(p.ms)}</strong>
                    <small>
                      {p.htm} HTM · {p.tps.toFixed(2)} TPS
                    </small>
                  </div>
                ))}
              </div>
              <div className="table-scroll">
                <table>
                  <thead>
                    <tr>
                      {['Stage', 'Time', 'HTM', 'STM', 'TPS', 'Moves'].map((t) => (
                        <th key={t}>{t}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {solve.steps.map((s, i) => (
                      <tr key={s.name}>
                        <td>
                          <i style={{ background: colors[i] }} />
                          {s.name}
                        </td>
                        <td>{displayTime(s.ms)}</td>
                        <td>{s.htm}</td>
                        <td>{s.stm}</td>
                        <td>{s.tps.toFixed(2)}</td>
                        <td>
                          <div className="chips">
                            {moves.slice(s.start, s.end).map((m, j) => (
                              <button
                                key={j}
                                className={s.start + j === index - 1 ? 'active' : ''}
                                onClick={() => jump(s.start + j + 1)}
                              >
                                {m.move}
                              </button>
                            ))}
                            {s.htm === 0 ? '—' : ''}
                          </div>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                  <tfoot>
                    <tr>
                      <td>Overall</td>
                      <td>{displayTime(solve.duration)}</td>
                      <td>{moves.length}</td>
                      <td>{solve.steps.reduce((n, s) => n + s.stm, 0)}</td>
                      <td>{((moves.length * 1000) / Math.max(1, solve.duration)).toFixed(2)}</td>
                      <td>HTM / second</td>
                    </tr>
                  </tfoot>
                </table>
              </div>
            </div>
          </>
        )
      )}
    </section>
  )
}
