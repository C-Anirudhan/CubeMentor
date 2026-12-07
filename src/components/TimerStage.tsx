import { useEffect, useState } from 'react'
import { Box, Keyboard, Maximize2, MousePointer2, Timer } from 'lucide-react'
import { displayTime } from '../types'
import CubeView from './CubeView'
export type Phase = 'ready' | 'inspection' | 'solving' | 'processing' | 'done'
export default function TimerStage({
  phase,
  origin,
  last,
  press,
  setup,
  connected,
  disabled,
}: {
  phase: Phase
  origin: number
  last: number
  press: () => void
  setup: string
  connected: boolean
  disabled: boolean
}) {
  const [now, setNow] = useState(performance.now())
  useEffect(() => {
    if (phase !== 'inspection' && phase !== 'solving') return
    let handle = 0
    const tick = () => {
      setNow(performance.now())
      handle = requestAnimationFrame(tick)
    }
    tick()
    return () => cancelAnimationFrame(handle)
  }, [phase])
  const ms =
    phase === 'inspection'
      ? Math.max(0, origin - now)
      : phase === 'solving'
        ? Math.max(0, now - origin)
        : last
  const [main, frac] = displayTime(ms).split('.')
  const titles = {
    ready: 'Ready',
    inspection: 'Inspection',
    solving: 'Solving',
    processing: 'Processing',
    done: 'Stopped',
  }
  const prompt =
    phase === 'ready'
      ? 'start inspection'
      : phase === 'inspection'
        ? 'start solve'
        : phase === 'solving'
          ? 'stop timer'
          : phase === 'done'
            ? 'next scramble'
            : 'reconstructing solve'
  return (
    <>
      <section className={'card timer-card ' + phase}>
        <div className="card-head">
          <h2>
            <Timer />
            Solve timer
          </h2>
          <span className={'pill ' + (phase === 'ready' ? 'green' : '')}>
            <i />
            {titles[phase]}
          </span>
        </div>
        <div
          className={
            'clock ' +
            (phase === 'inspection' && ms <= 3000
              ? 'urgent'
              : phase === 'inspection' && ms <= 7000
                ? 'warn'
                : '')
          }
          aria-label={displayTime(ms)}
        >
          {main}
          <span>.{frac}</span>
        </div>
        <button className="key-hint" disabled={disabled || phase === 'processing'} onClick={press}>
          <kbd>
            <Keyboard size={13} />
            Space
          </kbd>
          <span>{prompt}</span>
        </button>
      </section>
      <section className="card viewport">
        <div className="card-head">
          <h2>
            <Box />
            Cube viewport
          </h2>
          <button
            className="icon-button"
            title="Toggle fullscreen cube"
            aria-label="Toggle fullscreen cube"
            onClick={(e) => {
              if (document.fullscreenElement) void document.exitFullscreen()
              else void e.currentTarget.closest('section')?.requestFullscreen()
            }}
          >
            <Maximize2 size={15} />
          </button>
        </div>
        <div className="cube-scene">
          <div className="ground" />
          <CubeView setup={setup} />
        </div>
        <footer>
          <span className="micro">
            <i className="dot" /> {connected ? 'TRACKED STATE' : 'SCRAMBLE PREVIEW'}
          </span>
          <span>
            <MousePointer2 size={12} />
            Drag to rotate
          </span>
        </footer>
      </section>
    </>
  )
}
