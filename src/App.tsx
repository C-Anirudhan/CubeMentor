import { useEffect, useState } from 'react'
import { motion } from 'framer-motion'
import {
  Archive,
  AudioLines,
  Box,
  ChevronRight,
  Cpu,
  LayoutDashboard,
  Radio,
  VolumeX,
  X,
} from 'lucide-react'
import { ArchiveList, SessionStats } from './components/Archive'
import CameraHUD from './components/CameraHUD'
import ReconstructionViewer from './components/ReconstructionViewer'
import ScrambleDisplay from './components/ScrambleDisplay'
import TimerStage from './components/TimerStage'
import { useStudioTimer } from './useStudioTimer'
import type { Solve } from './types'

export default function App() {
  const [sound, setSound] = useState(() => localStorage.getItem('cubementor-audio') !== 'off'),
    [tab, setTab] = useState<'studio' | 'archive'>('studio')
  const app = useStudioTimer(sound),
    { studio, clock } = app
  const ready = clock.phase === 'ready' || clock.phase === 'done',
    paired = !!studio?.connected && app.online
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (
        e.repeat ||
        e.ctrlKey ||
        e.altKey ||
        e.metaKey ||
        tab !== 'studio' ||
        document.querySelector('[role=dialog]') ||
        (e.target instanceof HTMLElement &&
          (e.target.isContentEditable || ['INPUT', 'SELECT', 'TEXTAREA'].includes(e.target.tagName)))
      )
        return
      if (e.code === 'Space') {
        e.preventDefault()
        app.press()
      }
      if (e.code === 'Escape') app.cancel()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  })
  const select = (s: Solve) => {
    app.setSelected(s.id)
    requestAnimationFrame(() =>
      document.getElementById('reconstruction')?.scrollIntoView({ behavior: 'smooth', block: 'start' }),
    )
  }
  const selected = app.solves.find((s) => s.id === app.selected) ?? null
  const archiveProps = {
    solves: app.solves,
    selected: app.selected,
    onSelect: select,
    onDelete: app.remove,
  }
  const synced = studio?.scramble === app.scramble
  const liveOrientation = clock.phase === 'ready' && studio?.phase === 'ready' &&
    'orientation' in studio && typeof studio.orientation === 'string' ? studio.orientation : ''
  // Observed moves are in the cube's canonical frame. Rotate the completed pattern for display.
  const cubeSetup = paired && synced ? [studio!.observed, liveOrientation].filter(Boolean).join(' ') : app.scramble
  return (
    <>
      <header className="topbar">
        <div className="top-inner">
          <div className="wordmark">
            <img src="/cube.svg" alt="" />
            Cube<span>Mentor</span>
          </div>
          <nav aria-label="Workspace">
            <button className={tab === 'studio' ? 'active' : ''} onClick={() => setTab('studio')}>
              <LayoutDashboard />
              Studio
            </button>
            <button
              disabled={!ready}
              className={tab === 'archive' ? 'active' : ''}
              onClick={() => setTab('archive')}
            >
              <Archive />
              Archive
            </button>
          </nav>
          <div className="online">
            <i className={'dot ' + (app.online ? '' : 'dim')} />
            {app.online ? 'Engine online' : 'Engine offline'}
          </div>
          <button
            className="sound-button"
            title="Toggle inspection audio"
            aria-label="Toggle inspection audio"
            aria-pressed={sound}
            onClick={() => {
              setSound(!sound)
              localStorage.setItem('cubementor-audio', sound ? 'off' : 'on')
            }}
          >
            {sound ? <AudioLines /> : <VolumeX />}
          </button>
        </div>
      </header>
      <main>
        <div className="workspace-path">
          Workspace <ChevronRight size={12} />
          <span>{tab === 'studio' ? 'Studio' : 'Archive'}</span>
        </div>
        <div className="page-title">
          <div>
            <h1>
              {tab === 'studio' ? 'Solve studio' : 'Solve archive'}
              <span>.</span>
            </h1>
            <p>
              {tab === 'studio'
                ? 'Speedcubing timer & vision reconstruction'
                : 'Your locally saved sessions and reconstructions'}
            </p>
          </div>
          <span className="puzzle-pill">
            <Box size={16} />
            3×3×3 <b /> Freestyle
          </span>
        </div>
        {app.notice && (
          <div role="alert" className="notice">
            {app.notice}
            <button
              className="icon-button"
              aria-label="Dismiss message"
              onClick={() => app.setNotice('')}
            >
              <X size={14} />
            </button>
          </div>
        )}
        {tab === 'studio' ? (
          <motion.div
            className="bento"
            initial={{ opacity: 0, y: 5 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.22 }}
          >
            <aside className="left-column">
              <SessionStats solves={app.solves} />
              <ArchiveList {...archiveProps} />
            </aside>
            <div className="center-column">
              <ScrambleDisplay
                scramble={app.scramble}
                completed={synced ? (studio?.completed ?? 0) : 0}
                recovery={synced ? studio!.recovery : []}
                disabled={!ready || app.generating}
                onNext={() => void app.next()}
              />
              <TimerStage
                phase={clock.phase}
                origin={clock.origin}
                last={clock.last}
                press={app.press}
                setup={cubeSetup}
                connected={paired}
                disabled={!app.scramble || app.generating || !!studio?.calibrationRemaining}
              />
            </div>
            <CameraHUD studio={studio} online={app.online} ready={clock.phase === 'ready'} />
          </motion.div>
        ) : (
          <ArchiveList {...archiveProps} expanded />
        )}
        <ReconstructionViewer solve={selected} percent={studio?.percent ?? 0} />
        <div className="system-line">
          <span>
            <Cpu size={13} />
            {studio?.hardware.device ?? 'Camera engine offline'}
          </span>
          <span>
            <Radio size={13} />
            {paired ? studio!.fps + ' FPS · WebRTC' : 'Local workspace'}
          </span>
        </div>
      </main>
    </>
  )
}
