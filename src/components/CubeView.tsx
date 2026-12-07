import { useEffect, useRef, useState } from 'react'
import {
  TwistyPlayer,
  type ExperimentalLeafIndex as Leaf,
  type ExperimentalMillisecondTimestamp as Timestamp,
} from 'cubing/twisty'

export default function CubeView({
  setup,
  alg = '',
  position = 0,
}: {
  setup: string
  alg?: string
  position?: number
}) {
  const host = useRef<HTMLDivElement>(null),
    player = useRef<TwistyPlayer>()
  const times = useRef<number[]>([]),
    pos = useRef(position)
  const [problem, setProblem] = useState('')
  function seek() {
    const t = times.current,
      p = Math.min(Math.max(0, pos.current), t.length - 1)
    if (player.current && t.length)
      player.current.timestamp = (t[Math.floor(p)] +
        (p % 1) * (t[Math.ceil(p)] - t[Math.floor(p)])) as Timestamp
  }
  useEffect(() => {
    const p = new TwistyPlayer({
      puzzle: '3x3x3',
      visualization: '3D',
      background: 'none',
      controlPanel: 'none',
      hintFacelets: 'none',
      experimentalInitialHintFaceletsAnimation: 'none',
      viewerLink: 'none',
      cameraLatitude: 24,
      cameraLongitude: 34,
    })
    p.indexer = 'tree'
    player.current = p
    host.current?.appendChild(p)
    return () => {
      p.pause()
      p.remove()
      player.current = undefined
    }
  }, [])
  useEffect(() => {
    const p = player.current
    if (!p) return
    let active = true
    times.current = []
    p.experimentalSetupAlg = setup
    p.alg = alg
    p.timestamp = 'start'
    p.experimentalModel.indexer
      .get()
      .then((i) => {
        if (!active) return
        const n = alg.trim() ? alg.trim().split(/\s+/).length : 0
        times.current = Array.from({ length: n + 1 }, (_, j) =>
          j === n ? i.algDuration() : i.indexToMoveStartTimestamp(j as Leaf),
        )
        seek()
      })
      .catch(() => {
        if (active) setProblem('The 3D player could not load this sequence.')
      })
    return () => {
      active = false
    }
  }, [setup, alg])
  useEffect(() => {
    pos.current = position
    seek()
  }, [position])
  return (
    <div ref={host} className="cube-host" aria-label="Interactive 3D cube">
      {problem}
    </div>
  )
}
