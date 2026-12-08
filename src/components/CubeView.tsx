import { useEffect, useRef, useState } from 'react'
import {
  TwistyPlayer,
  type ExperimentalLeafIndex as Leaf,
  type ExperimentalMillisecondTimestamp as Timestamp,
} from 'cubing/twisty'

// App supplies canonical face turns followed by the current whole-cube pose.
// Express every turn in the displayed frame so it can animate with that pose in place.
function liveTimeline(setup: string) {
  const tokens = setup.trim().split(/\s+/).filter(Boolean)
  const moves = tokens.filter(token => !/^[xyz]/.test(token))
  const rotations = tokens.slice(moves.length)
  const cycles: Record<string, string> = { x: 'FUBD', y: 'RFLB', z: 'URDL' }
  const alg = moves.map(move => {
    let face = move[0]
    for (const rotation of rotations) {
      const cycle = cycles[rotation[0]]
      const index = cycle.indexOf(face)
      const steps = rotation.endsWith("'") ? 3 : rotation.endsWith('2') ? 2 : 1
      if (index >= 0) face = cycle[(index + steps) % 4]
    }
    return face + move.slice(1)
  }).join(' ')
  return { moves, orientation: rotations.join(' '), alg }
}

export default function CubeView({
  setup,
  alg,
  position = 0,
}: {
  setup: string
  alg?: string
  position?: number
}) {
  const host = useRef<HTMLDivElement>(null),
    player = useRef<TwistyPlayer>()
  const previousMoves = useRef<string[] | null>(null)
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
    if (alg === undefined) {
      const live = liveTimeline(setup)
      const previous = previousMoves.current
      const appended = previous !== null && previous.length < live.moves.length &&
        previous.every((token, index) => token === live.moves[index])
      previousMoves.current = live.moves
      p.pause()
      p.experimentalSetupAlg = live.orientation
      p.alg = live.alg
      if (appended) {
        p.tempoScale = 4
        p.experimentalModel.indexer.get().then(indexer => {
          if (!active) return
          p.timestamp = indexer.indexToMoveStartTimestamp(previous.length as Leaf)
          p.play()
        }).catch(() => { if (active) setProblem('The live move could not be animated.') })
      } else {
        p.timestamp = 'end'
      }
      return () => { active = false }
    }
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
