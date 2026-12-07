import type { Move, Step } from '../types'

// Positions are fixed in the cube-center reference frame, including after regrips.
const faces = 'URFDLB'
const normals = [
  [0, 1, 0],
  [1, 0, 0],
  [0, 0, 1],
  [0, -1, 0],
  [-1, 0, 0],
  [0, 0, -1],
]
const rights = [
  [1, 0, 0],
  [0, 0, -1],
  [1, 0, 0],
  [1, 0, 0],
  [0, 0, 1],
  [-1, 0, 0],
]
const downs = [
  [0, 0, 1],
  [0, -1, 0],
  [0, -1, 0],
  [0, 0, -1],
  [0, -1, 0],
  [0, -1, 0],
]
const dot = (a: number[], b: number[]) => a.reduce((s, v, i) => s + v * b[i], 0)
const cross = (a: number[], b: number[]) => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
]
const stickers = Array.from({ length: 54 }, (_, i) => {
  const face = Math.floor(i / 9),
    n = normals[face],
    row = Math.floor((i % 9) / 3) - 1,
    col = (i % 3) - 1
  return { face, n, p: n.map((x, j) => x + rights[face][j] * col + downs[face][j] * row) }
})
const key = (p: number[], n: number[]) => p.join(',') + '/' + n.join(',')
const locations = new Map(stickers.map(({ p, n }, i) => [key(p, n), i]))
const permutations = new Map<string, number[]>()
normals.forEach((axis, f) => {
  const rot = (v: number[]) => cross(axis, v).map((x, j) => dot(axis, v) * axis[j] - x)
  const q = stickers.map((_, i) => i)
  stickers.forEach(({ p, n }, i) => {
    if (dot(p, axis) === 1) q[locations.get(key(rot(p), rot(n)))!] = i
  })
  let perm = stickers.map((_, i) => i)
  for (const suffix of ['', '2', "'"]) {
    perm = q.map((i) => perm[i])
    permutations.set(faces[f] + suffix, perm)
  }
})
function turn(state: number[], move: string) {
  const perm = permutations.get(move)
  if (!perm) throw Error('Unsupported reconstruction turn: ' + move)
  return perm.map((i) => state[i])
}
function stableBoundary(states: number[][], predicate: (s: number[]) => boolean) {
  for (let i = states.length - 1; i >= 0; i--) if (!predicate(states[i])) return i + 1
  return 0
}
function milestones(states: number[][], f: number) {
  const axis = normals[f],
    indexes = stickers.map((_, i) => i)
  const solved = (s: number[], ids: number[]) => ids.every((i) => s[i] === stickers[i].face)
  const edgeIds = indexes.filter(
    (i) => dot(stickers[i].p, axis) === 1 && dot(stickers[i].p, stickers[i].p) === 2,
  )
  const crossEnd = stableBoundary(states, (s) => solved(s, edgeIds))
  const corners = stickers.filter(({ p, face }) => face === f && dot(p, p) === 3)
  const pairs = corners
    .map(({ p }) => {
      const edge = p.map((v, j) => v - axis[j])
      const ids = indexes.filter((i) => [p.join(), edge.join()].includes(stickers[i].p.join()))
      return Math.max(
        crossEnd,
        stableBoundary(states, (s) => solved(s, ids)),
      )
    })
    .sort((a, b) => a - b)
  const last = axis.map((x) => -x),
    top = normals.findIndex((n) => dot(n, last) === 1)
  const oriented = stableBoundary(states, (s) => s.slice(top * 9, top * 9 + 9).every((v) => v === top))
  return [crossEnd, ...pairs, Math.max(pairs[3], oriented), states.length - 1]
}
function earlier(a: number[], b: number[]) {
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return a[i] < b[i]
  return false
}
export function analyze(scramble: string, moves: Move[], duration: number) {
  const solved = stickers.map((s) => s.face)
  let state = scramble.trim().split(/\s+/).filter(Boolean).reduce(turn, solved)
  const states = [state],
    physicalEnds = [0]
  moves.forEach((event, i) => {
    state = turn(state, event.move)
    if (moves[i + 1]?.stm !== 0) {
      states.push(state)
      physicalEnds.push(i + 1)
    }
  })
  if (!state.every((x, i) => x === solved[i])) throw Error('Replay did not finish solved.')
  let face = 3,
    ends = milestones(states, face)
  for (const f of [0, 1, 2, 4, 5]) {
    const candidate = milestones(states, f)
    if (earlier(candidate, ends)) {
      face = f
      ends = candidate
    }
  }
  const names = ['Cross', 'F2L · 1', 'F2L · 2', 'F2L · 3', 'F2L · 4', 'OLL', 'PLL']
  let start = 0,
    previous = 0
  const steps: Step[] = ends.map((boundary, i) => {
    const end = physicalEnds[boundary]
    const time = end === moves.length ? duration : end ? Math.min(duration, moves[end - 1].ms) : 0
    const htm = end - start,
      stm = moves.slice(start, end).reduce((n, m) => n + (m.stm ?? 1), 0),
      ms = time - previous
    const step = { name: names[i], start, end, ms, htm, stm, tps: ms ? (1000 * htm) / ms : 0 }
    start = end
    previous = time
    return step
  })
  return { steps, cross: ['white', 'red', 'green', 'yellow', 'orange', 'blue'][face] }
}
