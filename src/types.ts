export type Move = { move: string; ms: number; stm?: number }
export type Step = {
  name: string
  start: number
  end: number
  ms: number
  htm: number
  stm: number
  tps: number
}
export type Solve = {
  id: string
  date: number
  duration: number
  scramble: string
  status: 'verified' | 'timed' | 'processing'
  algorithm: string
  moves: Move[]
  steps: Step[]
  cross?: string
  reason: string
}
export type Studio = {
  phase: 'ready' | 'inspection' | 'solving' | 'processing' | 'done'
  id: string | null
  connected: boolean
  fps: number
  hardware: { device: string; opencvCuda: boolean; torchCuda: boolean }
  ip: string
  scramble: string
  observed: string
  completed: number
  recovery: string[] | null
  hint: string
  percent: number
  result: { verified: boolean; moves: Move[]; reason: string } | null
  gridScale: number
  calibrationRemaining: number
  calibrationNote: string
  calibrated: boolean
  bufferMiB: number
  problem: string
  clock: number
  start: number
}
export function displayTime(ms: number) {
  const n = Math.max(0, Math.floor(ms))
  return (
    Math.floor(n / 60000) +
    ':' +
    String(Math.floor(n / 1000) % 60).padStart(2, '0') +
    '.' +
    String(n % 1000).padStart(3, '0')
  )
}
export async function api<T>(path: string, body?: unknown): Promise<T> {
  const res = await fetch(
    '/api/' + path,
    body === undefined
      ? { cache: 'no-store', signal: AbortSignal.timeout(8000) }
      : {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body),
          signal: AbortSignal.timeout(12000),
        },
  )
  if (!res.ok) {
    const error = await res.json().catch(() => null)
    throw new Error(
      typeof error?.detail === 'string'
        ? error.detail
        : 'Camera engine unavailable (' + res.status + ').',
    )
  }
  return res.json()
}
