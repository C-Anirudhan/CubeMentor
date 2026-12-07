import { openDB, type DBSchema } from 'idb'
import type { Solve } from '../types'

interface Archive extends DBSchema {
  solves: { key: string; value: Solve; indexes: { date: number } }
}
const db = openDB<Archive>('cubementor-studio', 1, {
  upgrade(store) {
    store.createObjectStore('solves', { keyPath: 'id' }).createIndex('date', 'date')
  },
})
export const listSolves = async () => (await (await db).getAllFromIndex('solves', 'date')).reverse()
export const putSolve = async (solve: Solve) => {
  await (await db).put('solves', solve)
}
export const deleteSolve = async (id: string) => {
  await (await db).delete('solves', id)
}
export function averageOf(solves: Solve[], count: number) {
  if (solves.length < count) return null
  const times = solves
    .slice(0, count)
    .map((s) => s.duration)
    .sort((a, b) => a - b)
    .slice(1, -1)
  return times.reduce((a, b) => a + b, 0) / times.length
}
