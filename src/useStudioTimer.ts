import { useCallback, useEffect, useRef, useState } from 'react'
import { randomScrambleForEvent } from 'cubing/scramble'
import type { Phase } from './components/TimerStage'
import { api, type Solve, type Studio } from './types'
import { analyze } from './utils/cfopAnalyzer'
import { deleteSolve, listSolves, putSolve } from './utils/db'

type Clock = { phase: Phase; origin: number; last: number; id: string; capture: boolean }
const initial: Clock = { phase: 'ready', origin: 0, last: 0, id: '', capture: false }
export function useStudioTimer(sound: boolean) {
  const [studio, setStudio] = useState<Studio | null>(null),
    [online, setOnline] = useState(false)
  const [clock, setClock] = useState<Clock>(initial),
    [scramble, setScramble] = useState('')
  const [solves, setSolves] = useState<Solve[]>([]),
    [selected, setSelected] = useState<string | null>(null)
  const [notice, setNotice] = useState(''),
    [generating, setGenerating] = useState(false)
  const current = useRef(clock),
    records = useRef<Solve[]>([]),
    sequence = useRef(''),
    engine = useRef<Studio | null>(null)
  const available = useRef(false),
    offset = useRef(0),
    busy = useRef(false),
    pending = useRef(Promise.resolve())
  const audio = useRef<AudioContext>(),
    warnings = useRef(0),
    alive = useRef(true)
  const update = (c: Clock) => {
    current.current = c
    if (alive.current) setClock(c)
  }
  const setAlg = (alg: string) => {
    sequence.current = alg
    if (alive.current) setScramble(alg)
  }
  const save = async (s: Solve) => {
    records.current = [s, ...records.current.filter((x) => x.id !== s.id)].sort(
      (a, b) => b.date - a.date,
    )
    setSolves(records.current)
    try {
      await putSolve(s)
    } catch {
      setNotice('Browser storage is unavailable. This solve is held in this tab.')
    }
  }
  const next = useCallback(async () => {
    if (busy.current || !['ready', 'done'].includes(current.current.phase)) return
    busy.current = true
    setGenerating(true)
    try {
      const alg = (await randomScrambleForEvent('333')).toString()
      if (available.current) await api('scramble', { scramble: alg })
      setAlg(alg)
      update({ ...initial })
      setNotice('')
    } catch (e) {
      setNotice((e as Error).message)
    } finally {
      busy.current = false
      setGenerating(false)
    }
  }, [])
  useEffect(() => {
    alive.current = true
    let disposed = false,
      delay: ReturnType<typeof setTimeout>,
      initialized = false,
      lastOnline = performance.now()
    const finishPending = async (s: Studio | null) => {
      for (const record of records.current.filter((r) => r.status === 'processing')) {
        if (s?.id === record.id && s.phase !== 'done') continue
        const r = s?.id === record.id ? s.result : null
        const result: Solve = {
          ...record,
          status: 'timed',
          reason: r?.reason || 'Capture session ended before verification.',
        }
        if (r?.verified) {
          try {
            Object.assign(result, analyze(record.scramble, r.moves, record.duration), {
              status: 'verified',
              moves: r.moves,
              algorithm: r.moves.map((m) => m.move).join(' '),
              reason: '',
            })
          } catch (e) {
            result.reason = (e as Error).message
          }
        }
        await save(result)
        if (current.current.id === record.id) update({ ...current.current, phase: 'done' })
      }
    }
    async function poll() {
      try {
        const before = performance.now(),
          s = await api<Studio>('state')
        if (disposed) return
        const after = performance.now()
        offset.current = s.clock - (before + after) / 2
        lastOnline = after
        available.current = true
        engine.current = s
        setOnline(true)
        setStudio(s)
        if (!initialized) {
          initialized = true
          if (s.scramble) setAlg(s.scramble)
          if (s.id && ['inspection', 'solving', 'processing', 'done'].includes(s.phase)) {
            const record = records.current.find((r) => r.id === s.id)
            update({
              phase: s.phase,
              origin: s.start - offset.current,
              last: record?.duration ?? 0,
              id: s.id,
              capture: true,
            })
            if (record) setSelected(record.id)
          }
        }
        if (!sequence.current) await next()
        else if (
          current.current.phase === 'ready' &&
          !busy.current &&
          s.scramble !== sequence.current &&
          ['ready', 'done'].includes(s.phase)
        )
          await api('scramble', { scramble: sequence.current })
        if (!busy.current) await finishPending(s)
        if (current.current.phase === 'processing' && s.phase === 'done' && s.id === current.current.id)
          update({ ...current.current, phase: 'done' })
      } catch {
        if (disposed) return
        available.current = false
        setOnline(false)
        if (current.current.phase === 'processing' && performance.now() - lastOnline > 15000) {
          const rec = records.current.find((r) => r.id === current.current.id)
          if (rec?.status === 'processing')
            await save({
              ...rec,
              status: 'timed',
              reason: 'The camera engine disconnected before returning a reconstruction.',
            })
          update({ ...current.current, phase: 'done', capture: false })
        }
        if (!sequence.current && !busy.current) {
          initialized = true
          await next()
        }
      } finally {
        if (!disposed) delay = setTimeout(poll, 220)
      }
    }
    ;(async () => {
      try {
        records.current = await listSolves()
        if (!disposed) setSolves(records.current)
      } catch {
        setNotice('Browser storage is unavailable. Solves will remain in this tab.')
      }
      if (!disposed) void poll()
    })()
    return () => {
      alive.current = false
      disposed = true
      clearTimeout(delay)
    }
  }, [next])
  function command(action: string, id: string, at: number, duration = 0) {
    const mapped = at + offset.current
    pending.current = pending.current.then(async () => {
      try {
        await api('timer', { id, action, at: mapped, duration })
      } catch (e) {
        if (current.current.id === id) {
          const rec = records.current.find((r) => r.id === id)
          if (rec && rec.status === 'processing')
            await save({ ...rec, status: 'timed', reason: (e as Error).message })
          update({
            ...current.current,
            capture: false,
            phase: current.current.phase === 'processing' ? 'done' : current.current.phase,
          })
          setNotice((e as Error).message)
        }
      }
    })
  }
  function press() {
    const c = current.current,
      now = performance.now()
    if (busy.current || !sequence.current || (available.current && engine.current?.calibrationRemaining))
      return
    if (c.phase === 'done') {
      void next()
      return
    }
    if (c.phase === 'ready') {
      if (sound) {
        try {
          audio.current ??= new AudioContext()
          void audio.current.resume()
        } catch {
          /* visual warnings remain active */
        }
      }
      warnings.current = 0
      const id = crypto.randomUUID(),
        capture = available.current
      update({ phase: 'inspection', origin: now + 15000, last: 0, id, capture })
      if (capture) command('inspect', id, now)
    } else if (c.phase === 'inspection' && now < c.origin) {
      update({ ...c, phase: 'solving', origin: now })
      if (c.capture) command('start', c.id, now)
    } else if (c.phase === 'solving' || c.phase === 'inspection') {
      const duration = Math.max(1, Math.round(now - c.origin))
      const record: Solve = {
        id: c.id,
        date: Date.now(),
        duration,
        scramble: sequence.current,
        status: c.capture ? 'processing' : 'timed',
        algorithm: '',
        moves: [],
        steps: [],
        reason: c.capture ? '' : 'Camera engine was offline.',
      }
      update({ ...c, phase: c.capture ? 'processing' : 'done', last: duration })
      void save(record)
      setSelected(record.id)
      if (c.capture) command('stop', c.id, now, duration)
    }
  }
  function cancel() {
    const c = current.current
    if (c.phase !== 'inspection') return
    if (c.capture) command('cancel', c.id, performance.now())
    update({ ...initial })
  }
  useEffect(() => {
    if (clock.phase !== 'inspection') return
    const check = () => {
      const c = current.current
      if (c.phase !== 'inspection') return
      const now = performance.now(),
        elapsed = 15000 + now - c.origin
      const warning = elapsed >= 12000 ? 2 : elapsed >= 8000 ? 1 : 0
      if (warning > warnings.current) {
        warnings.current = warning
        if (sound && audio.current) {
          const ctx = audio.current,
            osc = ctx.createOscillator(),
            gain = ctx.createGain()
          osc.frequency.value = warning === 1 ? 660 : 880
          gain.gain.setValueAtTime(0.09, ctx.currentTime)
          gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.16)
          osc.connect(gain)
          gain.connect(ctx.destination)
          osc.start()
          osc.stop(ctx.currentTime + 0.17)
        }
      }
      if (now >= c.origin) update({ ...c, phase: 'solving' })
    }
    const timer = setInterval(check, 16)
    return () => clearInterval(timer)
  }, [clock.phase, sound])
  async function remove(id: string) {
    try {
      await deleteSolve(id)
      records.current = records.current.filter((s) => s.id !== id)
      setSolves(records.current)
      if (selected === id) setSelected(null)
    } catch {
      setNotice('Could not delete this solve from browser storage.')
    }
  }
  return {
    studio,
    online,
    clock,
    scramble,
    solves,
    selected,
    setSelected,
    notice,
    setNotice,
    generating,
    next,
    press,
    cancel,
    remove,
  }
}
