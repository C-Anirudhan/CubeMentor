import { useEffect, useRef, useState } from 'react'
import {
  Aperture,
  Camera,
  Check,
  Eye,
  EyeOff,
  Focus,
  ScanLine,
  SlidersHorizontal,
  X,
} from 'lucide-react'
import { api, type Studio } from '../types'

interface TrackingOverlay {
  dots: number[][]
  status?: string
  locked: boolean
  box?: number[]
  faces?: { name: string; at: number[]; support: number; polygon?: number[][] }[]
  lastMove?: string
}

async function waitIce(peer: RTCPeerConnection) {
  if (peer.iceGatheringState === 'complete') return
  await new Promise<void>((resolve, reject) => {
    const finish = () => {
      if (peer.iceGatheringState === 'complete') {
        clearTimeout(timer)
        peer.removeEventListener('icegatheringstatechange', finish)
        resolve()
      }
    }
    const timer = setTimeout(() => {
      peer.removeEventListener('icegatheringstatechange', finish)
      reject(Error('Preview negotiation timed out.'))
    }, 8000)
    peer.addEventListener('icegatheringstatechange', finish)
    finish()
  })
}
export default function CameraHUD({
  studio,
  online,
  ready,
}: {
  studio: Studio | null
  online: boolean
  ready: boolean
}) {
  const [show, setShow] = useState(false),
    [modal, setModal] = useState(false),
    [error, setError] = useState(''),
    [help, setHelp] = useState(false),
    [aspect, setAspect] = useState(4 / 3)
  const video = useRef<HTMLVideoElement>(null),
    connected = !!studio?.connected && online
  const [tracking, setTracking] = useState<TrackingOverlay>({
    dots: [],
    locked: false,
  })
  useEffect(() => {
    if (!connected) setShow(false)
  }, [connected])
  useEffect(() => {
    if (!show || !connected) return
    const pc = new RTCPeerConnection({ iceServers: [] })
    const feedback = pc.createDataChannel('stickers', { ordered: true, maxRetransmits: 0 })
    let expiry: ReturnType<typeof setTimeout>
    feedback.onmessage = ({ data }) => {
      if (disposed) return
      clearTimeout(expiry)
      setTracking(JSON.parse(data))
      expiry = setTimeout(() => setTracking({ dots: [], locked: false }), 350)
    }
    let disposed = false,
      id = ''
    const release = (s: string) => {
      void fetch('/api/preview/' + s, { method: 'DELETE' }).catch(() => {})
    }
    pc.ontrack = (e) => {
      if (video.current) video.current.srcObject = new MediaStream([e.track])
    }
    pc.onconnectionstatechange = () => {
      if (!disposed && pc.connectionState === 'failed') {
        setError('Preview disconnected. Reopen it to reconnect.')
        setShow(false)
      }
    }
    ;(async () => {
      pc.addTransceiver('video', { direction: 'recvonly' })
      await pc.setLocalDescription(await pc.createOffer())
      await waitIce(pc)
      if (disposed) return
      const answer = await api<RTCSessionDescriptionInit & { peerId: string }>(
        'preview/offer',
        pc.localDescription,
      )
      id = answer.peerId
      if (disposed) {
        release(id)
        return
      }
      await pc.setRemoteDescription(answer)
    })().catch((e) => {
      if (!disposed) {
        setError(e.message)
        setShow(false)
      }
    })
    return () => {
      disposed = true
      clearTimeout(expiry)
      setTracking({ dots: [], locked: false })
      pc.close()
      if (id) release(id)
    }
  }, [show, connected])
  const [gridDraft, setGridDraft] = useState<number | null>(null)
  const queuedScale = useRef<number | null>(null)
  const savingScale = useRef(false)
  async function adjustGrid(value: number) {
    setGridDraft(value)
    queuedScale.current = value
    if (savingScale.current) return
    savingScale.current = true
    try {
      while (queuedScale.current !== null) {
        const scale = queuedScale.current
        queuedScale.current = null
        await api('grid-scale', { scale })
      }
    } catch (e) {
      queuedScale.current = null
      setGridDraft(null)
      setError(e instanceof Error ? e.message : 'Grid adjustment failed.')
    } finally {
      savingScale.current = false
    }
  }
  useEffect(() => {
    if (studio?.gridScale === gridDraft && !savingScale.current) setGridDraft(null)
  }, [studio, gridDraft])
  const scale = gridDraft ?? studio?.gridScale ?? 1
  const remaining = studio?.calibrationRemaining ?? 0
  const [startingScan, setStartingScan] = useState(false)
  async function calibrate() {
    setStartingScan(true)
    setError('')
    try {
      await api('calibrate', {})
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Calibration failed.')
    } finally {
      setStartingScan(false)
    }
  }
  return (
    <aside className="right-column">
      <section className="card camera-card">
        <div className="card-head">
          <h2>
            <Camera />
            Camera link
          </h2>
          <i className={'dot ' + (connected ? '' : 'dim')} />
        </div>
        {connected ? (
          <>
            {show ? (
              <div className="live-frame" style={{ aspectRatio: aspect }}>
                <video
                  ref={video}
                  autoPlay
                  playsInline
                  muted
                  onLoadedMetadata={(e) =>
                    setAspect(e.currentTarget.videoWidth / e.currentTarget.videoHeight)
                  }
                />
                <svg
                  aria-label="Detected cube stickers"
                  viewBox="0 0 1000 1000"
                  preserveAspectRatio="none"
                >
                  {tracking.box && <rect x={tracking.box[0]*1000} y={tracking.box[1]*1000}
                    width={(tracking.box[2]-tracking.box[0])*1000} height={(tracking.box[3]-tracking.box[1])*1000}
                    fill="none" stroke="#86efac" strokeWidth="4"/>}
                  {tracking.faces?.map((face, i) => face.polygon && (
                    <polygon key={i} points={face.polygon.map(([x, y]) => [1000*x, 1000*y].join(',')).join(' ')}
                      fill="none" stroke="#86efac" strokeWidth="2" />
                  ))}
                  {tracking.faces?.map((f,i)=><text key={i} x={1000*f.at[0]} y={1000*f.at[1]-12}
                    fontSize="38" fill="white" stroke="#111" strokeWidth="4" paintOrder="stroke">{f.name} {Math.round(100*f.support)}%</text>)}
                  {tracking.lastMove && <text x="18" y="54" fontSize="44" fill="white" stroke="#111" strokeWidth="5" paintOrder="stroke">Last {tracking.lastMove}</text>}
                </svg>
              </div>
            ) : (
              <div className="camera-rest">
                <Camera size={32} />
                <b>Camera paired</b>
                <small>{studio?.fps} FPS · Local Wi-Fi</small>
              </div>
            )}
            <div className="mx-3 my-3 flex flex-wrap gap-2">
              <button
                className="outline"
                onClick={() => {
                  setError('')
                  setShow(!show)
                }}
              >
                {show ? <EyeOff /> : <Eye />}
                {show ? 'Hide live video' : 'Show live video'}
              </button>
              <button className="outline" disabled={!ready || startingScan || remaining > 0} onClick={calibrate}>
                <Focus /> Calibrate Colors (5s)
              </button>
            </div>
            {(startingScan || remaining > 0) && (
              <div role="status" className="mx-3 mb-3 rounded bg-zinc-800 p-2 text-sm">
                Calibrating &middot; {startingScan ? 5 : Math.ceil(remaining)}s &middot; Rotate to show all six colors.
              </div>
            )}
            {studio?.calibrationNote && remaining === 0 && (
              <p role="status" className="secondary">{studio.calibrationNote}</p>
            )}
            <p className="secondary">
              {studio?.phase === 'solving'
                ? 'Recording solve in RAM'
                : studio?.phase === 'ready'
                  ? 'Tracking cube'
                  : 'Camera connected'}
            </p>
            {studio?.phase === 'ready' && (
              <p className="secondary">{tracking.status || studio.hint}</p>
            )}
          </>
        ) : (
          <>
            <div className="qr-pad">
              <div className="qr-corners">
                {online ? (
                  <img src="/api/qr" alt="Scan with the phone to pair its camera" />
                ) : (
                  <ScanLine size={75} />
                )}
              </div>
            </div>
            <h3>{online ? 'Pair your phone' : 'Camera engine offline'}</h3>
            <p className="secondary">
              {online
                ? 'Scan the code with your rear camera on the same Wi-Fi network.'
                : 'Start the local backend to enable camera pairing.'}
            </p>
            <button className="quiet help" onClick={() => setHelp(!help)}>
              {help ? 'Close pairing setup' : 'Pairing setup'}
            </button>
            {help && (
              <div className="help-body">
                Transfer the{' '}
                <a href="/api/ca" download>
                  local CA certificate
                </a>{' '}
                to your phone and trust it. Scan the code, allow camera access, then tap Connect rear
                camera.
              </div>
            )}
          </>
        )}
        {error && (
          <p role="alert" className="error">
            {error}
          </p>
        )}
      </section>
      <section className="card calibration">
        <div className="card-head">
          <h2>
            <SlidersHorizontal />
            Color calibration
          </h2>
        </div>
        <div className="swatches">
          {['#e7e8e5', '#f4d349', '#ff913e', '#ed5958', '#53bf84', '#558bea'].map((c) => (
            <i key={c} style={{ background: c }} />
          ))}
        </div>
        <p className="secondary">
          {studio?.calibrated
            ? 'Six sticker colors locked to this lighting.'
            : 'Tune sticker detection to your lighting and filter purple internals.'}
        </p>
        <button
          className="outline wide"
          disabled={!connected || !ready || startingScan || remaining > 0}
          onClick={() => {
            setModal(true)
            setError('')
          }}
        >
          <Focus />
          Calibrate cube colors
        </button>
        <label className="mx-4 mb-4 block text-xs">
          Grid Scale <span className="float-right tabular-nums">{scale.toFixed(2)}&times;</span>
          <input type="range" className="mt-2 w-full" min="0.85" max="1.15" step="0.01"
            value={scale} disabled={!online || studio?.phase !== 'ready'}
            onChange={(event) => void adjustGrid(Number(event.target.value))} />
        </label>
      </section>
      {modal && (
        <div className="backdrop">
          <section
            role="dialog"
            aria-modal="true"
            aria-label="Calibrate cube colors"
            className="dialog card"
          >
            <div className="card-head">
              <h2>
                <Aperture />
                Calibrate cube colors
              </h2>
              <button
                autoFocus
                className="icon-button"
                aria-label="Close calibration"
                onClick={() => setModal(false)}
              >
                <X />
              </button>
            </div>
            <p>
              Hold a solved cube anywhere in view. Rotate it to show all six colors during the
              five-second scan.
            </p>
            {remaining > 0 ? (
              <div className="scan-clock">{remaining.toFixed(1)} s</div>
            ) : (
              <button
                className="accent wide"
                disabled={!connected || !ready || startingScan || remaining > 0}
                onClick={calibrate}
              >
                <ScanLine />
                Start 5-second scan
              </button>
            )}
            {(error || studio?.calibrationNote) && (
              <p role="status">
                {studio?.calibrated && <Check size={14} />} {error || studio?.calibrationNote}
              </p>
            )}
          </section>
        </div>
      )}
    </aside>
  )
}
