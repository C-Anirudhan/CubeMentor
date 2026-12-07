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
  const [tracking, setTracking] = useState<{ dots: number[][]; locked: boolean; box?: number[]; faces?: {name:string;at:number[];support:number}[];lastMove?:string }>({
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
  const remaining = studio?.calibrationRemaining ?? 0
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
                  {tracking.faces?.map((f,i)=><text key={i} x={1000*f.at[0]} y={1000*f.at[1]-12}
                    fontSize="38" fill="white" stroke="#111" strokeWidth="4" paintOrder="stroke">{f.name} {Math.round(100*f.support)}%</text>)}
                  {tracking.lastMove && <text x="18" y="54" fontSize="44" fill="white" stroke="#111" strokeWidth="5" paintOrder="stroke">Last {tracking.lastMove}</text>}
                  {tracking.dots.map(([x, y], i) => (
                    <ellipse
                      key={i}
                      cx={1000 * x}
                      cy={1000 * y}
                      rx={5}
                      ry={5 * aspect}
                      fill={tracking.locked ? '#bafa77' : '#ffd273'}
                    />
                  ))}
                </svg>
              </div>
            ) : (
              <div className="camera-rest">
                <Camera size={32} />
                <b>Camera paired</b>
                <small>{studio?.fps} FPS · Local Wi-Fi</small>
              </div>
            )}
            <button
              className="outline wide"
              onClick={() => {
                setError('')
                setShow(!show)
              }}
            >
              {show ? <EyeOff /> : <Eye />}
              {show ? 'Hide live video' : 'Show live video'}
            </button>
            <p className="secondary">
              {studio?.phase === 'solving'
                ? 'Recording solve in RAM'
                : studio?.phase === 'ready'
                  ? studio.hint
                  : 'Camera connected'}
            </p>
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
          disabled={!connected || !ready}
          onClick={() => {
            setModal(true)
            setError('')
          }}
        >
          <Focus />
          Calibrate cube colors
        </button>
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
                disabled={!connected || !ready}
                onClick={() => api('calibrate', {}).catch((e) => setError(e.message))}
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
