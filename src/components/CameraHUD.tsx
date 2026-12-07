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
  useEffect(() => {
    if (!connected) setShow(false)
  }, [connected])
  useEffect(() => {
    if (!show || !connected) return
    const pc = new RTCPeerConnection({ iceServers: [] })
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
                <img src="/guide.svg" alt="Sticker alignment guide" />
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
            <p className="secondary">{studio?.hint}</p>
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
              Align a solved cube with the guide. Rotate it to show all six colors during the five-second
              scan.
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
