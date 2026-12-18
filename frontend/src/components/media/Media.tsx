// Phase 9A: registered source-video player (HTTP byte ranges) and verified evidence crops.
// Only backend-registered URLs are used: /api/matches/{m}/source-video, registered render download URLs and crop
// URLs from the verified evidence manifest. Seek times are backend media-clock seconds.
import React, { forwardRef, useImperativeHandle, useRef, useState } from 'react'
import { ImageOff, Maximize2 } from 'lucide-react'
import { sourceVideoUrl, videoDownloadUrl } from '../../services/api'
import type { RepresentativeEvidence } from '../../types'
import { clampSeek } from '../../lib/videoModes'
import { formatMediaSeconds } from '../../lib/identityLabels'
import { buttonCls, Dialog, Tone } from '../common/ui'

export interface VideoHandle {
  seek: (seconds: number) => void
}

export const MatchVideoPlayer = forwardRef<VideoHandle, { matchId: string; downloadUrl?: string | null; title?: string; clockVerified?: boolean; onTime?: (seconds: number) => void }>(
  ({ matchId, downloadUrl, title, clockVerified, onTime }, ref) => {
    const video = useRef<HTMLVideoElement>(null)
    const [error, setError] = useState<string | null>(null)
    const [position, setPosition] = useState<number | null>(null)
    useImperativeHandle(ref, () => ({
      seek(seconds: number) {
        const el = video.current
        if (!el) return
        const target = clampSeek(seconds, Number.isFinite(el.duration) ? el.duration : null)
        el.currentTime = target
        setPosition(target)
        el.scrollIntoView?.({ block: 'nearest', behavior: 'smooth' })
        void el.play().then(() => el.pause()).catch(() => undefined)
      },
    }))
    const src = downloadUrl ? videoDownloadUrl(downloadUrl) : sourceVideoUrl(matchId)
    return (
      <figure className="space-y-1">
        <video
          ref={video}
          src={src}
          controls
          preload="metadata"
          className="w-full max-h-[52vh] rounded-lg bg-black border border-slate-800"
          onError={() => setError('The video could not be loaded (missing source video or unsupported codec).')}
          onTimeUpdate={(e) => { const t = (e.target as HTMLVideoElement).currentTime; setPosition(t); onTime?.(t) }}
          aria-label={title || 'Match video'}
        />
        <figcaption className="flex flex-wrap items-center gap-2 text-[11px] text-slate-500">
          <span>{title || 'Registered source video'}</span>
          {position !== null && <span>at {formatMediaSeconds(position)}</span>}
          {clockVerified === false && <Tone tone="amber">media clock not verified (nominal fps)</Tone>}
          {error && <span className="text-rose-300" role="alert">{error}</span>}
        </figcaption>
      </figure>
    )
  }
)
MatchVideoPlayer.displayName = 'MatchVideoPlayer'

/** Verified crops of one tracklet. Missing / ineligible / stale evidence is shown as such, never substituted. */
export function EvidenceStrip({ evidence, label, onEnlarge }: {
  evidence: RepresentativeEvidence | undefined
  label: string
  onEnlarge: (src: string, caption: string) => void
}) {
  if (!evidence) return <div className="text-[11px] text-slate-500">Evidence not loaded.</div>
  if (!evidence.samples.length) {
    return (
      <div className="flex items-center gap-1.5 text-[11px] text-amber-300">
        <ImageOff className="w-3.5 h-3.5" />
        {evidence.evidence_status === 'READY' ? 'No crops in the manifest' : `No crops: ${evidence.evidence_status}`}
        {evidence.stale && ' (evidence stale)'}
      </div>
    )
  }
  return (
    <div className="flex flex-wrap gap-1.5">
      {evidence.samples.map((s) => s.url ? (
        <button key={s.sample_id} type="button" onClick={() => onEnlarge(s.url as string, `${label} · frame ${s.frame_id} · ${formatMediaSeconds(s.timestamp_seconds)}`)}
          className="group relative rounded border border-slate-700 overflow-hidden focus:outline-none focus-visible:ring-2 focus-visible:ring-rose-400"
          title={`Frame ${s.frame_id} · ${formatMediaSeconds(s.timestamp_seconds)} (${s.slot})`}>
          <img src={s.url} alt={`${label} crop at frame ${s.frame_id}`} loading="lazy" className="h-20 w-auto object-contain bg-black" />
          <span className="absolute bottom-0 inset-x-0 bg-black/70 text-[9px] text-slate-200 px-1">f{s.frame_id} · {formatMediaSeconds(s.timestamp_seconds)}</span>
          <Maximize2 className="absolute top-0.5 right-0.5 w-3 h-3 text-white opacity-0 group-hover:opacity-100" />
        </button>
      ) : (
        <span key={s.sample_id} className="h-20 w-12 rounded border border-slate-800 text-[9px] text-slate-500 flex items-center justify-center text-center">stale</span>
      ))}
    </div>
  )
}

/** Enlarged crop and side-by-side comparison of up to four crops. */
export function CropViewer({ items, onClose, onRemove }: {
  items: Array<{ src: string; caption: string }>
  onClose: () => void
  onRemove: (src: string) => void
}) {
  return (
    <Dialog open={items.length > 0} title={items.length > 1 ? 'Compare crops' : 'Crop'} onClose={onClose} wide>
      <div className={items.length > 1 ? 'grid grid-cols-2 lg:grid-cols-4 gap-3' : ''}>
        {items.map((it) => (
          <figure key={it.src} className="space-y-1">
            <img src={it.src} alt={it.caption} className="max-h-[60vh] w-full object-contain bg-black rounded" />
            <figcaption className="flex items-center justify-between gap-2 text-[11px] text-slate-400">
              <span>{it.caption}</span>
              {items.length > 1 && <button type="button" className={buttonCls.ghost} onClick={() => onRemove(it.src)}>Remove</button>}
            </figcaption>
          </figure>
        ))}
      </div>
      <p className="text-[11px] text-slate-500">Crops come from the verified evidence manifest only. Click more crops to add them to the comparison (up to 4).</p>
    </Dialog>
  )
}
