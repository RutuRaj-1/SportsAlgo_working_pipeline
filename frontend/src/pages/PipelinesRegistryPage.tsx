// frontend/src/pages/PipelinesRegistryPage.tsx
import React, { useEffect, useState } from 'react'
import {
  AlertCircle,
  CheckCircle2,
  Cpu,
  HardDrive,
  Info,
  Layers,
  Loader2,
  XCircle,
} from 'lucide-react'
import { fetchPipelines, fetchSystemCapabilities } from '../services/api'
import { StatusBadge } from '../components/ui/StatusBadge'
import { cn } from '../lib/utils'
import type { PipelineDefinition, SystemCapabilities } from '../types'

const CapabilityFlag: React.FC<{ label: string; ok: boolean; note?: string }> = ({
  label,
  ok,
  note,
}) => (
  <div
    className={cn(
      'flex items-center justify-between px-3 py-2 rounded-lg border text-xs',
      ok
        ? 'bg-emerald-500/10 border-emerald-500/30 text-emerald-200'
        : 'bg-slate-950/70 border-slate-800 text-slate-400'
    )}
  >
    <span className="flex items-center gap-2 font-medium">
      {ok ? (
        <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
      ) : (
        <XCircle className="w-3.5 h-3.5 text-slate-500 shrink-0" />
      )}
      {label}
    </span>
    <span className="text-[11px] opacity-85">{note || (ok ? 'Yes' : 'No')}</span>
  </div>
)

export const PipelinesRegistryPage: React.FC = () => {
  const [pipelines, setPipelines] = useState<PipelineDefinition[]>([])
  const [capabilities, setCapabilities] = useState<SystemCapabilities | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    const load = async () => {
      try {
        setLoading(true)
        setError(null)
        const [pipeRes, capRes] = await Promise.all([
          fetchPipelines(),
          fetchSystemCapabilities().catch(() => null),
        ])
        setPipelines(pipeRes)
        setCapabilities(capRes)
      } catch (err: any) {
        setError(err?.message || 'Failed to inspect registered CV pipelines.')
      } finally {
        setLoading(false)
      }
    }
    load()
  }, [])

  if (loading) {
    return (
      <div className="flex items-center justify-center py-20 text-slate-400 gap-2 text-sm">
        <Loader2 className="w-5 h-5 animate-spin text-emerald-400" />
        Inspecting CV pipeline capabilities and local model weights...
      </div>
    )
  }

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-white tracking-tight">
          CV Pipelines & Runtime Readiness
        </h1>
        <p className="text-sm text-slate-400 mt-1">
          Transparent status separating Python module implementation, web worker wiring, and verified local checkpoints.
        </p>
      </div>

      {error && (
        <div className="bg-rose-500/10 border border-rose-500/30 text-rose-300 text-sm px-4 py-3 rounded-lg">
          {error}
        </div>
      )}

      {/* Honest Host Hardware & Checkpoint Audit */}
      {capabilities && (
        <section className="bg-slate-900/60 border border-slate-800 rounded-xl p-5 space-y-4">
          <div className="flex flex-col md:flex-row md:items-center justify-between gap-2">
            <div className="flex items-center gap-2 text-base font-semibold text-white">
              <Cpu className="w-4 h-4 text-sky-400" />
              Host Accelerator & Checkpoint Audit
            </div>
            <span className="text-xs text-slate-400 tabular-nums">
              {capabilities.hardware.device_name} • {capabilities.hardware.vram_total_gb} GB VRAM
            </span>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-3 gap-4 text-xs">
            {/* 1. Effective Runtime Checkpoints & Hardware Profile */}
            <div className="bg-slate-950/70 border border-emerald-500/30 rounded-lg p-3.5 space-y-2">
              <div className="font-semibold text-emerald-300 flex items-center justify-between gap-2">
                <span>Effective Web Runtime</span>
                <span className="text-[10px] px-2 py-0.5 rounded bg-emerald-500/10 border border-emerald-500/30 font-mono">
                  {capabilities.effective_runtime?.hardware_profile_label ?? capabilities.hardware.profile_label ?? 'runtime'}
                </span>
              </div>
              <div className="flex items-center justify-between gap-2">
                <span className="text-slate-300 truncate font-mono text-[11px]" title={capabilities.effective_runtime?.detector_model_path ?? ''}>
                  Detector: {capabilities.effective_runtime?.detector_model_path ?? capabilities.configured_defaults.player_model_path}
                </span>
                <span
                  className={
                    (Boolean(capabilities.effective_runtime?.detector_model_path) || capabilities.configured_defaults.player_model_exists)
                      ? 'text-emerald-400 font-semibold shrink-0'
                      : 'text-rose-400 font-semibold shrink-0'
                  }
                >
                  {(Boolean(capabilities.effective_runtime?.detector_model_path) || capabilities.configured_defaults.player_model_exists) ? 'Verified' : 'Missing'}
                </span>
              </div>
              <div className="flex items-center justify-between gap-2">
                <span className="text-slate-300 truncate font-mono text-[11px]" title={capabilities.effective_runtime?.reid_model_path ?? ''}>
                  Re-ID: {capabilities.effective_runtime?.reid_model_path ?? capabilities.configured_defaults.reid_model_path}
                </span>
                <span
                  className={
                    (Boolean(capabilities.effective_runtime?.reid_model_path) || capabilities.configured_defaults.reid_model_exists)
                      ? 'text-emerald-400 font-semibold shrink-0'
                      : 'text-rose-400 font-semibold shrink-0'
                  }
                >
                  {(Boolean(capabilities.effective_runtime?.reid_model_path) || capabilities.configured_defaults.reid_model_exists) ? 'Verified' : 'Missing'}
                </span>
              </div>
              <div className="text-[11px] text-slate-400 pt-1 border-t border-slate-800 space-y-0.5 tabular-nums">
                <div>
                  Runtime VRAM cap: {capabilities.hardware.effective_vram_cap_gb ?? capabilities.hardware.configured_vram_cap_gb} GB
                  {capabilities.hardware.effective_vram_safety_margin_gb != null
                    ? ` (margin ${capabilities.hardware.effective_vram_safety_margin_gb} GB)`
                    : ''}
                </div>
                {capabilities.effective_runtime && (
                  <div>
                    Detect batch {capabilities.effective_runtime.detect_batch_size} • Re-ID batch {capabilities.effective_runtime.reid_batch_size} • FP16{' '}
                    {capabilities.effective_runtime.reid_use_fp16 ? 'on' : 'off'} •{' '}
                    {capabilities.effective_runtime.concurrent_tracker_passes ? 'concurrent' : 'sequential'} tracking
                  </div>
                )}
              </div>
            </div>

            {/* 2. Inactive Legacy CLI Defaults */}
            <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-3.5 space-y-2">
              <div className="font-semibold text-slate-200 flex items-center justify-between gap-2">
                <span>Configured Legacy Defaults (`src/config.py`)</span>
                {capabilities.configured_defaults.active_for_web_jobs === false && (
                  <span className="text-[10px] px-1.5 py-0.5 rounded bg-slate-800 text-slate-300">
                    Inactive in Web UI
                  </span>
                )}
              </div>
              <div className="flex items-center justify-between gap-2">
                <span className="text-slate-400 truncate mr-2 font-mono text-[11px]" title={capabilities.configured_defaults.player_model_path}>
                  Detector: {capabilities.configured_defaults.player_model_path}
                </span>
                <span
                  className={
                    capabilities.configured_defaults.player_model_exists
                      ? 'text-emerald-400 font-semibold shrink-0'
                      : 'text-amber-300 font-semibold shrink-0'
                  }
                >
                  {capabilities.configured_defaults.player_model_exists ? 'Found' : 'Missing (Inactive)'}
                </span>
              </div>
              <div className="flex items-center justify-between gap-2">
                <span className="text-slate-400 truncate mr-2 font-mono text-[11px]" title={capabilities.configured_defaults.reid_model_path}>
                  Re-ID: {capabilities.configured_defaults.reid_model_path}
                </span>
                <span
                  className={
                    capabilities.configured_defaults.reid_model_exists
                      ? 'text-emerald-400 font-semibold shrink-0'
                      : 'text-amber-300 font-semibold shrink-0'
                  }
                >
                  {capabilities.configured_defaults.reid_model_exists ? 'Found' : 'Missing (Inactive)'}
                </span>
              </div>
              <div className="text-[11px] text-slate-400 tabular-nums">
                Static CLI cap: {capabilities.hardware.configured_vram_cap_gb} GB
                {capabilities.hardware.vram_warning_message && (
                  <span className="block text-amber-200/90 mt-1">{capabilities.hardware.vram_warning_message}</span>
                )}
              </div>
              {capabilities.execution_status.note && (
                <div className="pt-2 border-t border-slate-800 text-sky-200/90 flex items-start gap-2">
                  <Info className="w-4 h-4 text-sky-400 shrink-0 mt-0.5" />
                  <span>{capabilities.execution_status.note}</span>
                </div>
              )}
            </div>

            {/* 3. Confirmed Local Checkpoints + SHA-256 */}
            <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-3.5 space-y-2">
              <div className="font-semibold text-slate-200 flex items-center gap-1.5">
                <HardDrive className="w-3.5 h-3.5 text-emerald-400" />
                Verified Local Checkpoints ({capabilities.confirmed_local_weights.length})
              </div>
              <div className="max-h-40 overflow-y-auto space-y-1 pr-1">
                {capabilities.confirmed_local_weights.map((w) => {
                  const verifiedEntry =
                    capabilities.verified_detectors?.find((d) => d.relative_path === w.relative_path) ||
                    capabilities.verified_reid?.find((r) => r.relative_path === w.relative_path)
                  return (
                    <div
                      key={w.relative_path}
                      className="text-[11px] bg-slate-900/70 px-2.5 py-1.5 rounded border border-slate-800 space-y-0.5"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-slate-200 truncate font-mono" title={w.relative_path}>
                          {w.relative_path}
                        </span>
                        <span className="text-slate-400 tabular-nums shrink-0">
                          {w.kind} • {w.size_mb} MB
                        </span>
                      </div>
                      {verifiedEntry?.sha256 && (
                        <div className="text-[10px] font-mono text-slate-500">
                          sha256: {verifiedEntry.sha256.slice(0, 16)}…
                          {verifiedEntry.recommended ? ' • recommended' : ''}
                        </div>
                      )}
                    </div>
                  )
                })}
              </div>
            </div>
          </div>
        </section>
      )}

      {/* Registered Pipelines */}
      <div className="space-y-4">
        {pipelines.map((pipe) => (
          <div
            key={pipe.id}
            className="bg-slate-900/60 border border-slate-800 rounded-xl p-5 space-y-4"
          >
            <div className="flex flex-col md:flex-row md:items-start justify-between gap-3">
              <div className="space-y-1">
                <div className="flex flex-wrap items-center gap-2.5">
                  <Layers className="w-4 h-4 text-emerald-400" />
                  <h2 className="text-lg font-bold text-white">{pipe.name}</h2>
                  <span className="text-xs text-slate-400">v{pipe.version}</span>
                  {pipe.is_default && (
                    <span className="px-2 py-0.5 rounded bg-emerald-500/10 border border-emerald-500/30 text-[11px] text-emerald-300 font-medium">
                      Primary Architecture
                    </span>
                  )}
                </div>
                <p className="text-sm text-slate-300 max-w-3xl">{pipe.description}</p>
              </div>
              <StatusBadge status={pipe.status} />
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
              <CapabilityFlag
                label="Implemented in Code"
                ok={pipe.implemented_in_code}
                note={pipe.implemented_in_code ? 'Verified modules' : 'No tracker module'}
              />
              <CapabilityFlag
                label="Web API Execution Wired"
                ok={pipe.execution_connected}
                note={pipe.execution_connected ? 'Live single-GPU worker' : 'Not connected'}
              />
              <CapabilityFlag
                label="Local Weights Ready"
                ok={pipe.runtime_ready}
                note={pipe.runtime_ready ? 'Required weights found' : 'Missing or untested'}
              />
            </div>

            {(() => {
              const pipeSel = capabilities?.pipeline_selections?.find((s) => s.pipeline_id === pipe.id)
              if (!pipeSel) return null
              return (
                <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-3 text-xs space-y-1">
                  <div className="font-semibold text-slate-200">
                    Selected Runtime Checkpoints for <code>{pipe.id}</code>
                  </div>
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-2 text-[11px]">
                    <div className="text-slate-300 truncate font-mono">
                      Detector: {pipeSel.detector_model_path || 'None'}
                    </div>
                    <div className="text-slate-300 truncate font-mono">
                      Re-ID ({pipeSel.reid_backend || 'disabled'}): {pipeSel.reid_model_path || 'Not used'}
                    </div>
                  </div>
                </div>
              )
            })()}

            {pipe.runtime_notes && pipe.runtime_notes.length > 0 && (
              <div className="bg-sky-500/10 border border-sky-500/30 rounded-lg p-3 space-y-1 text-xs text-sky-100/90">
                {pipe.runtime_notes.map((n, idx) => (
                  <div key={idx}>{n}</div>
                ))}
              </div>
            )}

            {pipe.missing_requirements.length > 0 && (
              <div className="bg-amber-500/10 border border-amber-500/30 rounded-lg p-3 space-y-1">
                <div className="text-xs font-semibold text-amber-200 flex items-center gap-1.5">
                  <AlertCircle className="w-3.5 h-3.5 text-amber-400" />
                  Verified Gaps / Requirements
                </div>
                <ul className="list-disc list-inside text-xs text-amber-100/90 space-y-0.5">
                  {pipe.missing_requirements.map((req, idx) => (
                    <li key={idx}>{req}</li>
                  ))}
                </ul>
              </div>
            )}

            <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs pt-2 border-t border-slate-800">
              <div>
                <div className="text-slate-400 font-medium mb-1.5">Supported Visual Conditions</div>
                <div className="flex flex-wrap gap-1.5">
                  {pipe.supported_conditions.map((cond) => (
                    <span
                      key={cond}
                      className="px-2 py-0.5 rounded bg-slate-950 border border-slate-800 text-slate-300"
                    >
                      {cond}
                    </span>
                  ))}
                </div>
              </div>
              <div>
                <div className="text-slate-400 font-medium mb-1.5">Output Capabilities</div>
                <div className="flex flex-wrap gap-1.5">
                  {pipe.output_capabilities.map((out) => (
                    <span
                      key={out}
                      className="px-2 py-0.5 rounded bg-slate-950 border border-slate-800 text-slate-300"
                    >
                      {out}
                    </span>
                  ))}
                </div>
              </div>
            </div>
          </div>
        ))}
      </div>
    </div>
  )
}
