// frontend/src/pages/VideoProcessingPage.tsx
import React, { useEffect, useMemo, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Clock,
  Cpu,
  FileVideo,
  HardDrive,
  Info,
  Loader2,
  Play,
  RotateCcw,
  Settings2,
  Sliders,
  Upload,
} from 'lucide-react'
import {
  fetchInputAnalysisOverview,
  fetchJobEvents,
  fetchJobManifest,
  fetchMatch,
  fetchMatchJobs,
  fetchPipelines,
  fetchSystemCapabilities,
  startPipelineProcessing,
  uploadMatchVideo,
} from '../services/api'
import { useMatchStore } from '../store/useMatchStore'
import { PARAMETER_GROUPS, PARAMETER_REGISTRY } from '../config/parameterRegistry'
import { StatusBadge } from '../components/ui/StatusBadge'
import { WorkflowPanel } from '../components/workflow/WorkflowPanel'
import { cn, formatDurationSeconds, formatIsoTimestamp } from '../lib/utils'
import type {
  InputAnalysisOverviewResponse,
  JobEventRecord,
  JobManifestResponse,
  Match,
  PipelineDefinition,
  ProcessingJob,
  SystemCapabilities,
} from '../types'

const CONFIGURABILITY_LABELS = {
  'api-payload': {
    label: 'API Payload (Editable)',
    cls: 'bg-emerald-500/10 text-emerald-300 border-emerald-500/30',
  },
  'env-only': {
    label: 'Env / CLI Only',
    cls: 'bg-amber-500/10 text-amber-300 border-amber-500/30',
  },
  hardcoded: {
    label: 'Hardcoded in Module',
    cls: 'bg-slate-700/40 text-slate-300 border-slate-600/40',
  },
} as const

export const VideoProcessingPage: React.FC = () => {
  const { matchId: routeMatchId } = useParams<{ matchId: string }>()
  const { activeMatchId, setActiveMatch } = useMatchStore()
  const matchId = routeMatchId || activeMatchId

  const [match, setMatch] = useState<Match | null>(null)
  const [pipelines, setPipelines] = useState<PipelineDefinition[]>([])
  const [capabilities, setCapabilities] = useState<SystemCapabilities | null>(null)
  const [jobs, setJobs] = useState<ProcessingJob[]>([])
  const [inputOverview, setInputOverview] = useState<InputAnalysisOverviewResponse | null>(null)
  const [acknowledgeWarnings, setAcknowledgeWarnings] = useState(false)
  const [selectedJobId, setSelectedJobId] = useState<string | null>(null)
  const [jobEvents, setJobEvents] = useState<JobEventRecord[]>([])
  const [jobManifestData, setJobManifestData] = useState<JobManifestResponse | null>(null)
  const [showLogsJobId, setShowLogsJobId] = useState<string | null>(null)

  const [selectedPipelineId, setSelectedPipelineId] = useState<string>('deep_eiou_swin6')
  const [paramsState, setParamsState] = useState<Record<string, any>>({})

  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)

  const [videoFile, setVideoFile] = useState<File | null>(null)
  const [uploadingVideo, setUploadingVideo] = useState(false)
  const [submittingJob, setSubmittingJob] = useState(false)

  // Level 3 collapsible state
  const [advancedOpen, setAdvancedOpen] = useState(false)
  const [advancedGroupFilter, setAdvancedGroupFilter] = useState<string>('all')

  const cvJobs = useMemo(
    () => jobs.filter((j) => j.pipeline_id !== 'input_analysis'),
    [jobs]
  )
  const activeCvJob = useMemo(
    () => cvJobs.find((j) => j.status === 'queued' || j.status === 'running') || null,
    [cvJobs]
  )
  const inspectedJob = useMemo(
    () => cvJobs.find((j) => j.job_id === selectedJobId) || activeCvJob || cvJobs[0] || null,
    [cvJobs, selectedJobId, activeCvJob]
  )

  const loadJobTelemetry = async (mId: string, jId: string) => {
    const [evRes, manRes] = await Promise.all([
      fetchJobEvents(mId, jId).catch(() => []),
      fetchJobManifest(mId, jId).catch(() => null),
    ])
    setJobEvents(evRes)
    setJobManifestData(manRes)
  }

  const loadAll = async () => {
    if (!matchId) {
      setLoading(false)
      return
    }
    try {
      setLoading(true)
      setError(null)
      const [matchRes, pipesRes, capRes, jobsRes, inputRes] = await Promise.all([
        fetchMatch(matchId),
        fetchPipelines(),
        fetchSystemCapabilities().catch(() => null),
        fetchMatchJobs(matchId).catch(() => []),
        fetchInputAnalysisOverview(matchId).catch(() => null),
      ])
      setMatch(matchRes)
      setActiveMatch(matchRes)
      setPipelines(pipesRes)
      setCapabilities(capRes)
      setJobs(jobsRes)
      setInputOverview(inputRes)

      const cvList = jobsRes.filter((j) => j.pipeline_id !== 'input_analysis')
      if (cvList.length > 0) {
        const targetId = selectedJobId && cvList.some((j) => j.job_id === selectedJobId) ? selectedJobId : cvList[0].job_id
        setSelectedJobId(targetId)
        await loadJobTelemetry(matchId, targetId)
      }

      const defaultPipe =
        pipesRes.find((p) => p.id === (matchRes.current_pipeline || selectedPipelineId)) ||
        pipesRes.find((p) => p.is_default) ||
        pipesRes[0]

      if (defaultPipe) {
        setSelectedPipelineId(defaultPipe.id)
        setParamsState({ ...(defaultPipe.default_parameters || {}) })
      }
    } catch (err: any) {
      setError(err?.message || 'Failed to load match processing context.')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    loadAll()
  }, [matchId])

  useEffect(() => {
    if (!matchId || !activeCvJob) return
    const timer = window.setInterval(async () => {
      try {
        const [jobsRes, matchRes] = await Promise.all([
          fetchMatchJobs(matchId),
          fetchMatch(matchId),
        ])
        setJobs(jobsRes)
        setMatch(matchRes)
        const targetId = inspectedJob?.job_id || activeCvJob.job_id
        await loadJobTelemetry(matchId, targetId)
      } catch {
        // silent poll retry
      }
    }, 2000)
    return () => window.clearInterval(timer)
  }, [matchId, activeCvJob?.job_id, inspectedJob?.job_id])

  const selectedPipeline = useMemo(
    () => pipelines.find((p) => p.id === selectedPipelineId) || pipelines[0] || null,
    [pipelines, selectedPipelineId]
  )

  const handleSelectPipeline = (pipeline: PipelineDefinition) => {
    setSelectedPipelineId(pipeline.id)
    setParamsState({ ...(pipeline.default_parameters || {}) })
    setNotice(null)
  }

  const handleResetDefaults = () => {
    if (!selectedPipeline) return
    setParamsState({ ...(selectedPipeline.default_parameters || {}) })
    setNotice(`Reset Level 2 parameters to verified defaults for ${selectedPipeline.name}.`)
  }

  const handleVideoUpload = async () => {
    if (!matchId || !videoFile) return
    try {
      setUploadingVideo(true)
      setError(null)
      setNotice(null)
      await uploadMatchVideo(matchId, videoFile)
      setVideoFile(null)
      setNotice(`Uploaded "${videoFile.name}" and extracted frame/FPS metadata.`)
      await loadAll()
    } catch (err: any) {
      setError(err?.message || 'Failed to upload match video.')
    } finally {
      setUploadingVideo(false)
    }
  }

  const handleQueueProcessing = async () => {
    if (!matchId || !selectedPipeline) return
    try {
      setSubmittingJob(true)
      setError(null)
      setNotice(null)
      const res = await startPipelineProcessing(matchId, {
        pipeline_id: selectedPipeline.id,
        parameters: paramsState,
        acknowledge_warnings: acknowledgeWarnings,
      })
      setSelectedJobId(res.job_id)
      setNotice(res.message || `Started CV pipeline job ${res.job_id}.`)
      await loadAll()
    } catch (err: any) {
      setError(err?.message || 'Failed to start CV pipeline job.')
    } finally {
      setSubmittingJob(false)
    }
  }

  const advancedGroups = useMemo(() => {
    return PARAMETER_GROUPS.map((group) => ({
      ...group,
      items: PARAMETER_REGISTRY.filter((item) => item.group === group.id),
    })).filter((g) => (advancedGroupFilter === 'all' ? true : g.id === advancedGroupFilter))
  }, [advancedGroupFilter])

  if (!matchId) {
    return (
      <div className="bg-slate-900/60 border border-slate-800 rounded-xl p-10 text-center max-w-xl mx-auto mt-8">
        <FileVideo className="w-10 h-10 text-slate-500 mx-auto mb-3" />
        <h2 className="text-lg font-semibold text-white">No Match Selected</h2>
        <p className="text-sm text-slate-400 mt-1 mb-5">
          Select or create a match before uploading footage or configuring CV parameters.
        </p>
        <Link
          to="/matches"
          className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-emerald-500 hover:bg-emerald-600 text-slate-950 font-semibold text-sm"
        >
          Browse Matches
        </Link>
      </div>
    )
  }

  if (loading) {
    return (
      <div className="flex items-center justify-center py-20 text-slate-400 gap-2 text-sm">
        <Loader2 className="w-5 h-5 animate-spin text-emerald-400" />
        Loading video processing configuration...
      </div>
    )
  }

  const hasVideo = Boolean(match?.video_uploaded && match?.video_filename)
  const latestInput = inputOverview?.latest || null
  const readinessState = latestInput?.readiness?.state || null
  const inputIsStale = Boolean(latestInput?.is_stale)
  const inputReadyForCv = Boolean(
    latestInput &&
      !inputIsStale &&
      latestInput.readiness?.video_ready &&
      readinessState !== 'BLOCKED' &&
      (readinessState !== 'NEEDS_OPERATOR_REVIEW' || acknowledgeWarnings)
  )

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
        <div>
          <div className="flex items-center gap-2 text-xs text-slate-400 mb-1">
            <Link to={`/matches/${matchId}`} className="hover:text-slate-200">
              {match?.name || 'Match'}
            </Link>
            <span>/</span>
            <span className="text-emerald-400 font-medium">Video & Processing Configuration</span>
          </div>
          <h1 className="text-2xl font-bold text-white tracking-tight">
            Processing & Parameter Configuration
          </h1>
          <p className="text-sm text-slate-400 mt-1">
            Three-layer CV configuration: match context, editable API job parameters, and verified advanced registry.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <Link
            to={`/matches/${matchId}/input-analysis`}
            className="px-3.5 py-2 rounded-lg border border-sky-700/60 hover:border-sky-500/70 bg-sky-950/30 text-sky-200 text-sm font-medium"
          >
            Input Intelligence
          </Link>
          <Link
            to={`/matches/${matchId}/reference-library`}
            className="px-3.5 py-2 rounded-lg border border-slate-700 hover:border-slate-600 bg-slate-900 text-slate-200 text-sm font-medium"
          >
            Reference Library ({match?.reference_images_count ?? 0})
          </Link>
          <button
            type="button"
            disabled={!hasVideo || !inputReadyForCv || Boolean(activeCvJob) || submittingJob || !selectedPipeline || !selectedPipeline.execution_connected}
            onClick={handleQueueProcessing}
            className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-emerald-500 hover:bg-emerald-600 text-slate-950 font-semibold text-sm disabled:opacity-40 disabled:cursor-not-allowed transition-colors"
          >
            {submittingJob || activeCvJob ? <Loader2 className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4" />}
            {activeCvJob ? 'CV Job In Progress' : 'Run CV Pipeline'}
          </button>
        </div>
      </div>

      {/* Live Single-GPU Runtime & Input Readiness Gate */}
      <div
        className={cn(
          'border rounded-xl p-4 flex flex-col gap-3',
          inputReadyForCv
            ? 'bg-emerald-500/10 border-emerald-500/30'
            : 'bg-amber-500/10 border-amber-500/30'
        )}
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2 text-xs font-semibold">
            <Info className={cn('w-4 h-4 shrink-0', inputReadyForCv ? 'text-emerald-400' : 'text-amber-400')} />
            <span className="text-white">
              Live Single-GPU Worker Ready • Input Readiness Gate:{' '}
              {!latestInput
                ? 'INPUT ANALYSIS NOT RUN'
                : inputIsStale
                ? `STALE (${readinessState})`
                : readinessState}
            </span>
          </div>
          <Link
            to={`/matches/${matchId}/input-analysis`}
            className="text-xs font-semibold text-sky-300 hover:text-sky-200 underline"
          >
            Open Input Intelligence →
          </Link>
        </div>

        <p className="text-xs text-slate-300 leading-relaxed">
          {capabilities?.execution_status?.note}
        </p>

        {!latestInput && (
          <p className="text-xs text-amber-200">
            Run Input Analysis first to verify video decode integrity, reference assets, and match readiness before dispatching the GPU tracker.
          </p>
        )}

        {inputIsStale && latestInput && (
          <p className="text-xs text-amber-200">
            Inputs changed after the last Input Analysis ({(latestInput.stale_reasons || []).join('; ')}). Re-run Input Analysis first.
          </p>
        )}

        {readinessState === 'BLOCKED' && latestInput && (
          <p className="text-xs text-rose-300">
            Blocked:{' '}
            {(latestInput.readiness?.blocking_issues || [])
              .map((b: any) => (typeof b === 'string' ? b : b.message || b.code))
              .join('; ')}
          </p>
        )}

        {readinessState === 'NEEDS_OPERATOR_REVIEW' && !inputIsStale && (
          <div className="space-y-2 pt-1 border-t border-amber-500/20">
            <div className="text-xs text-amber-200">
              Warnings:{' '}
              {(latestInput?.readiness?.warnings || [])
                .map((w: any) => (typeof w === 'string' ? w : w.message || w.code))
                .join(' | ')}
            </div>
            <label className="inline-flex items-center gap-2 text-xs text-white font-medium cursor-pointer">
              <input
                type="checkbox"
                checked={acknowledgeWarnings}
                onChange={(e) => setAcknowledgeWarnings(e.target.checked)}
                className="accent-emerald-500"
              />
              Acknowledge Input Warnings & Allow CV Execution
            </label>
          </div>
        )}
      </div>

      {error && (
        <div className="bg-rose-500/10 border border-rose-500/30 text-rose-300 text-sm px-4 py-3 rounded-lg">
          {error}
        </div>
      )}
      {notice && (
        <div className="bg-emerald-500/10 border border-emerald-500/30 text-emerald-300 text-sm px-4 py-3 rounded-lg flex items-center gap-2">
          <CheckCircle2 className="w-4 h-4 shrink-0" />
          <span>{notice}</span>
        </div>
      )}

      {/* Phase 9A: automated identity workflow (uses the uploaded video or a completed CV job) */}
      <WorkflowPanel
        matchId={matchId}
        completedCvJobs={cvJobs.filter((j) => j.status === 'completed')}
        hasSourceVideo={Boolean(match?.video_uploaded || match?.video_filename)}
        onWorkflowFinished={() => { void loadAll() }}
      />

      {/* LEVEL 1: Match Context, Video Ingestion & Hardware Verification */}
      <section className="grid grid-cols-1 xl:grid-cols-3 gap-6">
        {/* Video & Match Context */}
        <div className="xl:col-span-2 bg-slate-900/60 border border-slate-800 rounded-xl p-5 space-y-5">
          <div className="flex items-center justify-between">
            <div>
              <span className="text-[11px] uppercase tracking-wider font-semibold text-emerald-400">
                Level 1 — Operator Context & Footage
              </span>
              <h2 className="text-base font-semibold text-white mt-0.5">
                Group 1 & 2: Match Footage & Team Identification Conditions
              </h2>
            </div>
            {match && <StatusBadge status={match.status} />}
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
            <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-3">
              <span className="text-slate-500 block">Format</span>
              <span className="text-slate-100 font-medium">{match?.competition_format}</span>
            </div>
            <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-3">
              <span className="text-slate-500 block">Kit / ID Conditions</span>
              <span className="text-slate-100 font-medium">{match?.identification_conditions}</span>
            </div>
            <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-3">
              <span className="text-slate-500 block">Jersey Visibility</span>
              <span className="text-slate-100 font-medium">{match?.jersey_number_visibility}</span>
            </div>
            <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-3">
              <span className="text-slate-500 block">Roster / Refs</span>
              <span className="text-slate-100 font-medium">
                {match?.roster_available ? 'Roster Yes' : 'No Roster'} •{' '}
                {match?.reference_images_count ?? 0} Ref(s)
              </span>
            </div>
          </div>

          {/* Match Video Upload / Current Metadata */}
          <div className="bg-slate-950/70 border border-slate-800 rounded-xl p-4 space-y-4">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
              <div className="flex items-center gap-3">
                <div className="p-2.5 rounded-lg bg-slate-900 border border-slate-800">
                  <FileVideo className="w-5 h-5 text-emerald-400" />
                </div>
                <div>
                  <div className="text-sm font-medium text-white">
                    {hasVideo ? match?.video_filename : 'No Match Video Uploaded'}
                  </div>
                  <div className="text-xs text-slate-400 tabular-nums mt-0.5">
                    {hasVideo ? (
                      <>
                        {match?.video_size_mb != null ? `${match.video_size_mb} MB` : 'Size unavailable'} •{' '}
                        {formatDurationSeconds(match?.video_duration_s)} •{' '}
                        {match?.video_fps ? `${match.video_fps.toFixed(2)} fps` : 'FPS n/a'} •{' '}
                        {match?.video_frames ? `${match.video_frames.toLocaleString()} frames` : 'Frames n/a'}
                      </>
                    ) : (
                      'Supported containers: MP4, MOV, AVI, MKV (up to 4 GB).'
                    )}
                  </div>
                </div>
              </div>

              <label className="inline-flex items-center gap-2 px-3 py-1.5 rounded-lg border border-slate-700 hover:border-slate-600 text-xs font-medium text-slate-200 cursor-pointer">
                <Upload className="w-3.5 h-3.5" />
                {hasVideo ? 'Replace Video' : 'Select Video File'}
                <input
                  type="file"
                  accept=".mp4,.mov,.avi,.mkv,video/*"
                  className="hidden"
                  onChange={(e) => setVideoFile(e.target.files?.[0] || null)}
                />
              </label>
            </div>

            {videoFile && (
              <div className="flex items-center justify-between gap-3 bg-slate-900 border border-slate-800 rounded-lg px-3 py-2 text-xs">
                <span className="text-slate-200 truncate">
                  Selected: <strong>{videoFile.name}</strong> ({(videoFile.size / (1024 * 1024)).toFixed(1)} MB)
                </span>
                <button
                  type="button"
                  disabled={uploadingVideo}
                  onClick={handleVideoUpload}
                  className="px-3 py-1.5 rounded bg-emerald-500 hover:bg-emerald-600 text-slate-950 font-semibold shrink-0 disabled:opacity-50"
                >
                  {uploadingVideo ? 'Uploading...' : 'Upload Video'}
                </button>
              </div>
            )}
          </div>
        </div>

        {/* Verified Local Hardware & Weights Readiness */}
        <div className="bg-slate-900/60 border border-slate-800 rounded-xl p-5 space-y-4">
          <div className="flex items-center gap-2">
            <Cpu className="w-4 h-4 text-sky-400" />
            <h2 className="text-base font-semibold text-white">Local Hardware & Weights</h2>
          </div>

          {capabilities ? (
            <div className="space-y-3 text-xs">
              <div className="bg-slate-950/70 border border-slate-800 rounded-lg p-3 space-y-1">
                <div className="flex items-center justify-between">
                  <span className="text-slate-400">CUDA Accelerator</span>
                  <span
                    className={cn(
                      'font-semibold',
                      capabilities.hardware.cuda_available ? 'text-emerald-400' : 'text-amber-400'
                    )}
                  >
                    {capabilities.hardware.cuda_available ? 'Available' : 'CPU Fallback'}
                  </span>
                </div>
                <div className="text-slate-200 font-medium truncate">
                  {capabilities.hardware.device_name}
                </div>
                <div className="text-slate-400 tabular-nums">
                  VRAM: {capabilities.hardware.vram_total_gb} GB • Effective cap{' '}
                  {capabilities.hardware.effective_vram_cap_gb ?? capabilities.hardware.configured_vram_cap_gb} GB
                  {capabilities.hardware.effective_vram_safety_margin_gb != null
                    ? ` (margin ${capabilities.hardware.effective_vram_safety_margin_gb} GB)`
                    : ''}
                </div>
                {capabilities.hardware.profile_label && (
                  <div className="text-[11px] text-emerald-300">
                    Active Profile: {capabilities.hardware.profile_label}
                  </div>
                )}
                {capabilities.effective_runtime && (
                  <div className="text-[11px] text-slate-400 tabular-nums">
                    Detect batch {capabilities.effective_runtime.detect_batch_size} • Re-ID batch{' '}
                    {capabilities.effective_runtime.reid_batch_size} • FP16{' '}
                    {capabilities.effective_runtime.reid_use_fp16 ? 'enabled' : 'disabled'} •{' '}
                    {capabilities.effective_runtime.concurrent_tracker_passes ? 'concurrent' : 'sequential'} tracker passes
                  </div>
                )}
              </div>

              {capabilities.effective_runtime && (
                <div className="space-y-1.5">
                  <div className="text-emerald-300 font-medium">Effective Runtime Checkpoints</div>
                  <div className="flex items-center justify-between bg-slate-950/60 px-2.5 py-1.5 rounded border border-emerald-500/30">
                    <span className="truncate text-slate-200 font-mono text-[11px]" title={capabilities.effective_runtime.detector_model_path ?? ''}>
                      {capabilities.effective_runtime.detector_model_path || 'Not resolved'}
                    </span>
                    <span className={capabilities.effective_runtime.detector_model_path ? 'text-emerald-400 font-medium shrink-0 ml-2' : 'text-rose-400 font-medium shrink-0 ml-2'}>
                      {capabilities.effective_runtime.detector_model_path ? 'Verified' : 'Missing'}
                    </span>
                  </div>
                  <div className="flex items-center justify-between bg-slate-950/60 px-2.5 py-1.5 rounded border border-emerald-500/30">
                    <span className="truncate text-slate-200 font-mono text-[11px]" title={capabilities.effective_runtime.reid_model_path ?? ''}>
                      {capabilities.effective_runtime.reid_model_path || 'Not resolved'}
                    </span>
                    <span className={capabilities.effective_runtime.reid_model_path ? 'text-emerald-400 font-medium shrink-0 ml-2' : 'text-rose-400 font-medium shrink-0 ml-2'}>
                      {capabilities.effective_runtime.reid_model_path ? 'Verified' : 'Missing'}
                    </span>
                  </div>
                </div>
              )}

              {capabilities.hardware.vram_warning && (
                <div className="bg-amber-500/10 border border-amber-500/30 rounded-lg p-2.5 text-amber-200 flex items-start gap-2">
                  <AlertTriangle className="w-4 h-4 shrink-0 text-amber-400 mt-0.5" />
                  <span>
                    {capabilities.hardware.vram_warning_message ||
                      `Host GPU is <=8.5 GB VRAM; static src/config.py cap is ${capabilities.hardware.configured_vram_cap_gb} GB while web runtime enforces ${
                        capabilities.hardware.effective_vram_cap_gb ?? 7.5
                      } GB.`}
                  </span>
                </div>
              )}

              <div className="space-y-1.5">
                <div className="text-slate-400 font-medium flex items-center justify-between">
                  <span>Configured `src/config.py` Defaults</span>
                  {capabilities.configured_defaults.active_for_web_jobs === false && (
                    <span className="text-[10px] px-1.5 py-0.5 rounded bg-slate-800 text-slate-300">
                      Inactive in Web UI
                    </span>
                  )}
                </div>
                <div className="flex items-center justify-between bg-slate-950/60 px-2.5 py-1.5 rounded border border-slate-800">
                  <span className="truncate text-slate-300 font-mono text-[11px]">
                    {capabilities.configured_defaults.player_model_path}
                  </span>
                  <span
                    className={
                      capabilities.configured_defaults.player_model_exists
                        ? 'text-emerald-400 font-medium shrink-0 ml-2'
                        : 'text-amber-300 font-medium shrink-0 ml-2'
                    }
                  >
                    {capabilities.configured_defaults.player_model_exists ? 'Found' : 'Missing (Inactive)'}
                  </span>
                </div>
                <div className="flex items-center justify-between bg-slate-950/60 px-2.5 py-1.5 rounded border border-slate-800">
                  <span className="truncate text-slate-300 font-mono text-[11px]">
                    {capabilities.configured_defaults.reid_model_path}
                  </span>
                  <span
                    className={
                      capabilities.configured_defaults.reid_model_exists
                        ? 'text-emerald-400 font-medium shrink-0 ml-2'
                        : 'text-amber-300 font-medium shrink-0 ml-2'
                    }
                  >
                    {capabilities.configured_defaults.reid_model_exists ? 'Found' : 'Missing (Inactive)'}
                  </span>
                </div>
              </div>

              <div className="space-y-1.5">
                <div className="text-slate-400 font-medium flex items-center gap-1.5">
                  <HardDrive className="w-3.5 h-3.5" />
                  Confirmed Local Checkpoints ({capabilities.confirmed_local_weights.length})
                </div>
                <div className="max-h-28 overflow-y-auto space-y-1 pr-1">
                  {capabilities.confirmed_local_weights.map((w) => (
                    <div
                      key={w.relative_path}
                      className="flex items-center justify-between text-[11px] bg-slate-950/50 px-2 py-1 rounded border border-slate-800/80"
                    >
                      <span className="truncate text-slate-300" title={w.relative_path}>
                        {w.relative_path}
                      </span>
                      <span className="text-slate-400 tabular-nums shrink-0 ml-2">
                        {w.size_mb} MB
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          ) : (
            <p className="text-xs text-slate-400">System capability check unavailable.</p>
          )}
        </div>
      </section>

      {/* LEVEL 2: Editable API Pipeline Selection & Parameters */}
      <section className="bg-slate-900/60 border border-slate-800 rounded-xl p-5 space-y-5">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div>
            <span className="text-[11px] uppercase tracking-wider font-semibold text-emerald-400">
              Level 2 — Editable Processing Parameters (API Payload)
            </span>
            <h2 className="text-base font-semibold text-white mt-0.5 flex items-center gap-2">
              <Sliders className="w-4 h-4 text-emerald-400" />
              Pipeline & Queued Job Parameters
            </h2>
          </div>

          <button
            type="button"
            onClick={handleResetDefaults}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-slate-700 hover:border-slate-600 text-xs font-medium text-slate-300"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            Reset to Defaults
          </button>
        </div>

        {/* Pipeline Selector Cards */}
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-3">
          {pipelines.map((pipe) => {
            const selected = pipe.id === selectedPipeline?.id
            return (
              <button
                key={pipe.id}
                type="button"
                onClick={() => handleSelectPipeline(pipe)}
                className={cn(
                  'text-left p-4 rounded-xl border transition-all space-y-2',
                  selected
                    ? 'bg-emerald-500/10 border-emerald-500/50 ring-1 ring-emerald-500/30'
                    : 'bg-slate-950/60 border-slate-800 hover:border-slate-700'
                )}
              >
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <div className="text-sm font-semibold text-white">{pipe.name}</div>
                    <div className="text-[11px] text-slate-400">v{pipe.version}</div>
                  </div>
                  <StatusBadge status={pipe.status} />
                </div>
                <p className="text-xs text-slate-400 line-clamp-2">{pipe.description}</p>
                <div className="flex flex-wrap gap-1.5 pt-1 text-[10px]">
                  <span
                    className={cn(
                      'px-1.5 py-0.5 rounded border',
                      pipe.implemented_in_code
                        ? 'border-emerald-500/30 text-emerald-300 bg-emerald-500/10'
                        : 'border-slate-700 text-slate-400 bg-slate-900'
                    )}
                  >
                    Code: {pipe.implemented_in_code ? 'Yes' : 'No'}
                  </span>
                  <span
                    className={cn(
                      'px-1.5 py-0.5 rounded border',
                      pipe.execution_connected
                        ? 'border-emerald-500/30 text-emerald-300 bg-emerald-500/10'
                        : 'border-amber-500/30 text-amber-300 bg-amber-500/10'
                    )}
                  >
                    API Exec: {pipe.execution_connected ? 'Live' : 'No'}
                  </span>
                  <span
                    className={cn(
                      'px-1.5 py-0.5 rounded border',
                      pipe.runtime_ready
                        ? 'border-emerald-500/30 text-emerald-300 bg-emerald-500/10'
                        : 'border-rose-500/30 text-rose-300 bg-rose-500/10'
                    )}
                  >
                    Weights: {pipe.runtime_ready ? 'Found' : 'Missing'}
                  </span>
                </div>
              </button>
            )
          })}
        </div>

        {/* Editable Parameters mapped strictly to PIPELINE_REGISTRY.parameters */}
        {selectedPipeline && (
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4 pt-2 border-t border-slate-800">
            {selectedPipeline.parameters.map((param) => {
              const val = paramsState[param.key] ?? param.default
              const registryMatch = PARAMETER_REGISTRY.find((r) => r.apiKey === param.key)

              return (
                <div
                  key={param.key}
                  className="bg-slate-950/60 border border-slate-800 rounded-lg p-3.5 space-y-2"
                >
                  <div className="flex items-center justify-between gap-2">
                    <label className="text-xs font-semibold text-white">{param.name}</label>
                    <code className="text-[11px] text-emerald-400 bg-emerald-500/10 px-1.5 py-0.5 rounded min-w-0 break-all">
                      {param.key}
                    </code>
                  </div>

                  {param.type === 'number' && (
                    <div className="flex items-center gap-3">
                      <input
                        type="range"
                        min={param.min ?? 0}
                        max={param.max ?? 100}
                        step={param.step ?? 0.05}
                        value={Number(val)}
                        onChange={(e) =>
                          setParamsState((prev) => ({
                            ...prev,
                            [param.key]: Number(e.target.value),
                          }))
                        }
                        className="flex-1 accent-emerald-500"
                      />
                      <input
                        type="number"
                        min={param.min}
                        max={param.max}
                        step={param.step ?? 0.05}
                        value={Number(val)}
                        onChange={(e) => {
                          const parsed = Number(e.target.value)
                          if (!Number.isNaN(parsed)) {
                            const clamped = Math.min(
                              param.max ?? Infinity,
                              Math.max(param.min ?? -Infinity, parsed)
                            )
                            setParamsState((prev) => ({ ...prev, [param.key]: clamped }))
                          }
                        }}
                        className="w-20 px-2 py-1 bg-slate-900 border border-slate-700 rounded text-xs text-white text-right tabular-nums"
                      />
                    </div>
                  )}

                  {param.type === 'select' && (
                    <select
                      value={String(val)}
                      onChange={(e) =>
                        setParamsState((prev) => ({ ...prev, [param.key]: e.target.value }))
                      }
                      className="w-full px-2.5 py-1.5 bg-slate-900 border border-slate-700 rounded text-xs text-white"
                    >
                      {(param.options || []).map((opt) => (
                        <option key={opt} value={opt}>
                          {opt}
                        </option>
                      ))}
                    </select>
                  )}

                  {param.type === 'boolean' && (
                    <label className="flex items-center gap-2 text-xs text-slate-300">
                      <input
                        type="checkbox"
                        checked={Boolean(val)}
                        onChange={(e) =>
                          setParamsState((prev) => ({ ...prev, [param.key]: e.target.checked }))
                        }
                        className="accent-emerald-500"
                      />
                      Enabled
                    </label>
                  )}

                  <div className="flex items-center justify-between text-[11px] text-slate-500 tabular-nums">
                    <span>
                      Range: {param.min ?? '—'} to {param.max ?? '—'}
                    </span>
                    <span>Default: {String(param.default)}</span>
                  </div>
                  {registryMatch && (
                    <p className="text-[11px] text-slate-400 leading-snug">
                      {registryMatch.description}
                    </p>
                  )}
                </div>
              )
            })}
          </div>
        )}
      </section>

      {/* LEVEL 3: Collapsible Advanced & Expert Parameter Registry */}
      <section className="bg-slate-900/60 border border-slate-800 rounded-xl overflow-hidden">
        <button
          type="button"
          onClick={() => setAdvancedOpen((prev) => !prev)}
          className="w-full px-5 py-4 flex items-center justify-between text-left hover:bg-slate-900/80 transition-colors"
        >
          <div>
            <span className="text-[11px] uppercase tracking-wider font-semibold text-sky-400">
              Level 3 — Advanced & Expert CV Parameter Registry (Groups 3–9)
            </span>
            <h2 className="text-base font-semibold text-white mt-0.5 flex items-center gap-2">
              <Settings2 className="w-4 h-4 text-sky-400" />
              Verified `src/config.py`, Stage Modules & Hardcoded Parameters ({PARAMETER_REGISTRY.length})
            </h2>
          </div>
          {advancedOpen ? (
            <ChevronDown className="w-5 h-5 text-slate-400" />
          ) : (
            <ChevronRight className="w-5 h-5 text-slate-400" />
          )}
        </button>

        {advancedOpen && (
          <div className="p-5 pt-2 border-t border-slate-800 space-y-5">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 bg-slate-950/70 border border-slate-800 rounded-lg p-3 text-xs text-slate-300">
              <span>
                Only <strong>API Payload</strong> keys are transmitted by the queue endpoint right
                now. <strong>Env / CLI Only</strong> and <strong>Hardcoded</strong> entries are
                shown read-only with their exact Python module provenance.
              </span>
              <select
                value={advancedGroupFilter}
                onChange={(e) => setAdvancedGroupFilter(e.target.value)}
                className="px-2.5 py-1.5 bg-slate-900 border border-slate-700 rounded text-xs text-white shrink-0"
              >
                <option value="all">All CV Groups (3–9)</option>
                {PARAMETER_GROUPS.map((g) => (
                  <option key={g.id} value={g.id}>
                    {g.title}
                  </option>
                ))}
              </select>
            </div>

            {advancedGroups.map((group) => (
              <div key={group.id} className="space-y-2.5">
                <div>
                  <h3 className="text-sm font-semibold text-white">{group.title}</h3>
                  <p className="text-xs text-slate-400">{group.description}</p>
                </div>
                <div className="overflow-x-auto border border-slate-800 rounded-lg">
                  <table className="w-full text-left text-xs">
                    <thead className="bg-slate-950/90 text-slate-400 border-b border-slate-800">
                      <tr>
                        <th className="py-2.5 px-3 font-medium">Parameter</th>
                        <th className="py-2.5 px-3 font-medium">Default</th>
                        <th className="py-2.5 px-3 font-medium">Tier</th>
                        <th className="py-2.5 px-3 font-medium">Source & Consumer</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/70">
                      {group.items.map((item) => {
                        const badge = CONFIGURABILITY_LABELS[item.configurability]
                        return (
                          <tr key={item.key} className="hover:bg-slate-950/40">
                            <td className="py-2.5 px-3 align-top">
                              <div className="font-semibold text-slate-100">{item.label}</div>
                              <code className="text-[11px] text-slate-400">{item.key}</code>
                              <p className="text-[11px] text-slate-500 mt-0.5">{item.description}</p>
                            </td>
                            <td className="py-2.5 px-3 align-top tabular-nums text-slate-200 whitespace-nowrap">
                              {String(item.defaultValue)}
                              {item.validRange && (
                                <div className="text-[10px] text-slate-500">{item.validRange}</div>
                              )}
                            </td>
                            <td className="py-2.5 px-3 align-top whitespace-nowrap">
                              <span
                                className={cn(
                                  'inline-block px-2 py-0.5 rounded border text-[10px] font-medium',
                                  badge.cls
                                )}
                              >
                                {badge.label}
                              </span>
                            </td>
                            <td className="py-2.5 px-3 align-top text-[11px] text-slate-400">
                              <div className="text-slate-300">{item.sourceFile}</div>
                              <div>{item.consumer}</div>
                            </td>
                          </tr>
                        )
                      })}
                    </tbody>
                  </table>
                </div>
              </div>
            ))}
          </div>
        )}
      </section>

      {/* Live CV Pipeline Execution Monitor & Job History */}
      <section className="bg-slate-900/60 border border-slate-800 rounded-xl p-5 space-y-4">
        <div className="flex items-center justify-between">
          <div>
            <h2 className="text-base font-semibold text-white">CV Processing Jobs & Live Execution</h2>
            <p className="text-xs text-slate-400">
              Bounded single-GPU subprocess execution under `outputs/&lt;job_id&gt;/` — live stage events and logs (no fabricated progress percentages).
            </p>
          </div>
          <span className="text-xs text-slate-400 tabular-nums">{cvJobs.length} CV job(s)</span>
        </div>

        {cvJobs.length === 0 ? (
          <div className="bg-slate-950/50 border border-slate-800 rounded-lg p-6 text-center text-sm text-slate-400">
            No CV processing jobs recorded for this match yet. Complete Input Analysis above, verify parameters, and click{' '}
            <strong className="text-slate-200">Run CV Pipeline</strong>.
          </div>
        ) : (
          <div className="space-y-4">
            {cvJobs.map((job) => {
              const isSelected = inspectedJob?.job_id === job.job_id
              const showLogs = showLogsJobId === job.job_id
              const metricsSummary = isSelected ? jobManifestData?.tracking_metrics?.summary : null
              const reidStats = isSelected ? jobManifestData?.tracking_metrics?.reid_swin6 : null
              const execStats = isSelected ? jobManifestData?.tracking_metrics?.execution : null
              const artifacts = isSelected ? jobManifestData?.manifest?.artifacts || [] : []

              return (
                <div
                  key={job.job_id}
                  className={cn(
                    'bg-slate-950/70 border rounded-xl p-4 space-y-3 transition-colors',
                    isSelected ? 'border-emerald-500/40' : 'border-slate-800'
                  )}
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2.5">
                      <StatusBadge status={job.status} />
                      <span className="text-sm font-semibold text-white">{job.pipeline_name}</span>
                      <code className="text-xs text-slate-500">{job.job_id}</code>
                    </div>
                    <div className="flex items-center gap-3 text-xs text-slate-400 tabular-nums">
                      <button
                        type="button"
                        onClick={async () => {
                          setSelectedJobId(job.job_id)
                          if (matchId) await loadJobTelemetry(matchId, job.job_id)
                        }}
                        className="px-2 py-1 rounded border border-slate-700 hover:border-slate-600 text-slate-200"
                      >
                        {isSelected ? 'Inspecting' : 'Inspect Telemetry'}
                      </button>
                      <button
                        type="button"
                        onClick={() => setShowLogsJobId(showLogs ? null : job.job_id)}
                        className="px-2 py-1 rounded border border-slate-700 hover:border-slate-600 text-slate-300"
                      >
                        {showLogs ? 'Hide Logs' : 'View Logs'}
                      </button>
                      <span className="flex items-center gap-1">
                        <Clock className="w-3.5 h-3.5" />
                        {formatIsoTimestamp(job.started_at)}
                      </span>
                    </div>
                  </div>

                  <div className="flex flex-wrap items-center gap-3 text-xs text-slate-300">
                    <span>
                      Current Stage: <strong className="text-white">{job.current_stage || job.status}</strong>
                    </span>
                    {job.status === 'running' && (
                      <span className="inline-flex items-center gap-1 text-emerald-300">
                        <Loader2 className="w-3.5 h-3.5 animate-spin" />
                        Executing on isolated GPU worker
                      </span>
                    )}
                    {job.status === 'completed' && job.completed_at && (
                      <span className="text-slate-400">
                        Finished: {formatIsoTimestamp(job.completed_at)}
                      </span>
                    )}
                  </div>

                  {job.error_message && (
                    <div className="text-xs text-rose-300 bg-rose-500/10 border border-rose-500/20 rounded p-2.5">
                      {job.error_message}
                    </div>
                  )}

                  {isSelected && metricsSummary && (
                    <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-6 gap-2.5 pt-2 border-t border-slate-800/80 text-xs">
                      <div className="bg-slate-900/70 border border-slate-800 rounded p-2">
                        <span className="text-slate-500 block">Final Tracks</span>
                        <span className="text-white font-semibold tabular-nums">
                          {metricsSummary.final_track_count ?? '—'}
                        </span>
                      </div>
                      <div className="bg-slate-900/70 border border-slate-800 rounded p-2">
                        <span className="text-slate-500 block">Fwd → Bwd → Merge</span>
                        <span className="text-white font-semibold tabular-nums">
                          {metricsSummary.forward_track_count ?? '—'} → {metricsSummary.backward_track_count ?? '—'} → {metricsSummary.merged_track_count ?? '—'}
                        </span>
                      </div>
                      <div className="bg-slate-900/70 border border-slate-800 rounded p-2">
                        <span className="text-slate-500 block">Mean / Med Len</span>
                        <span className="text-white font-semibold tabular-nums">
                          {metricsSummary.final_mean_track_length_frames ?? '—'} / {metricsSummary.final_median_track_length_frames ?? '—'} fr
                        </span>
                      </div>
                      <div className="bg-slate-900/70 border border-slate-800 rounded p-2">
                        <span className="text-slate-500 block">Swin6 Valid</span>
                        <span className="text-white font-semibold tabular-nums">
                          {reidStats?.present ? `${reidStats.valid_embeddings} (${reidStats.coverage_pct}%)` : 'Disabled'}
                        </span>
                      </div>
                      <div className="bg-slate-900/70 border border-slate-800 rounded p-2">
                        <span className="text-slate-500 block">Duration / VRAM</span>
                        <span className="text-white font-semibold tabular-nums">
                          {execStats?.total_duration_sec ?? '—'}s / {execStats?.peak_vram_mb ? `${execStats.peak_vram_mb} MB` : 'n/a'}
                        </span>
                      </div>
                      <div className="bg-slate-900/70 border border-slate-800 rounded p-2">
                        <span className="text-slate-500 block">Parquet Artifacts</span>
                        <span className="text-white font-semibold tabular-nums">
                          {artifacts.length} file(s)
                        </span>
                      </div>
                    </div>
                  )}

                  {isSelected && jobEvents.length > 0 && (
                    <div className="pt-2 border-t border-slate-800/80 space-y-1.5">
                      <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                        Stage Execution Timeline ({jobEvents.length} events)
                      </div>
                      <div className="max-h-44 overflow-y-auto space-y-1 pr-1 text-xs">
                        {jobEvents.map((ev, idx) => (
                          <div key={idx} className="flex items-start justify-between gap-3 bg-slate-900/50 px-2.5 py-1.5 rounded border border-slate-800/70">
                            <span className="text-slate-200">{ev.message}</span>
                            <span className="text-[11px] text-slate-500 shrink-0 tabular-nums">
                              {formatIsoTimestamp(ev.timestamp)}
                            </span>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}

                  {showLogs && (
                    <pre className="mt-2 p-3 rounded-lg bg-slate-900 border border-slate-800 text-[11px] text-slate-300 max-h-64 overflow-auto whitespace-pre-wrap font-mono">
                      {job.logs_text || job.logs || 'No log lines recorded yet.'}
                    </pre>
                  )}
                </div>
              )
            })}
          </div>
        )}
      </section>
    </div>
  )
}
