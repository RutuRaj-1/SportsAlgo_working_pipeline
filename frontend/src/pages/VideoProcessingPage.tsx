// frontend/src/pages/VideoProcessingPage.tsx
import React, { useEffect, useState, useRef } from 'react'
import { Link } from 'react-router-dom'
import {
  Video,
  Upload,
  Play,
  CheckCircle2,
  AlertCircle,
  Clock,
  Layers,
  Settings,
  Terminal,
  RefreshCw,
  Cpu,
  FileVideo,
  Eye,
  Check
} from 'lucide-react'
import { api } from '../services/api'
import { useMatchStore } from '../store/useMatchStore'
import type { Match, PipelineDefinition, ProcessingJob } from '../types'

export const VideoProcessingPage: React.FC = () => {
  const { activeMatchId } = useMatchStore()
  const [match, setMatch] = useState<Match | null>(null)
  const [pipelines, setPipelines] = useState<PipelineDefinition[]>([])
  const [selectedPipelineId, setSelectedPipelineId] = useState('deep_eiou_swin6')
  const [pipelineParams, setPipelineParams] = useState<Record<string, any>>({
    detector_backend: 'YOLO11m',
    conf_thresh: 0.35,
    iou_thresh: 0.30,
    swin6_crop_gate: 96,
    aflink_gap: 30,
    smoothing_method: 'gsi',
  })
  const [jobs, setJobs] = useState<ProcessingJob[]>([])
  const [loading, setLoading] = useState(true)

  // Upload Video State
  const [uploadFile, setUploadFile] = useState<File | null>(null)
  const [uploadingVideo, setUploadingVideo] = useState(false)
  const [videoUploadSuccess, setVideoUploadSuccess] = useState<string | null>(null)
  const [videoUploadError, setVideoUploadError] = useState<string | null>(null)

  // Trigger Job State
  const [triggeringJob, setTriggeringJob] = useState(false)
  const [jobError, setJobError] = useState<string | null>(null)

  const videoInputRef = useRef<HTMLInputElement | null>(null)

  const loadData = async () => {
    if (!activeMatchId) return
    try {
      const [m, pList, jList] = await Promise.all([
        api.getMatch(activeMatchId),
        api.getPipelines(),
        api.getMatchJobs(activeMatchId),
      ])
      setMatch(m)
      setPipelines(pList)
      setJobs(jList)
      setLoading(false)
    } catch (err) {
      console.error(err)
      setLoading(false)
    }
  }

  useEffect(() => {
    loadData()
    const interval = setInterval(() => {
      if (activeMatchId) {
        api.getMatchJobs(activeMatchId).then(setJobs).catch(() => {})
      }
    }, 4000)
    return () => clearInterval(interval)
  }, [activeMatchId])

  const handleVideoSelect = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files.length > 0) {
      const file = e.target.files[0]
      if (!['video/mp4', 'video/quicktime', 'video/x-matroska'].includes(file.type) && !file.name.endsWith('.mp4')) {
        setVideoUploadError('Please select a valid MP4/MOV video container.')
        return
      }
      setUploadFile(file)
      setVideoUploadError(null)
    }
  }

  const handleVideoUpload = async () => {
    if (!activeMatchId || !uploadFile) return
    setUploadingVideo(true)
    setVideoUploadError(null)
    setVideoUploadSuccess(null)
    try {
      const res = await api.uploadMatchVideo(activeMatchId, uploadFile)
      setVideoUploadSuccess(`Video ${uploadFile.name} attached (${res.frames} frames, ${res.duration_s}s)`)
      setUploadFile(null)
      loadData()
    } catch (err: any) {
      setVideoUploadError(err.message || 'Video upload failed')
    } finally {
      setUploadingVideo(false)
    }
  }

  const handleStartProcessing = async () => {
    if (!activeMatchId) return
    setTriggeringJob(true)
    setJobError(null)
    try {
      await api.processMatch(activeMatchId, {
        pipeline_id: selectedPipelineId,
        parameters: pipelineParams,
      })
      loadData()
    } catch (err: any) {
      setJobError(err.message || 'Failed to start pipeline job')
    } finally {
      setTriggeringJob(false)
    }
  }

  const selectedPipeline = pipelines.find((p) => p.id === selectedPipelineId) || pipelines[0]
  const latestJob = jobs.length > 0 ? jobs[0] : null

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 pb-2 border-b border-slate-800">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-white flex items-center gap-2.5">
            <Video className="w-6 h-6 text-rose-500" />
            <span>Video Processing & Pipeline Orchestration</span>
          </h1>
          <p className="text-xs text-slate-400 mt-1">
            Dispatch match video into the SportsAlgo computer vision pipeline and monitor multi-stage execution.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <button
            onClick={loadData}
            className="p-2 rounded bg-slate-900 border border-slate-700 text-slate-300 hover:text-white"
            title="Refresh job status"
          >
            <RefreshCw className="w-4 h-4" />
          </button>
        </div>
      </div>

      {/* Match Banner */}
      {match && (
        <div className="p-4 rounded-lg bg-[#0F1623] border border-slate-800 flex flex-wrap items-center justify-between gap-4 text-xs">
          <div className="space-y-1">
            <span className="text-[10px] font-semibold uppercase text-slate-400 tracking-wider">Target Match</span>
            <div className="text-sm font-bold text-white flex items-center gap-2">
              <span>{match.name}</span>
              <span className="text-xs font-normal text-slate-400">({match.team_a} vs {match.team_b})</span>
            </div>
          </div>
          <div className="flex items-center gap-4 text-slate-300">
            <div>
              <span className="text-slate-400 block text-[10px] uppercase">Format</span>
              <span className="font-semibold text-white">{match.competition_format}</span>
            </div>
            <div>
              <span className="text-slate-400 block text-[10px] uppercase">Kit Condition</span>
              <span className="font-semibold text-white">{match.identification_conditions}</span>
            </div>
            <div>
              <span className="text-slate-400 block text-[10px] uppercase">Video State</span>
              <span className={`font-semibold ${match.video_uploaded ? 'text-emerald-400' : 'text-amber-400'}`}>
                {match.video_uploaded ? 'Uploaded' : 'No Video'}
              </span>
            </div>
          </div>
        </div>
      )}

      {/* Main Grid: Upload & Pipeline Config on Left, Execution & Logs on Right */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Left Column: Video Attachment and Pipeline Configuration */}
        <div className="space-y-6">
          {/* Step 1: Match Video Attachment */}
          <div className="p-5 rounded-lg bg-[#0F1623] border border-slate-800 space-y-4">
            <div className="flex items-center justify-between pb-2 border-b border-slate-800">
              <h3 className="text-xs font-bold uppercase tracking-wider text-rose-400 flex items-center gap-2">
                <span>1. Attach Match Video</span>
              </h3>
              {match?.video_uploaded ? (
                <span className="text-[11px] text-emerald-400 font-medium flex items-center gap-1 font-mono">
                  <CheckCircle2 className="w-3.5 h-3.5" /> Video Ready ({match.video_filename})
                </span>
              ) : (
                <span className="text-[11px] text-amber-400 font-mono">Required for tracking</span>
              )}
            </div>

            {videoUploadSuccess && (
              <div className="p-3 rounded bg-emerald-950/40 border border-emerald-800 text-emerald-300 text-xs flex items-center gap-2">
                <Check className="w-4 h-4 text-emerald-400" />
                <span>{videoUploadSuccess}</span>
              </div>
            )}

            {videoUploadError && (
              <div className="p-3 rounded bg-red-950/40 border border-red-800 text-red-300 text-xs flex items-center gap-2">
                <AlertCircle className="w-4 h-4 text-red-400" />
                <span>{videoUploadError}</span>
              </div>
            )}

            {/* Video Dropzone */}
            <div
              onClick={() => videoInputRef.current?.click()}
              className="border-2 border-dashed border-slate-700 hover:border-rose-500 rounded-lg p-5 text-center cursor-pointer bg-slate-900/40 transition-colors space-y-2"
            >
              <input
                type="file"
                ref={videoInputRef}
                onChange={handleVideoSelect}
                accept="video/mp4,video/quicktime,.mp4,.mov"
                className="hidden"
              />
              <FileVideo className="w-7 h-7 text-slate-400 mx-auto" />
              <div className="text-xs font-semibold text-slate-200">
                {uploadFile ? uploadFile.name : 'Click to select or drop football match video (MP4/H.264)'}
              </div>
              <div className="text-[10px] text-slate-400 font-mono">
                Supports up to 1080p broadcast resolution (Max 2GB)
              </div>
            </div>

            {uploadFile && (
              <div className="flex items-center justify-between pt-2">
                <span className="text-xs text-slate-300 font-mono">
                  Size: {(uploadFile.size / (1024 * 1024)).toFixed(1)} MB
                </span>
                <button
                  type="button"
                  onClick={handleVideoUpload}
                  disabled={uploadingVideo}
                  className="px-4 py-1.5 rounded bg-rose-600 hover:bg-rose-500 text-white font-medium text-xs tracking-wide shadow-sm flex items-center gap-1.5"
                >
                  <Upload className="w-3.5 h-3.5" />
                  <span>{uploadingVideo ? 'Uploading...' : 'Upload & Validate'}</span>
                </button>
              </div>
            )}
          </div>

          {/* Step 2: Pipeline Selection & Parameters */}
          <div className="p-5 rounded-lg bg-[#0F1623] border border-slate-800 space-y-4">
            <div className="pb-2 border-b border-slate-800">
              <h3 className="text-xs font-bold uppercase tracking-wider text-rose-400 flex items-center gap-2">
                <span>2. Pipeline Architecture & Parameter Tuning</span>
              </h3>
              <p className="text-[11px] text-slate-400 mt-0.5">
                Select from verified backend tracking and identity modules.
              </p>
            </div>

            {/* Pipeline Selector */}
            <div className="space-y-1.5">
              <label className="text-xs font-semibold text-slate-300">Registered Pipeline Engine</label>
              <select
                value={selectedPipelineId}
                onChange={(e) => setSelectedPipelineId(e.target.value)}
                className="w-full px-3 py-2 rounded bg-slate-900 border border-slate-700 text-xs text-slate-100 font-medium focus:outline-none focus:border-rose-500"
              >
                {pipelines.map((pipe) => (
                  <option key={pipe.id} value={pipe.id}>
                    {pipe.name} ({pipe.version}) {pipe.is_default ? '★ Recommended' : ''}
                  </option>
                ))}
              </select>
            </div>

            {/* Pipeline Capability Description */}
            {selectedPipeline && (
              <div className="p-3 rounded bg-slate-900/70 border border-slate-800 space-y-2 text-xs">
                <p className="text-slate-300 leading-relaxed text-[11px]">{selectedPipeline.description}</p>
                <div className="flex flex-wrap gap-1.5 pt-1">
                  <span className="text-[10px] text-slate-400">Supported:</span>
                  {selectedPipeline.supported_conditions.map((sc, i) => (
                    <span key={i} className="text-[9px] px-1.5 py-0.2 rounded bg-slate-800 text-slate-300 font-mono">
                      {sc}
                    </span>
                  ))}
                </div>
              </div>
            )}

            {/* Dynamic Pipeline Parameters */}
            <div className="space-y-3 pt-2">
              <div className="text-[11px] font-semibold uppercase text-slate-400 tracking-wider">
                Pipeline Execution Parameters
              </div>

              <div className="grid grid-cols-2 gap-3 text-xs">
                <div className="space-y-1">
                  <label className="text-slate-300 text-[11px]">Detector Candidate</label>
                  <select
                    value={pipelineParams.detector_backend}
                    onChange={(e) => setPipelineParams({ ...pipelineParams, detector_backend: e.target.value })}
                    className="w-full px-2.5 py-1.5 rounded bg-slate-900 border border-slate-700 text-xs text-slate-200"
                  >
                    <option value="YOLO11m">YOLO11m (Optimal)</option>
                    <option value="YOLO26m">YOLO26m (No-DFL)</option>
                    <option value="YOLOv8m">YOLOv8m (Baseline)</option>
                  </select>
                </div>

                <div className="space-y-1">
                  <label className="text-slate-300 text-[11px]">Swin6 Crop Gate</label>
                  <select
                    value={pipelineParams.swin6_crop_gate}
                    onChange={(e) => setPipelineParams({ ...pipelineParams, swin6_crop_gate: Number(e.target.value) })}
                    className="w-full px-2.5 py-1.5 rounded bg-slate-900 border border-slate-700 text-xs text-slate-200"
                  >
                    <option value={96}>&ge; 96px (Standard)</option>
                    <option value={64}>&ge; 64px (Lenient)</option>
                    <option value={128}>&ge; 128px (Strict)</option>
                  </select>
                </div>

                <div className="space-y-1">
                  <label className="text-slate-300 text-[11px]">Tracking IoU Thresh</label>
                  <input
                    type="number"
                    step="0.05"
                    min="0.1"
                    max="0.8"
                    value={pipelineParams.iou_thresh}
                    onChange={(e) => setPipelineParams({ ...pipelineParams, iou_thresh: parseFloat(e.target.value) })}
                    className="w-full px-2.5 py-1.5 rounded bg-slate-900 border border-slate-700 text-xs text-slate-200 font-mono"
                  />
                </div>

                <div className="space-y-1">
                  <label className="text-slate-300 text-[11px]">AFLink Gap (Frames)</label>
                  <input
                    type="number"
                    step="5"
                    min="10"
                    max="120"
                    value={pipelineParams.aflink_gap}
                    onChange={(e) => setPipelineParams({ ...pipelineParams, aflink_gap: parseInt(e.target.value) })}
                    className="w-full px-2.5 py-1.5 rounded bg-slate-900 border border-slate-700 text-xs text-slate-200 font-mono"
                  />
                </div>
              </div>
            </div>

            {/* Start Pipeline Action */}
            <div className="pt-3 border-t border-slate-800">
              {jobError && (
                <div className="p-3 mb-3 rounded bg-red-950/40 border border-red-800 text-red-300 text-xs">
                  {jobError}
                </div>
              )}
              <button
                type="button"
                onClick={handleStartProcessing}
                disabled={triggeringJob || !match?.video_uploaded}
                className="w-full py-2.5 rounded bg-rose-600 hover:bg-rose-500 disabled:opacity-40 text-white font-semibold text-xs tracking-wider uppercase flex items-center justify-center gap-2 shadow-sm transition-all"
              >
                {triggeringJob ? (
                  <>
                    <div className="w-3.5 h-3.5 border-2 border-white border-t-transparent rounded-full animate-spin" />
                    <span>Enqueuing Pipeline Job...</span>
                  </>
                ) : (
                  <>
                    <Play className="w-4 h-4 fill-current" />
                    <span>Start Video Processing Pipeline</span>
                  </>
                )}
              </button>
              {!match?.video_uploaded && (
                <p className="text-[10px] text-amber-400 mt-1.5 text-center">
                  * Match video must be uploaded before triggering pipeline execution.
                </p>
              )}
            </div>
          </div>
        </div>

        {/* Right Column: Active Job Status & Live Execution Logs */}
        <div className="space-y-6">
          <div className="p-5 rounded-lg bg-[#0F1623] border border-slate-800 space-y-4">
            <div className="flex items-center justify-between pb-2 border-b border-slate-800">
              <h3 className="text-xs font-bold uppercase tracking-wider text-white flex items-center gap-2">
                <Cpu className="w-4 h-4 text-rose-500" />
                <span>Pipeline Execution Progress</span>
              </h3>
              {latestJob && (
                <span className={`text-[10px] px-2 py-0.5 rounded font-mono font-medium ${
                  latestJob.status === 'completed'
                    ? 'bg-emerald-950 text-emerald-300 border border-emerald-800/60'
                    : latestJob.status === 'running'
                    ? 'bg-amber-950 text-amber-300 border border-amber-800/60 animate-pulse'
                    : 'bg-slate-800 text-slate-300'
                }`}>
                  {latestJob.status.toUpperCase()}
                </span>
              )}
            </div>

            {latestJob ? (
              <div className="space-y-4">
                {/* Progress bar */}
                <div className="space-y-1.5">
                  <div className="flex justify-between text-xs text-slate-300">
                    <span className="font-semibold">{latestJob.current_stage || 'Executing Stages'}</span>
                    <span className="font-mono text-rose-400">{latestJob.progress_pct}%</span>
                  </div>
                  <div className="w-full bg-slate-900 rounded-full h-2 overflow-hidden border border-slate-800">
                    <div
                      className={`h-full transition-all duration-300 ${
                        latestJob.status === 'completed' ? 'bg-emerald-500' : 'bg-rose-600'
                      }`}
                      style={{ width: `${latestJob.progress_pct}%` }}
                    />
                  </div>
                </div>

                {/* Stages Checklist */}
                <div className="grid grid-cols-2 gap-2 text-[11px] text-slate-400 pt-1">
                  <div className="flex items-center gap-1.5">
                    <CheckCircle2 className={`w-3.5 h-3.5 ${latestJob.progress_pct >= 25 ? 'text-emerald-400' : 'text-slate-600'}`} />
                    <span>Stage 1: YOLO Detection</span>
                  </div>
                  <div className="flex items-center gap-1.5">
                    <CheckCircle2 className={`w-3.5 h-3.5 ${latestJob.progress_pct >= 45 ? 'text-emerald-400' : 'text-slate-600'}`} />
                    <span>Stage 2b: Swin6 ReID</span>
                  </div>
                  <div className="flex items-center gap-1.5">
                    <CheckCircle2 className={`w-3.5 h-3.5 ${latestJob.progress_pct >= 75 ? 'text-emerald-400' : 'text-slate-600'}`} />
                    <span>Stage 3–5: Deep-EIoU</span>
                  </div>
                  <div className="flex items-center gap-1.5">
                    <CheckCircle2 className={`w-3.5 h-3.5 ${latestJob.progress_pct >= 100 ? 'text-emerald-400' : 'text-slate-600'}`} />
                    <span>Stage 6–9: AFLink & Emit</span>
                  </div>
                </div>

                {/* Job metadata */}
                <div className="p-3 rounded bg-slate-900/60 border border-slate-800/80 text-[11px] space-y-1 text-slate-300 font-mono">
                  <div className="flex justify-between">
                    <span className="text-slate-400">Job ID:</span>
                    <span>{latestJob.job_id}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-400">Pipeline:</span>
                    <span>{latestJob.pipeline_name}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-400">Started:</span>
                    <span>{latestJob.started_at ? new Date(latestJob.started_at).toLocaleTimeString() : 'Pending'}</span>
                  </div>
                </div>

                {/* Next Step Shortcut */}
                {latestJob.status === 'completed' && (
                  <div className="pt-2">
                    <Link
                      to="/analysis"
                      className="w-full flex items-center justify-center gap-2 py-2 rounded bg-emerald-950/80 hover:bg-emerald-900 border border-emerald-700/60 text-emerald-300 font-semibold text-xs transition-colors"
                    >
                      <Eye className="w-4 h-4" />
                      <span>Open Analysis Workspace & Inspect Tracklets &rarr;</span>
                    </Link>
                  </div>
                )}
              </div>
            ) : (
              <div className="py-8 text-center text-slate-400 text-xs">
                No active or previous processing jobs for this match.
              </div>
            )}
          </div>

          {/* Execution Terminal / Logs View */}
          <div className="p-5 rounded-lg bg-[#0F1623] border border-slate-800 space-y-3">
            <div className="flex items-center justify-between pb-2 border-b border-slate-800">
              <h3 className="text-xs font-bold uppercase tracking-wider text-slate-300 flex items-center gap-2">
                <Terminal className="w-4 h-4 text-slate-400" />
                <span>Backend Execution Terminal Output</span>
              </h3>
              <span className="text-[10px] text-slate-400 font-mono">stdout / stderr</span>
            </div>

            <div className="bg-black/80 rounded p-3 font-mono text-[11px] text-emerald-400/90 h-56 overflow-y-auto space-y-1 border border-slate-900">
              {latestJob && latestJob.logs_text ? (
                latestJob.logs_text.split('\n').map((line, idx) => (
                  <div key={idx} className="leading-snug">
                    {line}
                  </div>
                ))
              ) : (
                <div className="text-slate-600 italic">Waiting for pipeline execution trigger...</div>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}
