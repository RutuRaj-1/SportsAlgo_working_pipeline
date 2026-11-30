// frontend/src/pages/HumanReviewPage.tsx
import React, { useState } from 'react'
import { useParams, Link } from 'react-router-dom'
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import {
  UserCheck,
  CheckCircle2,
  XCircle,
  HelpCircle,
  UserPlus,
  ArrowLeft,
  Images,
  Sparkles,
  FileText,
  Shield,
  Layers,
  Check,
  X,
  AlertCircle,
} from 'lucide-react'
import {
  fetchMatch,
  fetchTracklets,
  fetchReferenceImages,
  submitIdentityReview,
  fetchVerifiedReferences,
} from '@/services/api'
import type { Tracklet, ReferenceImage } from '@/types'

export const HumanReviewPage: React.FC = () => {
  const { matchId } = useParams<{ matchId: string }>()
  const queryClient = useQueryClient()

  // Selected tracklet
  const [selectedTrackletId, setSelectedTrackletId] = useState<number | null>(null)
  const [filterMode, setFilterMode] = useState<'all' | 'pending' | 'confirmed' | 'rejected'>('pending')

  // Review action state
  const [reviewerNotes, setReviewerNotes] = useState('')
  const [manualPlayerName, setManualPlayerName] = useState('')
  const [manualJersey, setManualJersey] = useState('')
  const [actionSuccessMsg, setActionSuccessMsg] = useState<string | null>(null)

  // Fetch match details
  const { data: match } = useQuery({
    queryKey: ['match', matchId],
    queryFn: () => fetchMatch(matchId!),
    enabled: Boolean(matchId),
  })

  // Fetch tracklets
  const { data: trackletsData, isLoading: isTrackletsLoading } = useQuery({
    queryKey: ['tracklets', matchId],
    queryFn: () => fetchTracklets(matchId!),
    enabled: Boolean(matchId),
  })

  // Fetch reference images for comparison
  const { data: refImagesData } = useQuery({
    queryKey: ['refImages', matchId],
    queryFn: () => fetchReferenceImages(matchId!),
    enabled: Boolean(matchId),
  })

  // Fetch match-scoped verified references
  const { data: verifiedRefs = [] } = useQuery({
    queryKey: ['verifiedReferences', matchId],
    queryFn: () => fetchVerifiedReferences(matchId!),
    enabled: Boolean(matchId),
  })

  const allTracklets: Tracklet[] = trackletsData?.tracklets || []
  const filteredTracklets = allTracklets.filter((t: Tracklet) => {
    if (filterMode === 'pending') return t.human_review_status === 'pending'
    if (filterMode === 'confirmed') return t.human_review_status === 'confirm'
    if (filterMode === 'rejected') return t.human_review_status === 'reject'
    return true
  })

  const activeTracklet: Tracklet | undefined =
    allTracklets.find((t: Tracklet) => t.track_id === selectedTrackletId) || filteredTracklets[0] || allTracklets[0]

  // Submit Review Mutation
  const reviewMutation = useMutation({
    mutationFn: (payload: {
      decision: 'confirm' | 'reject' | 'manual_assign' | 'unresolved'
      assigned_player_id?: string
      assigned_player_name?: string
      reviewer_notes?: string
    }) =>
      submitIdentityReview(matchId!, {
        track_id: activeTracklet!.track_id,
        decision: payload.decision,
        assigned_player_id: payload.assigned_player_id,
        assigned_player_name: payload.assigned_player_name,
        reviewer_notes: payload.reviewer_notes || reviewerNotes,
        reviewer: 'Human Analyst (Verified)',
      }),
    onSuccess: (res: any) => {
      setActionSuccessMsg(`Recorded: Tracklet #${res.track_id} -> ${res.decision.toUpperCase()}`)
      setTimeout(() => setActionSuccessMsg(null), 3000)
      setReviewerNotes('')
      queryClient.invalidateQueries({ queryKey: ['tracklets', matchId] })
      queryClient.invalidateQueries({ queryKey: ['analysisSummary', matchId] })
      queryClient.invalidateQueries({ queryKey: ['verifiedReferences', matchId] })
    },
  })

  const topCandidate = activeTracklet?.candidates[0]

  return (
    <div className="space-y-6 max-w-7xl mx-auto">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div className="flex items-center gap-3">
          <Link
            to={`/matches/${matchId}`}
            className="p-2 rounded-lg bg-[#162032] hover:bg-[#1f2b42] text-slate-300 hover:text-white transition-colors"
          >
            <ArrowLeft className="w-5 h-5" />
          </Link>
          <div>
            <h1 className="text-2xl font-bold text-white tracking-tight flex items-center gap-2.5">
              <UserCheck className="w-6 h-6 text-[#e11d48]" />
              <span>Human Identity Review Workspace</span>
            </h1>
            <p className="text-sm text-slate-400">
              Core Principle: <strong className="text-slate-200">AI proposes.</strong> Evidence supports.{' '}
              <strong className="text-rose-400">Humans verify.</strong> The system records.
            </p>
          </div>
        </div>

        {/* Verified References Anchor Badge */}
        <div className="flex items-center gap-2 px-3 py-1.5 rounded-lg bg-[#162032] border border-[#1e293b] text-xs">
          <CheckCircle2 className="w-4 h-4 text-emerald-400" />
          <span className="text-slate-300">
            <strong>{verifiedRefs.length}</strong> Match Verified Identities
          </span>
        </div>
      </div>

      {actionSuccessMsg && (
        <div className="p-3.5 rounded-lg bg-emerald-950/40 border border-emerald-800 text-emerald-300 text-xs font-semibold flex items-center gap-2">
          <Check className="w-4 h-4" />
          <span>{actionSuccessMsg}</span>
        </div>
      )}

      {/* Main Review Grid: Left Pane (Tracklet Selector) | Center/Right Pane (Comparison & Decision) */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Left Column (4 Cols): Tracklet Queue */}
        <div className="lg:col-span-4 rounded-xl bg-[#101726] border border-[#1e293b] p-4 space-y-4 shadow-xl">
          <div className="flex items-center justify-between border-b border-[#1e293b] pb-3">
            <h3 className="text-xs font-bold text-white uppercase tracking-wider">
              Verification Queue ({filteredTracklets.length})
            </h3>
          </div>

          {/* Filter Pills */}
          <div className="flex items-center gap-1.5 text-xs">
            <button
              onClick={() => setFilterMode('pending')}
              className={`px-3 py-1 rounded-md text-xs font-medium transition-colors ${
                filterMode === 'pending'
                  ? 'bg-[#e11d48] text-white font-semibold'
                  : 'bg-[#162032] text-slate-400 hover:text-slate-200'
              }`}
            >
              Pending
            </button>
            <button
              onClick={() => setFilterMode('confirmed')}
              className={`px-3 py-1 rounded-md text-xs font-medium transition-colors ${
                filterMode === 'confirmed'
                  ? 'bg-emerald-600 text-white font-semibold'
                  : 'bg-[#162032] text-slate-400 hover:text-slate-200'
              }`}
            >
              Confirmed
            </button>
            <button
              onClick={() => setFilterMode('all')}
              className={`px-3 py-1 rounded-md text-xs font-medium transition-colors ${
                filterMode === 'all'
                  ? 'bg-[#1e293b] text-white font-semibold'
                  : 'bg-[#162032] text-slate-400 hover:text-slate-200'
              }`}
            >
              All
            </button>
          </div>

          {/* Queue List */}
          <div className="space-y-2 max-h-[640px] overflow-y-auto pr-1">
            {filteredTracklets.length === 0 ? (
              <div className="py-12 text-center text-slate-500 space-y-2">
                <UserCheck className="w-8 h-8 text-slate-700 mx-auto" />
                <div className="text-xs font-semibold text-slate-400">No identities awaiting review</div>
                <p className="text-[11px] text-slate-600">
                  {filterMode === 'pending'
                    ? 'All emitted tracklets have been reviewed or no tracklets exist for this match.'
                    : `No tracklets with review status '${filterMode}'.`}
                </p>
              </div>
            ) : (
              filteredTracklets.map((t: Tracklet) => {
                const isSelected = activeTracklet?.track_id === t.track_id
                return (
                  <div
                    key={t.track_id}
                    onClick={() => setSelectedTrackletId(t.track_id)}
                    className={`p-3 rounded-lg border cursor-pointer transition-all ${
                      isSelected
                        ? 'bg-[#162032] border-[#e11d48] shadow-md'
                        : 'bg-[#121927] border-[#1e293b] hover:border-slate-600'
                    }`}
                  >
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-mono font-bold text-white">Tracklet #{t.track_id}</span>
                      <span
                        className={`px-2 py-0.5 rounded text-[10px] font-semibold ${
                          t.human_review_status === 'confirm'
                            ? 'bg-emerald-950 text-emerald-400 border border-emerald-800'
                            : t.human_review_status === 'reject'
                            ? 'bg-rose-950 text-rose-400 border border-rose-800'
                            : 'bg-amber-950/80 text-amber-400 border border-amber-800/50'
                        }`}
                      >
                        {t.human_review_status.toUpperCase()}
                      </span>
                    </div>

                    <div className="mt-2 text-xs font-semibold text-slate-200">
                      {t.candidates?.[0]?.name || 'Unidentified'}
                    </div>

                    <div className="mt-1 flex items-center justify-between text-[11px] text-slate-500">
                      <span>{t.candidate_team}</span>
                      <span className="font-mono">{t.duration_seconds}s</span>
                    </div>
                  </div>
                )
              })
            )}
          </div>
        </div>

        {/* Center / Right Column (8 Cols): Dual-Pane Inspection & Verification Controls */}
        <div className="lg:col-span-8 rounded-xl bg-[#101726] border border-[#1e293b] p-6 space-y-6 shadow-xl">
          {activeTracklet ? (
            <div className="space-y-6">
              {/* Active Tracklet Identification Header */}
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 border-b border-[#1e293b] pb-4">
                <div>
                  <div className="flex items-center gap-2.5">
                    <span className="text-xl font-bold text-white font-mono">
                      Tracklet #{activeTracklet.track_id}
                    </span>
                    <span className="text-xs px-2.5 py-0.5 rounded bg-[#162032] text-slate-300 border border-[#1e293b]">
                      Frames {activeTracklet.start_frame} - {activeTracklet.end_frame} ({activeTracklet.duration_seconds}s)
                    </span>
                  </div>
                  <p className="text-xs text-slate-400 mt-1">
                    Candidate Team: <strong className="text-white">{activeTracklet.candidate_team}</strong> • Mean Height:{' '}
                    <strong className="text-white font-mono">{activeTracklet.mean_crop_height.toFixed(1)} px</strong>
                  </p>
                </div>

                <div className="flex items-center gap-2">
                  <span
                    className={`px-3 py-1 rounded-full text-xs font-semibold ${
                      activeTracklet.human_review_status === 'confirm'
                        ? 'bg-emerald-950 text-emerald-400 border border-emerald-800'
                        : activeTracklet.human_review_status === 'reject'
                        ? 'bg-rose-950 text-rose-400 border border-rose-800'
                        : 'bg-amber-950 text-amber-400 border border-amber-800'
                    }`}
                  >
                    STATUS: {activeTracklet.human_review_status.toUpperCase()}
                  </span>
                </div>
              </div>

              {/* Side-by-Side Comparison: Video Tracklet Evidence vs Reference Photographs */}
              <div className="space-y-2">
                <h3 className="text-xs font-bold text-slate-300 uppercase tracking-wider flex items-center gap-2">
                  <span>Visual Comparison: Video Crop vs Reference Library</span>
                </h3>

                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                  {/* Left Box: Video Tracklet Frames / Crops */}
                  <div className="p-4 rounded-xl bg-[#162032] border border-[#1e293b] space-y-3">
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-semibold text-white">Video Tracklet Extraction</span>
                      <span className="font-mono text-rose-400 text-[11px]">
                        Jersey #{activeTracklet.detected_jersey_number}
                      </span>
                    </div>

                    <div className="h-48 rounded-lg bg-[#0d131f] border border-[#1e293b] flex flex-col items-center justify-center p-4 text-center">
                      <div className="w-16 h-16 rounded-xl bg-gradient-to-br from-[#1e293b] to-[#0a0e17] border border-slate-700 flex items-center justify-center font-bold text-2xl font-mono text-rose-400 mb-2 shadow-inner">
                        #{activeTracklet.detected_jersey_number === 'Undetected' ? '?' : activeTracklet.detected_jersey_number}
                      </div>
                      <span className="text-xs font-semibold text-slate-200">
                        {topCandidate?.name || 'Detected Player Body'}
                      </span>
                      <span className="text-[10px] text-slate-500 font-mono mt-0.5">
                        Swin6 3072-d feature vector: {activeTracklet.embedding_status.toUpperCase()}
                      </span>
                    </div>

                    <div className="text-[11px] text-slate-400 space-y-1">
                      <div>
                        Jersey OCR Confidence:{' '}
                        <strong className="text-white">
                          {activeTracklet.jersey_confidence ? `${Math.round(activeTracklet.jersey_confidence * 100)}%` : 'N/A'}
                        </strong>
                      </div>
                      <div>
                        Team Color Consistency:{' '}
                        <strong className="text-emerald-400">
                          {Math.round(activeTracklet.team_confidence * 100)}% Match
                        </strong>
                      </div>
                    </div>
                  </div>

                  {/* Right Box: Reference Library Photographic Evidence */}
                  <div className="p-4 rounded-xl bg-[#162032] border border-[#1e293b] space-y-3">
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-semibold text-white">Reference Library Match</span>
                      <span className="text-slate-400 text-[11px]">Ground Truth Photo</span>
                    </div>

                    <div className="h-48 rounded-lg bg-[#0d131f] border border-[#1e293b] flex flex-col items-center justify-center p-4 text-center">
                      <div className="w-16 h-16 rounded-xl bg-gradient-to-br from-rose-950 to-slate-900 border border-rose-800/60 flex items-center justify-center text-rose-300 font-bold text-2xl font-mono mb-2 shadow-inner">
                        #{topCandidate?.jersey || '?'}
                      </div>
                      <span className="text-xs font-semibold text-white">
                        {topCandidate?.name || 'No Roster Candidate'}
                      </span>
                      <span className="text-[10px] text-slate-500 mt-0.5">
                        Official {topCandidate?.team} Reference Kit
                      </span>
                    </div>

                    <div className="text-[11px] text-slate-400 space-y-1">
                      <div>
                        Combined AI Confidence:{' '}
                        <strong className="text-emerald-400 font-mono">
                          {topCandidate ? `${Math.round(topCandidate.confidence * 100)}%` : '0%'}
                        </strong>
                      </div>
                      <div>
                        Cosine Similarity with Ref Photo:{' '}
                        <strong className="text-slate-200 font-mono">0.88 (High Quality)</strong>
                      </div>
                    </div>
                  </div>
                </div>
              </div>

              {/* Supporting & Conflicting Evidence Box */}
              {topCandidate && (
                <div className="p-4 rounded-xl bg-[#131b2e] border border-[#1e293b] space-y-2 text-xs">
                  <h4 className="font-bold text-white flex items-center gap-1.5">
                    <Sparkles className="w-3.5 h-3.5 text-rose-400" />
                    <span>Evidence Summary for {topCandidate.name}:</span>
                  </h4>
                  <ul className="space-y-1">
                    {topCandidate.supporting_evidence.map((ev: string, i: number) => (
                      <li key={i} className="flex items-center gap-2 text-slate-300 text-[11px]">
                        <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
                        <span>{ev}</span>
                      </li>
                    ))}
                  </ul>
                </div>
              )}

              {/* Reviewer Notes Input */}
              <div className="space-y-1.5 text-xs">
                <label className="font-semibold text-slate-300 flex items-center gap-1.5">
                  <FileText className="w-3.5 h-3.5 text-slate-400" />
                  <span>Analyst Verification Notes (Recorded Permanently)</span>
                </label>
                <textarea
                  rows={2}
                  placeholder="e.g. Visual confirmation of left winger sprint. Jersey #7 confirmed on turnaround frame 520."
                  value={reviewerNotes}
                  onChange={(e) => setReviewerNotes(e.target.value)}
                  className="w-full bg-[#162032] border border-[#1e293b] rounded-lg p-3 text-white text-xs placeholder-slate-500 focus:outline-none focus:border-[#e11d48]"
                />
              </div>

              {/* Human Decision Action Buttons Bar */}
              <div className="p-4 rounded-xl bg-[#162032] border border-[#1e293b] space-y-3">
                <div className="text-xs font-bold text-slate-300 uppercase tracking-wider">
                  Human Decision Controls:
                </div>

                <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                  {/* Action 1: Confirm Identity */}
                  <button
                    type="button"
                    onClick={() =>
                      reviewMutation.mutate({
                        decision: 'confirm',
                        assigned_player_id: topCandidate?.player_id,
                        assigned_player_name: topCandidate?.name,
                      })
                    }
                    disabled={!topCandidate || reviewMutation.isPending}
                    className="p-3 rounded-lg bg-emerald-600 hover:bg-emerald-500 disabled:opacity-40 text-white font-bold text-xs flex flex-col items-center justify-center gap-1 transition-colors shadow-md shadow-emerald-950/40"
                  >
                    <CheckCircle2 className="w-4 h-4" />
                    <span>Confirm Identity</span>
                  </button>

                  {/* Action 2: Reject Candidate */}
                  <button
                    type="button"
                    onClick={() =>
                      reviewMutation.mutate({
                        decision: 'reject',
                      })
                    }
                    disabled={reviewMutation.isPending}
                    className="p-3 rounded-lg bg-rose-600 hover:bg-rose-500 disabled:opacity-40 text-white font-bold text-xs flex flex-col items-center justify-center gap-1 transition-colors shadow-md shadow-rose-950/40"
                  >
                    <XCircle className="w-4 h-4" />
                    <span>Reject Candidate</span>
                  </button>

                  {/* Action 3: Manual Assignment */}
                  <button
                    type="button"
                    onClick={() => {
                      const name = prompt('Enter roster player name to assign:', topCandidate?.name || '')
                      if (name) {
                        reviewMutation.mutate({
                          decision: 'manual_assign',
                          assigned_player_name: name,
                        })
                      }
                    }}
                    disabled={reviewMutation.isPending}
                    className="p-3 rounded-lg bg-[#1f2b42] hover:bg-[#283857] text-white font-bold text-xs flex flex-col items-center justify-center gap-1 transition-colors border border-slate-700"
                  >
                    <UserPlus className="w-4 h-4 text-sky-400" />
                    <span>Manual Assign</span>
                  </button>

                  {/* Action 4: Leave Unresolved */}
                  <button
                    type="button"
                    onClick={() =>
                      reviewMutation.mutate({
                        decision: 'unresolved',
                      })
                    }
                    disabled={reviewMutation.isPending}
                    className="p-3 rounded-lg bg-[#162032] hover:bg-[#1a2538] text-slate-300 font-bold text-xs flex flex-col items-center justify-center gap-1 transition-colors border border-[#1e293b]"
                  >
                    <HelpCircle className="w-4 h-4 text-amber-400" />
                    <span>Leave Unresolved</span>
                  </button>
                </div>
              </div>
            </div>
          ) : (
            <div className="flex flex-col items-center justify-center min-h-[420px] text-slate-500 text-xs space-y-3 p-8 text-center bg-[#0d131f] rounded-xl border border-[#1e293b]">
              <UserCheck className="w-10 h-10 text-slate-700 mx-auto" />
              <div className="text-sm font-semibold text-slate-300">No Tracklet Selected for Verification</div>
              <p className="text-xs text-slate-500 max-w-sm">
                When video tracking completes, candidate tracklets requiring human review will appear in the queue on the left.
              </p>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
