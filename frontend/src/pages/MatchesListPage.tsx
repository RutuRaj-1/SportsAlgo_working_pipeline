// frontend/src/pages/MatchesListPage.tsx
import React, { useState } from 'react'
import { Link } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import {
  Trophy,
  Search,
  Filter,
  Plus,
  Images,
  Layers,
  Shield,
  UserCheck,
  Calendar,
  MapPin,
  CheckCircle,
} from 'lucide-react'
import { fetchMatches } from '@/services/api'
import type { CompetitionFormat, PlayerIdentificationCondition, Match } from '@/types'

export const MatchesListPage: React.FC = () => {
  const [search, setSearch] = useState('')
  const [competitionFormat, setCompetitionFormat] = useState('All')
  const [identificationCondition, setIdentificationCondition] = useState('All')
  const [status, setStatus] = useState('All')

  const { data, isLoading, error, refetch } = useQuery({
    queryKey: ['matches', competitionFormat, identificationCondition, status, search],
    queryFn: () =>
      fetchMatches({
        competition_format: competitionFormat,
        identification_conditions: identificationCondition,
        status: status,
        search: search,
      }),
  })

  return (
    <div className="space-y-6 max-w-7xl mx-auto">
      {/* Page Title & Actions */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white tracking-tight flex items-center gap-2.5">
            <Trophy className="w-6 h-6 text-[#e11d48]" />
            <span>Match Management</span>
          </h1>
          <p className="text-sm text-slate-400">
            Configure match records, visual kit conditions, and manage computer vision workflows.
          </p>
        </div>
        <Link
          to="/matches/new"
          className="inline-flex items-center gap-2 px-4 py-2.5 rounded-lg bg-[#e11d48] hover:bg-[#be123c] text-white text-sm font-semibold tracking-wide transition-all shadow-md shadow-rose-950/40 active:scale-95"
        >
          <Plus className="w-4 h-4" />
          <span>New Match</span>
        </Link>
      </div>

      {/* Filter and Search Bar */}
      <div className="p-4 rounded-xl bg-[#101726] border border-[#1e293b] space-y-4">
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          {/* Search Box */}
          <div className="relative">
            <Search className="w-4 h-4 text-slate-400 absolute left-3 top-3" />
            <input
              type="text"
              placeholder="Search match, team or venue..."
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              className="w-full bg-[#162032] border border-[#1e293b] rounded-lg pl-9 pr-4 py-2 text-sm text-white placeholder-slate-400 focus:outline-none focus:border-[#e11d48] transition-colors"
            />
          </div>

          {/* Independent Competition Format Dropdown */}
          <div>
            <select
              value={competitionFormat}
              onChange={(e) => setCompetitionFormat(e.target.value)}
              className="w-full bg-[#162032] border border-[#1e293b] rounded-lg px-3 py-2 text-sm text-white focus:outline-none focus:border-[#e11d48] transition-colors"
            >
              <option value="All">All Formats (Casual, League, etc.)</option>
              <option value="League">League</option>
              <option value="Tournament">Tournament</option>
              <option value="Friendly">Friendly</option>
              <option value="Training">Training</option>
              <option value="Casual">Casual</option>
            </select>
          </div>

          {/* Independent Player Identification Condition Dropdown */}
          <div>
            <select
              value={identificationCondition}
              onChange={(e) => setIdentificationCondition(e.target.value)}
              className="w-full bg-[#162032] border border-[#1e293b] rounded-lg px-3 py-2 text-sm text-white focus:outline-none focus:border-[#e11d48] transition-colors"
            >
              <option value="All">All Conditions (Jerseys, Bibs, etc.)</option>
              <option value="Standard Jerseys">Standard Jerseys</option>
              <option value="Training Bibs">Training Bibs</option>
              <option value="Mixed Equipment">Mixed Equipment</option>
              <option value="No Standard Kit">No Standard Kit</option>
              <option value="Unknown">Unknown</option>
            </select>
          </div>

          {/* Match Status Dropdown */}
          <div>
            <select
              value={status}
              onChange={(e) => setStatus(e.target.value)}
              className="w-full bg-[#162032] border border-[#1e293b] rounded-lg px-3 py-2 text-sm text-white focus:outline-none focus:border-[#e11d48] transition-colors"
            >
              <option value="All">All Statuses</option>
              <option value="created">Created (Awaiting Media)</option>
              <option value="ready">Ready (Video Uploaded)</option>
              <option value="processing">Processing</option>
              <option value="completed">Completed</option>
            </select>
          </div>
        </div>
      </div>

      {/* Matches Grid List */}
      {isLoading ? (
        <div className="flex items-center justify-center p-16">
          <div className="w-8 h-8 border-2 border-rose-500 border-t-transparent rounded-full animate-spin"></div>
        </div>
      ) : error ? (
        <div className="p-6 rounded-lg bg-red-950/30 border border-red-800 text-red-300">
          Error loading matches: {(error as Error).message}
        </div>
      ) : data?.matches.length === 0 ? (
        <div className="text-center py-16 bg-[#101726] border border-[#1e293b] rounded-xl space-y-3">
          <Trophy className="w-10 h-10 text-slate-600 mx-auto" />
          <h3 className="text-base font-semibold text-slate-300">
            {search || competitionFormat !== 'All' || identificationCondition !== 'All' || status !== 'All'
              ? 'No matches match the selected filters'
              : 'No matches have been created yet.'}
          </h3>
          <p className="text-sm text-slate-500 max-w-sm mx-auto">
            {search || competitionFormat !== 'All' || identificationCondition !== 'All' || status !== 'All'
              ? 'Try clearing your search query or dropdown filters.'
              : 'Create a match to configure teams, upload visual reference photos, and run video tracking.'}
          </p>
          <Link
            to="/matches/new"
            className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-[#e11d48] hover:bg-[#be123c] text-white text-xs font-semibold shadow-sm transition-colors"
          >
            <Plus className="w-4 h-4" />
            <span>Create Match</span>
          </Link>
        </div>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
          {data?.matches.map((m: Match) => (
            <div
              key={m.match_id}
              className="rounded-xl bg-[#101726] border border-[#1e293b] hover:border-slate-600/50 transition-all flex flex-col justify-between overflow-hidden shadow-lg group"
            >
              <div className="p-5 space-y-4">
                {/* Header status bar */}
                <div className="flex items-center justify-between">
                  <span className="px-2 py-0.5 rounded text-[11px] font-semibold bg-[#162032] text-slate-300 border border-[#1e293b]">
                    {m.competition_format}
                  </span>
                  <span
                    className={`inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-xs font-medium ${
                      m.status === 'completed'
                        ? 'bg-emerald-950/80 text-emerald-400 border border-emerald-800/40'
                        : m.status === 'processing'
                        ? 'bg-amber-950/80 text-amber-400 border border-amber-800/40'
                        : 'bg-slate-800 text-slate-300 border border-slate-700'
                    }`}
                  >
                    <span className={`w-1.5 h-1.5 rounded-full ${
                      m.status === 'completed' ? 'bg-emerald-400' : m.status === 'processing' ? 'bg-amber-400 animate-pulse' : 'bg-slate-400'
                    }`} />
                    {m.status.charAt(0).toUpperCase() + m.status.slice(1)}
                  </span>
                </div>

                {/* Match Title */}
                <div>
                  <Link
                    to={`/matches/${m.match_id}`}
                    className="text-base font-bold text-white group-hover:text-rose-400 transition-colors line-clamp-1"
                  >
                    {m.name}
                  </Link>
                  <div className="text-xs font-medium text-slate-400 mt-1 flex items-center gap-2">
                    <span className="text-white font-semibold">{m.team_a}</span>
                    <span className="text-slate-600">vs</span>
                    <span className="text-white font-semibold">{m.team_b}</span>
                  </div>
                </div>

                {/* Match Metadata chips */}
                <div className="space-y-1.5 text-xs text-slate-400 pt-2 border-t border-[#1e293b]">
                  <div className="flex items-center gap-2">
                    <Calendar className="w-3.5 h-3.5 text-slate-500" />
                    <span>{m.match_date}</span>
                  </div>
                  {m.venue && (
                    <div className="flex items-center gap-2">
                      <MapPin className="w-3.5 h-3.5 text-slate-500" />
                      <span className="truncate">{m.venue}</span>
                    </div>
                  )}
                  <div className="flex items-center justify-between text-[11px] pt-1">
                    <span className="text-slate-400">Kit: <strong className="text-slate-200">{m.identification_conditions}</strong></span>
                    <span className="text-slate-400">Jersey #: <strong className="text-slate-200">{m.jersey_number_visibility}</strong></span>
                  </div>
                </div>
              </div>

              {/* Action Toolbar */}
              <div className="px-5 py-3 bg-[#0d131f] border-t border-[#1e293b] flex items-center justify-between text-xs">
                <div className="flex items-center gap-3 text-slate-400">
                  <span title="Reference Photographs">
                    📸 {m.reference_images_count || 0} refs
                  </span>
                  <span>•</span>
                  <span title="Video upload status">
                    📹 {m.video_uploaded ? 'Video ready' : 'No video'}
                  </span>
                </div>
                <Link
                  to={`/matches/${m.match_id}`}
                  className="px-3 py-1.5 rounded text-xs font-semibold bg-[#162032] hover:bg-[#e11d48] text-slate-200 hover:text-white transition-colors"
                >
                  Manage Hub &rarr;
                </Link>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}
