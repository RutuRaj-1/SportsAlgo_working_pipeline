// frontend/src/pages/MatchesListPage.tsx
import React, { useState } from 'react'
import { Link } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import {
  Trophy,
  Plus,
  Search,
  Calendar,
  MapPin,
  Filter,
  Images,
  Video,
  RotateCcw,
} from 'lucide-react'
import { fetchMatches } from '@/services/api'
import { useMatchStore } from '@/store/useMatchStore'
import { StatusBadge } from '@/components/ui/StatusBadge'
import type { Match } from '@/types'

export const MatchesListPage: React.FC = () => {
  const { setActiveMatchId } = useMatchStore()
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
        status,
        search,
      }),
  })

  const hasFilters =
    Boolean(search.trim()) ||
    competitionFormat !== 'All' ||
    identificationCondition !== 'All' ||
    status !== 'All'

  const clearFilters = () => {
    setSearch('')
    setCompetitionFormat('All')
    setIdentificationCondition('All')
    setStatus('All')
  }

  return (
    <div className="space-y-6 max-w-7xl mx-auto">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 pb-4 border-b border-slate-800/90">
        <div>
          <h1 className="text-2xl font-bold text-white tracking-tight flex items-center gap-2.5">
            <Trophy className="w-6 h-6 text-rose-500" />
            <span>Match Catalogue</span>
          </h1>
          <p className="text-xs text-slate-400 mt-1">
            Manage matches, independent competition formats, kit visibility conditions, and attached media assets.
          </p>
        </div>
        <Link
          to="/matches/new"
          className="inline-flex items-center gap-2 px-4 py-2 rounded-md bg-rose-600 hover:bg-rose-500 text-white text-xs font-semibold tracking-wide transition-colors shadow-sm shadow-rose-950"
        >
          <Plus className="w-4 h-4" />
          <span>Create New Match</span>
        </Link>
      </div>

      {/* Filters Toolbar */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3 bg-[#0C1320] border border-slate-800/90 p-4 rounded-xl">
        <div className="relative lg:col-span-2">
          <Search className="w-4 h-4 text-slate-400 absolute left-3 top-2.5" />
          <input
            type="text"
            placeholder="Search by match name or team..."
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            className="w-full bg-[#080D16] border border-slate-700/80 rounded-md pl-9 pr-3 py-2 text-xs text-white placeholder-slate-500 focus:outline-none focus:border-rose-500"
          />
        </div>

        <div className="flex items-center gap-2">
          <Filter className="w-3.5 h-3.5 text-slate-500 shrink-0" />
          <select
            aria-label="Filter by Competition Format"
            value={competitionFormat}
            onChange={(e) => setCompetitionFormat(e.target.value)}
            className="w-full bg-[#080D16] border border-slate-700/80 rounded-md px-3 py-2 text-xs text-slate-200 focus:outline-none focus:border-rose-500"
          >
            <option value="All">Format: All</option>
            <option value="League">League</option>
            <option value="Tournament">Tournament</option>
            <option value="Friendly">Friendly</option>
            <option value="Training">Training</option>
            <option value="Casual">Casual</option>
          </select>
        </div>

        <div>
          <select
            aria-label="Filter by Player Identification Conditions"
            value={identificationCondition}
            onChange={(e) => setIdentificationCondition(e.target.value)}
            className="w-full bg-[#080D16] border border-slate-700/80 rounded-md px-3 py-2 text-xs text-slate-200 focus:outline-none focus:border-rose-500"
          >
            <option value="All">Kit Conditions: All</option>
            <option value="Standard Jerseys">Standard Jerseys</option>
            <option value="Training Bibs">Training Bibs</option>
            <option value="Mixed Equipment">Mixed Equipment</option>
            <option value="No Standard Kit">No Standard Kit</option>
            <option value="Unknown">Unknown</option>
          </select>
        </div>

        <div className="flex items-center gap-2">
          <select
            aria-label="Filter by Status"
            value={status}
            onChange={(e) => setStatus(e.target.value)}
            className="w-full bg-[#080D16] border border-slate-700/80 rounded-md px-3 py-2 text-xs text-slate-200 focus:outline-none focus:border-rose-500"
          >
            <option value="All">Status: All</option>
            <option value="created">Created</option>
            <option value="ready">Video Ready</option>
            <option value="queued">Queued</option>
            <option value="processing">Processing</option>
            <option value="completed">Completed</option>
            <option value="failed">Failed</option>
          </select>
          {hasFilters && (
            <button
              type="button"
              onClick={clearFilters}
              title="Reset filters"
              className="p-2 rounded-md bg-slate-800 hover:bg-slate-700 text-slate-300 hover:text-white shrink-0"
            >
              <RotateCcw className="w-3.5 h-3.5" />
            </button>
          )}
        </div>
      </div>

      {/* Matches Grid */}
      {isLoading ? (
        <div className="flex items-center justify-center p-16">
          <div className="w-8 h-8 border-2 border-rose-500 border-t-transparent rounded-full animate-spin" />
        </div>
      ) : error ? (
        <div className="p-6 rounded-xl bg-red-950/30 border border-red-800/70 text-red-200 space-y-3">
          <div className="font-semibold text-sm">Failed to load matches</div>
          <p className="text-xs text-red-300">{(error as Error).message}</p>
          <button
            type="button"
            onClick={() => refetch()}
            className="px-3.5 py-1.5 rounded-md bg-red-900/60 hover:bg-red-900 text-xs font-medium text-white"
          >
            Retry
          </button>
        </div>
      ) : !data || data.matches.length === 0 ? (
        <div className="text-center py-16 bg-[#0C1320] border border-slate-800 rounded-xl space-y-3">
          <Trophy className="w-10 h-10 text-slate-600 mx-auto" />
          <h3 className="text-base font-semibold text-slate-200">
            {hasFilters ? 'No matches match the selected filters.' : 'No matches have been created yet.'}
          </h3>
          <p className="text-xs text-slate-400 max-w-md mx-auto">
            {hasFilters
              ? 'Clear the search query or filter dropdowns to inspect all recorded matches.'
              : 'Create a match to define teams, competition format, visual kit conditions, and upload footage.'}
          </p>
          <div className="pt-2 flex items-center justify-center gap-3">
            {hasFilters && (
              <button
                type="button"
                onClick={clearFilters}
                className="px-4 py-2 rounded-md bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-semibold"
              >
                Clear Filters
              </button>
            )}
            <Link
              to="/matches/new"
              className="inline-flex items-center gap-1.5 px-4 py-2 rounded-md bg-rose-600 hover:bg-rose-500 text-white text-xs font-semibold transition-colors"
            >
              <Plus className="w-4 h-4" />
              <span>Create Match</span>
            </Link>
          </div>
        </div>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-5">
          {data.matches.map((m: Match) => (
            <div
              key={m.match_id}
              className="rounded-xl bg-[#0C1320] border border-slate-800/90 hover:border-slate-600/80 transition-all flex flex-col justify-between overflow-hidden shadow-lg group"
            >
              <div className="p-5 space-y-4">
                <div className="flex items-center justify-between gap-2">
                  <span className="px-2 py-0.5 rounded text-[11px] font-mono font-semibold bg-[#131D31] text-slate-300 border border-slate-700/80">
                    {m.competition_format}
                  </span>
                  <StatusBadge status={m.status} />
                </div>

                <div>
                  <Link
                    to={`/matches/${m.match_id}`}
                    onClick={() => setActiveMatchId(m.match_id)}
                    className="text-base font-bold text-white group-hover:text-rose-400 transition-colors line-clamp-1"
                  >
                    {m.name}
                  </Link>
                  <div className="text-xs font-medium text-slate-400 mt-1 flex items-center gap-2">
                    <span className="text-slate-100 font-semibold">{m.team_a}</span>
                    <span className="text-slate-600">vs</span>
                    <span className="text-slate-100 font-semibold">{m.team_b}</span>
                  </div>
                </div>

                <div className="space-y-1.5 text-xs text-slate-400 pt-3 border-t border-slate-800/80">
                  <div className="flex items-center gap-2">
                    <Calendar className="w-3.5 h-3.5 text-slate-500" />
                    <span className="font-mono">{m.match_date}</span>
                  </div>
                  {m.venue && (
                    <div className="flex items-center gap-2">
                      <MapPin className="w-3.5 h-3.5 text-slate-500" />
                      <span className="truncate">{m.venue}</span>
                    </div>
                  )}
                  <div className="grid grid-cols-2 gap-2 text-[11px] pt-1">
                    <div>
                      <span className="text-slate-500 block text-[10px] uppercase">Kit Conditions</span>
                      <span className="text-slate-200 font-medium">{m.identification_conditions}</span>
                    </div>
                    <div>
                      <span className="text-slate-500 block text-[10px] uppercase">Jersey Numbers</span>
                      <span className="text-slate-200 font-medium">{m.jersey_number_visibility}</span>
                    </div>
                  </div>
                </div>
              </div>

              <div className="px-5 py-3 bg-[#080D16] border-t border-slate-800/90 flex items-center justify-between text-xs">
                <div className="flex items-center gap-3 text-slate-400 font-mono text-[11px]">
                  <span className="inline-flex items-center gap-1" title="Reference images uploaded">
                    <Images className="w-3.5 h-3.5 text-sky-400" />
                    {m.reference_images_count ?? 0}
                  </span>
                  <span className="inline-flex items-center gap-1" title="Video attachment status">
                    <Video className={`w-3.5 h-3.5 ${m.video_uploaded ? 'text-emerald-400' : 'text-slate-600'}`} />
                    {m.video_uploaded ? 'Video Ready' : 'No Video'}
                  </span>
                </div>
                <Link
                  to={`/matches/${m.match_id}`}
                  onClick={() => setActiveMatchId(m.match_id)}
                  className="px-3 py-1.5 rounded-md text-xs font-semibold bg-[#131D31] hover:bg-rose-600 text-slate-200 hover:text-white transition-colors"
                >
                  Open Match &rarr;
                </Link>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}
