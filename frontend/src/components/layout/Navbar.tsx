// frontend/src/components/layout/Navbar.tsx
import React, { useEffect, useState } from 'react'
import { Link, useLocation, useNavigate } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import { ChevronDown, Menu, Plus } from 'lucide-react'
import { useMatchStore } from '@/store/useMatchStore'
import { fetchMatches } from '@/services/api'
import type { Match } from '@/types'

interface NavbarProps {
  onOpenMobileNav: () => void
}

export const Navbar: React.FC<NavbarProps> = ({ onOpenMobileNav }) => {
  const { activeMatchId, setActiveMatchId, clearActiveMatch } = useMatchStore()
  const [dropdownOpen, setDropdownOpen] = useState(false)
  const location = useLocation()
  const navigate = useNavigate()

  const { data } = useQuery({
    queryKey: ['matches', 'navbar'],
    queryFn: () => fetchMatches(),
    staleTime: 10000,
  })

  const matches: Match[] = data?.matches || []

  useEffect(() => {
    if (matches.length === 0) {
      if (activeMatchId) clearActiveMatch()
      return
    }
    const stillExists = matches.some((m) => m.match_id === activeMatchId)
    if (!activeMatchId || !stillExists) {
      setActiveMatchId(matches[0].match_id)
    }
  }, [matches, activeMatchId, setActiveMatchId, clearActiveMatch])

  const currentMatch = matches.find((m) => m.match_id === activeMatchId)

  const handleSelectMatch = (newMatchId: string) => {
    setActiveMatchId(newMatchId)
    setDropdownOpen(false)
    // If currently on a /matches/:matchId/... route, switch the URL cleanly
    const matchScopedRegex = /^\/matches\/([^/]+)(\/.*)?$/
    const m = location.pathname.match(matchScopedRegex)
    if (m && m[1] !== 'new') {
      const subPath = m[2] || ''
      navigate(`/matches/${newMatchId}${subPath}`)
    }
  }

  return (
    <header className="h-16 border-b border-slate-800/90 bg-[#0A0F1A]/95 backdrop-blur px-4 sm:px-6 flex items-center justify-between gap-3 sticky top-0 z-40">
      {/* Left side: Mobile menu button + Active match switcher */}
      <div className="flex items-center gap-3 min-w-0">
        <button
          type="button"
          onClick={onOpenMobileNav}
          className="lg:hidden p-2 rounded-md bg-slate-900 border border-slate-800 text-slate-300 hover:text-white hover:bg-slate-800"
          aria-label="Open navigation menu"
        >
          <Menu className="w-4 h-4" />
        </button>

        <div className="flex items-center gap-2 min-w-0">
          <span className="hidden sm:inline text-[10px] font-bold tracking-wider text-slate-500 uppercase shrink-0">
            Active Match
          </span>
          <div className="relative">
            <button
              type="button"
              onClick={() => setDropdownOpen((o) => !o)}
              className="flex items-center gap-2 px-3 py-1.5 rounded-md bg-[#0C1320] border border-slate-700/80 hover:border-slate-600 text-xs sm:text-sm font-medium text-slate-100 transition-colors shadow-sm"
            >
              <span
                className={`w-2 h-2 rounded-full shrink-0 ${
                  currentMatch ? 'bg-rose-500' : 'bg-slate-600'
                }`}
              />
              <span className="max-w-[150px] sm:max-w-[260px] truncate">
                {currentMatch ? currentMatch.name : matches.length === 0 ? 'No matches yet' : 'Select match...'}
              </span>
              <ChevronDown className="w-4 h-4 text-slate-400 shrink-0" />
            </button>

            {dropdownOpen && (
              <>
                <div
                  className="fixed inset-0 z-40"
                  onClick={() => setDropdownOpen(false)}
                  aria-hidden="true"
                />
                <div className="absolute left-0 mt-1.5 w-80 max-w-[90vw] rounded-lg bg-[#0F1726] border border-slate-700 shadow-2xl py-1 z-50 max-h-80 overflow-y-auto">
                  <div className="px-3 py-1.5 text-[10px] font-bold text-slate-400 uppercase tracking-wider border-b border-slate-800">
                    Switch Match Workspace
                  </div>
                  {matches.length === 0 ? (
                    <div className="px-3 py-4 text-xs text-slate-400 text-center">
                      No matches have been created yet.
                    </div>
                  ) : (
                    matches.map((m) => (
                      <button
                        key={m.match_id}
                        type="button"
                        onClick={() => handleSelectMatch(m.match_id)}
                        className={`w-full text-left px-3 py-2 text-xs flex flex-col hover:bg-slate-800/80 transition-colors ${
                          m.match_id === activeMatchId
                            ? 'bg-rose-950/35 text-rose-300 font-semibold'
                            : 'text-slate-300'
                        }`}
                      >
                        <span className="truncate">{m.name}</span>
                        <span className="text-[10px] text-slate-400 mt-0.5">
                          {m.team_a} vs {m.team_b} • {m.competition_format} • {m.identification_conditions}
                        </span>
                      </button>
                    ))
                  )}
                  <div className="border-t border-slate-800 p-1.5">
                    <Link
                      to="/matches/new"
                      onClick={() => setDropdownOpen(false)}
                      className="flex items-center justify-center gap-1.5 w-full py-1.5 text-xs text-rose-400 hover:text-rose-300 font-medium rounded hover:bg-slate-800 transition-colors"
                    >
                      <Plus className="w-3.5 h-3.5" />
                      <span>Create New Match</span>
                    </Link>
                  </div>
                </div>
              </>
            )}
          </div>
        </div>

        {currentMatch && (
          <div className="hidden xl:flex items-center gap-2 text-xs border-l border-slate-800 pl-3">
            <span className="px-2 py-0.5 rounded bg-slate-900 border border-slate-800 text-slate-300 font-mono text-[11px]">
              {currentMatch.competition_format}
            </span>
            <span className="px-2 py-0.5 rounded bg-slate-900 border border-slate-800 text-slate-300 text-[11px]">
              {currentMatch.identification_conditions}
            </span>
          </div>
        )}
      </div>

      {/* Right side: Core principle pill + New Match button */}
      <div className="flex items-center gap-2.5 shrink-0">
        <div className="hidden xl:flex items-center gap-1.5 px-3 py-1 rounded-full bg-[#0C1320] border border-slate-800 text-[11px] text-slate-400">
          <span className="text-slate-200 font-medium">AI Proposes</span>
          <span className="text-slate-600">→</span>
          <span className="text-slate-200 font-medium">Evidence Supports</span>
          <span className="text-slate-600">→</span>
          <span className="text-rose-400 font-medium">Humans Verify</span>
        </div>

        <Link
          to="/matches/new"
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md bg-rose-600 hover:bg-rose-500 text-white font-semibold text-xs tracking-wide shadow-sm shadow-rose-950 transition-colors"
        >
          <Plus className="w-3.5 h-3.5" />
          <span className="hidden sm:inline">New Match</span>
        </Link>
      </div>
    </header>
  )
}
