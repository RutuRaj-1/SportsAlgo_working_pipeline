// frontend/src/components/layout/Navbar.tsx
import React, { useEffect, useState } from 'react'
import { Link, useLocation } from 'react-router-dom'
import { Activity, Bell, ChevronDown, Plus, ShieldCheck, Video } from 'lucide-react'
import { useMatchStore } from '../../store/useMatchStore'
import { api } from '../../services/api'
import type { Match } from '../../types'

export const Navbar: React.FC = () => {
  const { activeMatchId, setActiveMatchId } = useMatchStore()
  const [matches, setMatches] = useState<Match[]>([])
  const [dropdownOpen, setDropdownOpen] = useState(false)
  const location = useLocation()

  useEffect(() => {
    api.getMatches().then((res: Match[]) => {
      setMatches(res)
      if (!activeMatchId && res.length > 0) {
        setActiveMatchId(res[0].match_id)
      }
    }).catch((err: any) => {
      console.warn('Navbar fetch matches error:', err)
    })
  }, [])

  const currentMatch = matches.find((m) => m.match_id === activeMatchId)

  return (
    <header className="h-16 border-b border-slate-800 bg-[#0B0F17]/95 backdrop-blur px-6 flex items-center justify-between sticky top-0 z-40">
      {/* Left side: Context and Match Switcher */}
      <div className="flex items-center gap-6">
        <div className="flex items-center gap-2">
          <span className="text-xs font-semibold tracking-wider text-slate-500 uppercase">Active Match</span>
          <div className="relative">
            <button
              onClick={() => setDropdownOpen(!dropdownOpen)}
              className="flex items-center gap-2 px-3 py-1.5 rounded bg-slate-900 border border-slate-700/70 hover:border-slate-600 text-sm font-medium text-slate-200 transition-colors shadow-sm"
            >
              <div className={`w-2 h-2 rounded-full ${currentMatch ? 'bg-rose-500 animate-pulse' : 'bg-slate-600'}`} />
              <span className="max-w-[260px] truncate">
                {currentMatch ? currentMatch.name : 'Select or Create Match...'}
              </span>
              <ChevronDown className="w-4 h-4 text-slate-400 ml-1" />
            </button>

            {dropdownOpen && (
              <div
                className="absolute left-0 mt-1 w-80 rounded-md bg-[#111827] border border-slate-700 shadow-xl py-1 z-50 max-h-72 overflow-y-auto"
                onMouseLeave={() => setDropdownOpen(false)}
              >
                <div className="px-3 py-1.5 text-[11px] font-semibold text-slate-400 uppercase tracking-wider border-b border-slate-800">
                  Switch Analyzed Match
                </div>
                {matches.map((m) => (
                  <button
                    key={m.match_id}
                    onClick={() => {
                      setActiveMatchId(m.match_id)
                      setDropdownOpen(false)
                    }}
                    className={`w-full text-left px-3 py-2 text-xs flex flex-col hover:bg-slate-800/80 transition-colors ${
                      m.match_id === activeMatchId ? 'bg-rose-950/30 text-rose-300 font-semibold' : 'text-slate-300'
                    }`}
                  >
                    <span className="truncate">{m.name}</span>
                    <span className="text-[10px] text-slate-400 mt-0.5">
                      {m.team_a} vs {m.team_b} • {m.competition_format}
                    </span>
                  </button>
                ))}
                <div className="border-t border-slate-800 p-1.5">
                  <Link
                    to="/matches/new"
                    onClick={() => setDropdownOpen(false)}
                    className="flex items-center justify-center gap-1.5 w-full py-1.5 text-xs text-rose-400 hover:text-rose-300 font-medium rounded hover:bg-slate-800 transition-colors"
                  >
                    <Plus className="w-3.5 h-3.5" /> Create New Match
                  </Link>
                </div>
              </div>
            )}
          </div>
        </div>

        {currentMatch && (
          <div className="hidden lg:flex items-center gap-3 text-xs text-slate-400 border-l border-slate-800 pl-4">
            <span className="px-2 py-0.5 rounded bg-slate-800/80 text-slate-300 font-mono text-[11px]">
              {currentMatch.competition_format}
            </span>
            <span className="px-2 py-0.5 rounded bg-slate-800/80 text-slate-300 text-[11px]">
              {currentMatch.identification_conditions}
            </span>
            {currentMatch.status === 'completed' && (
              <span className="flex items-center gap-1 text-emerald-400 font-medium text-[11px]">
                <ShieldCheck className="w-3.5 h-3.5" /> Pipeline Verified
              </span>
            )}
          </div>
        )}
      </div>

      {/* Right side: Actions, Pipeline status, and Quick Create */}
      <div className="flex items-center gap-3">
        {/* Core Principle Badge */}
        <div className="hidden md:flex items-center gap-1.5 px-3 py-1 rounded-full bg-slate-900 border border-slate-800 text-[11px] text-slate-400">
          <span className="text-slate-200 font-medium">AI Proposes</span>
          <span className="text-slate-600">→</span>
          <span className="text-slate-200 font-medium">Evidence Supports</span>
          <span className="text-slate-600">→</span>
          <span className="text-rose-400 font-medium">Humans Verify</span>
        </div>

        <Link
          to="/matches/new"
          className="flex items-center gap-1.5 px-3.5 py-1.5 rounded bg-rose-600 hover:bg-rose-500 text-white font-medium text-xs tracking-wide shadow-sm shadow-rose-950 transition-colors"
        >
          <Plus className="w-3.5 h-3.5" />
          <span>New Match</span>
        </Link>
      </div>
    </header>
  )
}
