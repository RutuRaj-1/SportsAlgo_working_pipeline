// frontend/src/components/layout/Sidebar.tsx
import React, { useEffect } from 'react'
import { NavLink, useLocation } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import {
  LayoutDashboard,
  Trophy,
  PlusSquare,
  Image as ImageIcon,
  Layers,
  UserCheck,
  Users,
  GitBranch,
  Video,
  ScanSearch,
  X,
} from 'lucide-react'
import { fetchHealth, fetchSystemCapabilities } from '@/services/api'
import { useMatchStore } from '@/store/useMatchStore'

interface SidebarProps {
  mobileOpen: boolean
  onClose: () => void
}

export const Sidebar: React.FC<SidebarProps> = ({ mobileOpen, onClose }) => {
  const location = useLocation()
  const activeMatchId = useMatchStore((s) => s.activeMatchId)

  const { data: health, isError: healthError } = useQuery({
    queryKey: ['system-health'],
    queryFn: fetchHealth,
    refetchInterval: 30000,
    retry: 0,
  })

  const { data: caps } = useQuery({
    queryKey: ['system-capabilities'],
    queryFn: fetchSystemCapabilities,
    staleTime: 30000,
    retry: 0,
  })

  useEffect(() => {
    onClose()
  }, [location.pathname])

  useEffect(() => {
    if (!mobileOpen) return
    const handleEsc = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', handleEsc)
    return () => window.removeEventListener('keydown', handleEsc)
  }, [mobileOpen, onClose])

  const matchPrefix = activeMatchId ? `/matches/${activeMatchId}` : null

  const globalNav = [
    { to: '/', label: 'Overview', icon: LayoutDashboard, end: true },
    { to: '/matches', label: 'Matches', icon: Trophy, end: true },
    { to: '/matches/new', label: 'Create Match', icon: PlusSquare, end: true },
    { to: '/pipelines', label: 'Pipelines', icon: GitBranch, end: true },
  ]

  const matchNav = [
    {
      to: matchPrefix ? `${matchPrefix}/reference-library` : '/reference-library',
      label: 'Reference Library',
      icon: ImageIcon,
    },
    {
      to: matchPrefix ? `${matchPrefix}/input-analysis` : '/input-analysis',
      label: 'Input Intelligence',
      icon: ScanSearch,
    },
    {
      to: matchPrefix ? `${matchPrefix}/processing` : '/processing',
      label: 'Processing',
      icon: Video,
    },
    {
      to: matchPrefix ? `${matchPrefix}/analysis` : '/analysis',
      label: 'Analysis',
      icon: Layers,
    },
    {
      to: matchPrefix ? `${matchPrefix}/roster` : '/roster',
      label: 'Team Roster',
      icon: Users,
    },
    {
      to: matchPrefix ? `${matchPrefix}/review` : '/review',
      label: 'Human Review',
      icon: UserCheck,
    },
  ]

  const navContent = (
    <div className="flex flex-col h-full bg-[#0A0F1A] border-r border-slate-800/90">
      {/* Brand */}
      <div className="h-16 flex items-center justify-between px-5 border-b border-slate-800/90 shrink-0">
        <div className="flex items-center gap-3">
          <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-rose-600 to-rose-800 flex items-center justify-center font-black text-white text-sm shadow-lg shadow-rose-950/50">
            SA
          </div>
          <div>
            <div className="text-sm font-bold tracking-tight text-white flex items-center gap-1.5">
              SportsAlgo
              <span className="text-[9px] font-mono font-semibold px-1.5 py-0.5 rounded bg-rose-950/90 text-rose-300 border border-rose-800/60 uppercase">
                Vision
              </span>
            </div>
            <div className="text-[11px] text-slate-400">Match Intelligence Ops</div>
          </div>
        </div>
        <button
          type="button"
          onClick={onClose}
          className="lg:hidden p-1.5 rounded-md text-slate-400 hover:text-white hover:bg-slate-800"
          aria-label="Close navigation menu"
        >
          <X className="w-4 h-4" />
        </button>
      </div>

      {/* Navigation Links */}
      <nav className="p-3.5 space-y-5 flex-1 overflow-y-auto">
        <div className="space-y-1">
          <div className="px-3 pb-1 text-[10px] font-bold uppercase tracking-wider text-slate-500">
            Platform Operations
          </div>
          {globalNav.map((item) => (
            <NavLink
              key={item.to}
              to={item.to}
              end={item.end}
              className={({ isActive }) =>
                `flex items-center gap-3 px-3 py-2 rounded-md text-xs font-medium transition-colors ${
                  isActive
                    ? 'bg-[#131D31] text-white border-l-2 border-rose-500 font-semibold shadow-sm'
                    : 'text-slate-400 hover:text-slate-100 hover:bg-slate-900/70'
                }`
              }
            >
              <item.icon className="w-4 h-4 shrink-0" />
              <span>{item.label}</span>
            </NavLink>
          ))}
        </div>

        <div className="space-y-1">
          <div className="px-3 pb-1 flex items-center justify-between text-[10px] font-bold uppercase tracking-wider text-slate-500">
            <span>Match Workflow</span>
            {activeMatchId && (
              <span className="font-mono text-[9px] text-rose-400 truncate max-w-[90px]">
                {activeMatchId}
              </span>
            )}
          </div>
          {matchNav.map((item) => (
            <NavLink
              key={item.label}
              to={item.to}
              className={({ isActive }) =>
                `flex items-center gap-3 px-3 py-2 rounded-md text-xs font-medium transition-colors ${
                  isActive
                    ? 'bg-[#131D31] text-white border-l-2 border-rose-500 font-semibold shadow-sm'
                    : 'text-slate-400 hover:text-slate-100 hover:bg-slate-900/70'
                }`
              }
            >
              <item.icon className="w-4 h-4 shrink-0" />
              <span>{item.label}</span>
            </NavLink>
          ))}
        </div>
      </nav>

      {/* Honest Runtime & Hardware Status */}
      <div className="p-3.5 border-t border-slate-800/80 bg-[#0C1320] m-3 rounded-lg border space-y-2 text-[11px]">
        <div className="flex items-center justify-between font-semibold">
          <span className="flex items-center gap-1.5 text-slate-200">
            <span
              className={`w-2 h-2 rounded-full ${
                healthError
                  ? 'bg-red-500'
                  : health?.status === 'healthy'
                  ? 'bg-emerald-500'
                  : 'bg-amber-500'
              }`}
            />
            {healthError ? 'API Unreachable' : 'FastAPI Connected'}
          </span>
          <span className="font-mono text-[10px] text-slate-400">Local FS</span>
        </div>

        <div className="space-y-1 text-[10px] text-slate-400 font-mono">
          <div className="flex justify-between">
            <span>Hardware:</span>
            <span className="text-slate-300 truncate max-w-[125px]">
              {caps?.hardware
                ? caps.hardware.cuda_available
                  ? `GPU (${caps.hardware.vram_total_gb} GB)`
                  : 'CPU Only'
                : 'Checking...'}
            </span>
          </div>
          <div className="flex justify-between">
            <span>CV Runner:</span>
            <span className="text-amber-400">
              {caps?.execution_status?.api_job_execution_connected ? 'Active' : 'Metadata Queue Only'}
            </span>
          </div>
        </div>
      </div>
    </div>
  )

  return (
    <>
      {/* Desktop persistent sidebar */}
      <aside className="hidden lg:flex lg:w-64 lg:shrink-0 lg:flex-col lg:sticky lg:top-0 lg:h-screen">
        {navContent}
      </aside>

      {/* Mobile & tablet slide-over drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 lg:hidden flex">
          <div
            className="fixed inset-0 bg-slate-950/80 backdrop-blur-xs"
            onClick={onClose}
            aria-hidden="true"
          />
          <aside className="relative w-72 max-w-[85vw] h-full z-10 shadow-2xl">
            {navContent}
          </aside>
        </div>
      )}
    </>
  )
}
