// frontend/src/components/layout/Sidebar.tsx
import React from 'react'
import { NavLink } from 'react-router-dom'
import {
  LayoutDashboard,
  Trophy,
  Image,
  Cpu,
  Layers,
  UserCheck,
  GitBranch,
  Video,
  Info
} from 'lucide-react'

export const Sidebar: React.FC = () => {
  const navItems = [
    {
      to: '/',
      label: 'Dashboard',
      icon: LayoutDashboard,
      badge: null
    },
    {
      to: '/matches',
      label: 'Match Management',
      icon: Trophy,
      badge: null
    },
    {
      to: '/reference-library',
      label: 'Reference Images',
      icon: Image,
      badge: 'Assets'
    },
    {
      to: '/processing',
      label: 'Video & Processing',
      icon: Video,
      badge: null
    },
    {
      to: '/analysis',
      label: 'Analysis Workspace',
      icon: Layers,
      badge: 'Tracklets'
    },
    {
      to: '/review',
      label: 'Identity Review',
      icon: UserCheck,
      badge: 'Action'
    },
    {
      to: '/pipelines',
      label: 'Pipeline Registry',
      icon: GitBranch,
      badge: 'v2.4'
    }
  ]

  return (
    <aside className="w-64 border-r border-slate-800 bg-[#0B0F17] flex flex-col shrink-0 min-h-screen">
      {/* Brand Title */}
      <div className="h-16 flex items-center gap-3 px-6 border-b border-slate-800">
        <div className="w-8 h-8 rounded bg-gradient-to-br from-rose-600 to-rose-800 flex items-center justify-center font-black text-white text-base shadow-lg shadow-rose-950/40">
          S
        </div>
        <div>
          <div className="text-sm font-bold tracking-tight text-white flex items-center gap-1.5">
            SportsAlgo <span className="text-[10px] font-semibold px-1.5 py-0.2 rounded bg-rose-950 text-rose-300 border border-rose-800/60 uppercase">Vision</span>
          </div>
          <div className="text-[11px] text-slate-400 font-medium">Football Identity Platform</div>
        </div>
      </div>

      {/* Navigation Links */}
      <nav className="p-4 space-y-1.5 flex-1">
        <div className="px-3 pb-2 text-[10px] font-bold uppercase tracking-wider text-slate-400">
          Workspace Navigation
        </div>
        {navItems.map((item) => (
          <NavLink
            key={item.to}
            to={item.to}
            className={({ isActive }) =>
              `flex items-center justify-between px-3.5 py-2.5 rounded-md text-xs font-medium transition-all ${
                isActive
                  ? 'bg-slate-900 text-white border-l-2 border-rose-500 font-semibold shadow-sm'
                  : 'text-slate-400 hover:text-slate-200 hover:bg-slate-900/60'
              }`
            }
          >
            <div className="flex items-center gap-3">
              <item.icon className="w-4 h-4 text-slate-400 group-hover:text-slate-200" />
              <span>{item.label}</span>
            </div>
            {item.badge && (
              <span className={`text-[10px] px-1.5 py-0.5 rounded font-mono ${
                item.badge === 'Action'
                  ? 'bg-rose-950/80 text-rose-300 border border-rose-800/50'
                  : 'bg-slate-800 text-slate-400'
              }`}>
                {item.badge}
              </span>
            )}
          </NavLink>
        ))}
      </nav>

      {/* Backend & Environment Health Status */}
      <div className="p-4 border-t border-slate-800/80 bg-[#0d131f]/50 m-3 rounded-lg border">
        <div className="flex items-center justify-between text-xs text-slate-300 mb-1.5 font-semibold">
          <span className="flex items-center gap-1.5">
            <span className="w-2 h-2 rounded-full bg-emerald-500 animate-ping inline-block" />
            Backend Active
          </span>
          <span className="font-mono text-[10px] text-slate-400">FastAPI</span>
        </div>
        <p className="text-[11px] text-slate-400 leading-relaxed">
          Deep-EIoU + Swin6 pipeline loaded with 3072-dim BPBReID embeddings.
        </p>
      </div>
    </aside>
  )
}
