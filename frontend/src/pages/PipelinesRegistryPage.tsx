// frontend/src/pages/PipelinesRegistryPage.tsx
import React from 'react'
import { useQuery } from '@tanstack/react-query'
import {
  Cpu,
  CheckCircle2,
  Sliders,
  Layers,
  ArrowRight,
  Shield,
  Zap,
  Info,
} from 'lucide-react'
import { fetchPipelines } from '@/services/api'
import type { PipelineDefinition } from '@/types'

export const PipelinesRegistryPage: React.FC = () => {
  const { data: pipelines = [], isLoading } = useQuery<PipelineDefinition[]>({
    queryKey: ['pipelines'],
    queryFn: fetchPipelines,
  })

  return (
    <div className="space-y-8 max-w-7xl mx-auto">
      {/* Page Header */}
      <div className="space-y-1">
        <div className="flex items-center gap-2">
          <span className="px-2.5 py-0.5 rounded text-[11px] font-semibold bg-rose-950 text-rose-300 border border-rose-800/50">
            Modular Adapter Architecture
          </span>
          <span className="text-xs text-slate-400 font-mono">Backend Engine Registered</span>
        </div>
        <h1 className="text-2xl font-bold text-white tracking-tight flex items-center gap-2.5">
          <Cpu className="w-6 h-6 text-[#e11d48]" />
          <span>Computer Vision Pipeline Registry</span>
        </h1>
        <p className="text-sm text-slate-400 max-w-3xl">
          SportsAlgo supports multiple interchangeable video-processing backends. Pipelines define their own
          geometric models, appearance embedding extractors, parameter interfaces, and output schemas.
        </p>
      </div>

      {/* Grid of Pipelines */}
      {isLoading ? (
        <div className="flex items-center justify-center p-16">
          <div className="w-8 h-8 border-2 border-rose-500 border-t-transparent rounded-full animate-spin"></div>
        </div>
      ) : (
        <div className="space-y-6">
          {pipelines.map((pipe: PipelineDefinition) => (
            <div
              key={pipe.id}
              className={`rounded-xl bg-[#101726] border p-6 space-y-6 shadow-xl transition-all ${
                pipe.is_default
                  ? 'border-[#e11d48]/60 shadow-rose-950/20'
                  : 'border-[#1e293b] hover:border-slate-600'
              }`}
            >
              {/* Header */}
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
                <div className="space-y-1">
                  <div className="flex items-center gap-2.5">
                    <h3 className="text-lg font-bold text-white">{pipe.name}</h3>
                    <span className="px-2 py-0.5 rounded font-mono text-xs font-semibold bg-[#162032] text-slate-300 border border-[#1e293b]">
                      v{pipe.version}
                    </span>
                    <span className={`px-2 py-0.5 rounded text-[11px] font-semibold ${
                      pipe.status === 'Available'
                        ? 'bg-emerald-950/80 text-emerald-300 border border-emerald-800/60'
                        : pipe.status === 'Experimental'
                        ? 'bg-amber-950/80 text-amber-300 border border-amber-800/60'
                        : pipe.status === 'Running'
                        ? 'bg-blue-950/80 text-blue-300 border border-blue-800/60 animate-pulse'
                        : 'bg-slate-800 text-slate-400 border border-slate-700'
                    }`}>
                      {pipe.status || 'Available'}
                    </span>
                    {pipe.is_default && (
                      <span className="px-2.5 py-0.5 rounded text-xs font-bold bg-[#e11d48] text-white">
                        Production Default
                      </span>
                    )}
                  </div>
                  <p className="text-sm text-slate-300 leading-relaxed max-w-4xl">{pipe.description}</p>
                </div>

                <div className="shrink-0 text-right">
                  {pipe.verified ? (
                    <span className="text-xs text-emerald-400 font-medium flex items-center gap-1.5 sm:justify-end">
                      <CheckCircle2 className="w-4 h-4" />
                      <span>Verified Engine</span>
                    </span>
                  ) : (
                    <span className="text-xs text-amber-400 font-medium flex items-center gap-1.5 sm:justify-end">
                      <Info className="w-4 h-4" />
                      <span>Unverified / Experimental</span>
                    </span>
                  )}
                  <span className="text-[11px] text-slate-500 font-mono">Engine: Python 3.11</span>
                </div>
              </div>

              {/* Supported Match Conditions & Recommended Context */}
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs">
                <div className="p-4 rounded-lg bg-[#162032] border border-[#1e293b] space-y-2">
                  <span className="font-semibold text-slate-300 block uppercase tracking-wider text-[11px]">
                    Supported Visual Conditions:
                  </span>
                  <div className="flex flex-wrap gap-1.5">
                    {pipe.supported_conditions.map((cond, i) => (
                      <span
                        key={i}
                        className="px-2 py-1 rounded bg-[#101726] text-slate-300 border border-[#1e293b]"
                      >
                        {cond}
                      </span>
                    ))}
                  </div>
                </div>

                <div className="p-4 rounded-lg bg-[#162032] border border-[#1e293b] space-y-1.5">
                  <span className="font-semibold text-slate-300 block uppercase tracking-wider text-[11px]">
                    Recommended Match Context:
                  </span>
                  <p className="text-slate-300 text-xs leading-relaxed">{pipe.recommended_for}</p>
                </div>
              </div>

              {/* Parameters & Output Capabilities Grid */}
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs pt-2">
                {/* Parameters */}
                <div className="space-y-2">
                  <span className="font-semibold text-slate-300 block uppercase tracking-wider text-[11px] flex items-center gap-1.5">
                    <Sliders className="w-3.5 h-3.5 text-rose-400" />
                    <span>Configurable Runtime Parameters:</span>
                  </span>
                  <div className="space-y-1.5">
                    {pipe.parameters.map((param) => (
                      <div
                        key={param.key}
                        className="flex items-center justify-between p-2.5 rounded bg-[#162032] border border-[#1e293b]"
                      >
                        <span className="text-slate-300 font-medium">{param.name}</span>
                        <span className="font-mono text-slate-400 text-[11px]">
                          default: <strong className="text-white">{String(param.default)}</strong>
                        </span>
                      </div>
                    ))}
                  </div>
                </div>

                {/* Outputs & Capabilities */}
                <div className="space-y-2">
                  <span className="font-semibold text-slate-300 block uppercase tracking-wider text-[11px] flex items-center gap-1.5">
                    <Shield className="w-3.5 h-3.5 text-emerald-400" />
                    <span>Emitted Analysis Capabilities:</span>
                  </span>
                  <div className="space-y-1.5">
                    {pipe.output_capabilities.map((cap, i) => (
                      <div
                        key={i}
                        className="flex items-center gap-2 p-2.5 rounded bg-[#162032] border border-[#1e293b] text-slate-300"
                      >
                        <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
                        <span>{cap}</span>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}
