// frontend/src/pages/MatchCreatePage.tsx
import React, { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { useForm } from 'react-hook-form'
import { zodResolver } from '@hookform/resolvers/zod'
import { useQueryClient } from '@tanstack/react-query'
import * as z from 'zod'
import { Trophy, Check, AlertCircle, ArrowLeft, Info } from 'lucide-react'
import { createMatch } from '@/services/api'
import { useMatchStore } from '@/store/useMatchStore'

const matchSchema = z.object({
  name: z.string().trim().min(2, 'Match name must be at least 2 characters'),
  match_date: z.string().min(1, 'Match date is required'),
  venue: z.string().optional(),
  team_a: z.string().trim().min(1, 'Team A name is required'),
  team_b: z.string().trim().min(1, 'Team B name is required'),
  competition_format: z.enum(['Casual', 'Friendly', 'Training', 'League', 'Tournament']),
  identification_conditions: z.enum([
    'Standard Jerseys',
    'Training Bibs',
    'Mixed Equipment',
    'No Standard Kit',
    'Unknown',
  ]),
  jersey_number_visibility: z.enum(['Visible', 'Partially Visible', 'Not Visible']),
  roster_available: z.boolean().default(false),
  reference_images_available: z.boolean().default(false),
})

type MatchFormValues = z.infer<typeof matchSchema>

export const MatchCreatePage: React.FC = () => {
  const navigate = useNavigate()
  const queryClient = useQueryClient()
  const { setActiveMatchId } = useMatchStore()
  const [defaultDate] = useState(() => new Date().toISOString().split('T')[0])
  const [submitting, setSubmitting] = useState(false)
  const [serverError, setServerError] = useState<string | null>(null)

  const {
    register,
    handleSubmit,
    formState: { errors },
  } = useForm<MatchFormValues>({
    resolver: zodResolver(matchSchema as any),
    defaultValues: {
      name: '',
      match_date: defaultDate,
      venue: '',
      team_a: '',
      team_b: '',
      competition_format: 'League',
      identification_conditions: 'Standard Jerseys',
      jersey_number_visibility: 'Visible',
      roster_available: false,
      reference_images_available: false,
    },
  })

  const onSubmit = async (values: MatchFormValues) => {
    setSubmitting(true)
    setServerError(null)
    try {
      const res = await createMatch(values)
      if (res.ok) {
        setActiveMatchId(res.match_id)
        queryClient.invalidateQueries({ queryKey: ['matches'] })
        queryClient.invalidateQueries({ queryKey: ['dashboard-stats'] })
        navigate(`/matches/${res.match_id}`)
      }
    } catch (err: any) {
      setServerError(err.message || 'Failed to create match')
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <div className="max-w-4xl mx-auto space-y-6">
      {/* Header */}
      <div className="flex items-center gap-4 pb-2 border-b border-slate-800/90">
        <button
          type="button"
          onClick={() => navigate('/matches')}
          className="p-2 rounded-lg bg-[#0C1320] border border-slate-800 hover:bg-slate-800 text-slate-300 hover:text-white transition-colors"
          aria-label="Back to matches"
        >
          <ArrowLeft className="w-5 h-5" />
        </button>
        <div>
          <div className="text-[10px] font-bold uppercase tracking-wider text-rose-400">
            Level 1 — Operator Setup
          </div>
          <h1 className="text-2xl font-bold text-white tracking-tight flex items-center gap-2">
            <Trophy className="w-6 h-6 text-rose-500" />
            <span>Create Match Record</span>
          </h1>
          <p className="text-xs text-slate-400 mt-0.5">
            Register teams, competition format, and visual kit conditions. References and roster flags are optional.
          </p>
        </div>
      </div>

      {/* Partial submission notice */}
      <div className="p-4 rounded-xl bg-sky-950/20 border border-sky-900/50 text-xs text-slate-300 flex items-start gap-3">
        <Info className="w-4 h-4 text-sky-400 shrink-0 mt-0.5" />
        <div className="space-y-1">
          <div className="font-semibold text-sky-200">Partial information supported</div>
          <p className="text-slate-400 leading-relaxed">
            You do not need reference photos, a team roster, or visible jersey numbers to create a match or upload footage. Notice that competition format and identification conditions are stored independently in the backend (current CV execution does not yet auto-adjust parameters from these metadata fields).
          </p>
        </div>
      </div>

      {serverError && (
        <div className="p-4 rounded-xl bg-red-950/40 border border-red-800 text-red-200 text-xs flex items-center gap-2.5">
          <AlertCircle className="w-4 h-4 text-red-400 shrink-0" />
          <span>{serverError}</span>
        </div>
      )}

      <form
        onSubmit={handleSubmit(onSubmit)}
        className="rounded-xl bg-[#0C1320] border border-slate-800/90 p-6 space-y-7 shadow-xl"
      >
        {/* 1. Match Information */}
        <div className="space-y-4">
          <h2 className="text-xs font-bold text-rose-400 uppercase tracking-wider">
            1. Match Overview
          </h2>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
            <div className="md:col-span-2 space-y-1.5">
              <label className="text-xs font-semibold text-slate-300">
                Match Name <span className="text-rose-500">*</span>
              </label>
              <input
                type="text"
                placeholder="e.g. Weekend Training Scrimmage — Field 2"
                {...register('name')}
                className="w-full bg-[#080D16] border border-slate-700/80 rounded-lg px-3.5 py-2.5 text-sm text-white placeholder-slate-500 focus:outline-none focus:border-rose-500"
              />
              {errors.name && <p className="text-xs text-rose-400">{errors.name.message}</p>}
            </div>

            <div className="space-y-1.5">
              <label className="text-xs font-semibold text-slate-300">
                Match Date <span className="text-rose-500">*</span>
              </label>
              <input
                type="date"
                {...register('match_date')}
                className="w-full bg-[#080D16] border border-slate-700/80 rounded-lg px-3.5 py-2.5 text-sm text-white focus:outline-none focus:border-rose-500"
              />
              {errors.match_date && <p className="text-xs text-rose-400">{errors.match_date.message}</p>}
            </div>

            <div className="space-y-1.5">
              <label className="text-xs font-semibold text-slate-300">Venue (Optional)</label>
              <input
                type="text"
                placeholder="e.g. City Pitch 3"
                {...register('venue')}
                className="w-full bg-[#080D16] border border-slate-700/80 rounded-lg px-3.5 py-2.5 text-sm text-white placeholder-slate-500 focus:outline-none focus:border-rose-500"
              />
            </div>

            <div className="space-y-1.5">
              <label className="text-xs font-semibold text-slate-300">
                Team A <span className="text-rose-500">*</span>
              </label>
              <input
                type="text"
                placeholder="e.g. Home Squad / Yellow Bibs"
                {...register('team_a')}
                className="w-full bg-[#080D16] border border-slate-700/80 rounded-lg px-3.5 py-2.5 text-sm text-white placeholder-slate-500 focus:outline-none focus:border-rose-500"
              />
              {errors.team_a && <p className="text-xs text-rose-400">{errors.team_a.message}</p>}
            </div>

            <div className="space-y-1.5">
              <label className="text-xs font-semibold text-slate-300">
                Team B <span className="text-rose-500">*</span>
              </label>
              <input
                type="text"
                placeholder="e.g. Visiting Squad / Blue Bibs"
                {...register('team_b')}
                className="w-full bg-[#080D16] border border-slate-700/80 rounded-lg px-3.5 py-2.5 text-sm text-white placeholder-slate-500 focus:outline-none focus:border-rose-500"
              />
              {errors.team_b && <p className="text-xs text-rose-400">{errors.team_b.message}</p>}
            </div>
          </div>
        </div>

        {/* 2. Independent Format & Identification Conditions */}
        <div className="space-y-4 pt-5 border-t border-slate-800/80">
          <h2 className="text-xs font-bold text-rose-400 uppercase tracking-wider">
            2. Independent Match Classification &amp; Visual Conditions
          </h2>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
            <div className="space-y-1.5">
              <label className="text-xs font-semibold text-slate-300">
                Competition Format <span className="text-rose-500">*</span>
              </label>
              <select
                {...register('competition_format')}
                className="w-full bg-[#080D16] border border-slate-700/80 rounded-lg px-3.5 py-2.5 text-sm text-white focus:outline-none focus:border-rose-500"
              >
                <option value="Casual">Casual</option>
                <option value="Friendly">Friendly</option>
                <option value="Training">Training</option>
                <option value="League">League</option>
                <option value="Tournament">Tournament</option>
              </select>
              <p className="text-[11px] text-slate-500">Match context and competition tier (independent from kit).</p>
            </div>

            <div className="space-y-1.5">
              <label className="text-xs font-semibold text-slate-300">
                Player-Identification Conditions <span className="text-rose-500">*</span>
              </label>
              <select
                {...register('identification_conditions')}
                className="w-full bg-[#080D16] border border-slate-700/80 rounded-lg px-3.5 py-2.5 text-sm text-white focus:outline-none focus:border-rose-500"
              >
                <option value="Standard Jerseys">Standard Jerseys</option>
                <option value="Training Bibs">Training Bibs</option>
                <option value="Mixed Equipment">Mixed Equipment</option>
                <option value="No Standard Kit">No Standard Kit</option>
                <option value="Unknown">Unknown</option>
              </select>
              <p className="text-[11px] text-slate-500">Visual appearance condition (stored independently from format).</p>
            </div>

            <div className="space-y-1.5">
              <label className="text-xs font-semibold text-slate-300">Jersey-Number Visibility</label>
              <select
                {...register('jersey_number_visibility')}
                className="w-full bg-[#080D16] border border-slate-700/80 rounded-lg px-3.5 py-2.5 text-sm text-white focus:outline-none focus:border-rose-500"
              >
                <option value="Visible">Visible</option>
                <option value="Partially Visible">Partially Visible</option>
                <option value="Not Visible">Not Visible</option>
              </select>
            </div>
          </div>
        </div>

        {/* 3. Optional Supporting Information */}
        <div className="space-y-4 pt-5 border-t border-slate-800/80">
          <h2 className="text-xs font-bold text-rose-400 uppercase tracking-wider">
            3. Optional Roster &amp; Reference Declarations
          </h2>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            <label className="flex items-start gap-3 p-3.5 rounded-lg bg-[#080D16] border border-slate-800 cursor-pointer hover:border-slate-700 transition-colors">
              <input
                type="checkbox"
                {...register('roster_available')}
                className="mt-0.5 rounded border-slate-700 text-rose-600 focus:ring-rose-500 w-4 h-4 bg-[#070B12]"
              />
              <div className="text-xs space-y-0.5">
                <span className="font-semibold text-white block">Roster Available (Optional)</span>
                <span className="text-slate-400 block">
                  Indicates player list exists externally. Dedicated roster CRUD is planned for later prompts.
                </span>
              </div>
            </label>

            <label className="flex items-start gap-3 p-3.5 rounded-lg bg-[#080D16] border border-slate-800 cursor-pointer hover:border-slate-700 transition-colors">
              <input
                type="checkbox"
                {...register('reference_images_available')}
                className="mt-0.5 rounded border-slate-700 text-rose-600 focus:ring-rose-500 w-4 h-4 bg-[#070B12]"
              />
              <div className="text-xs space-y-0.5">
                <span className="font-semibold text-white block">Reference Images Available (Optional)</span>
                <span className="text-slate-400 block">
                  You can upload kit/player images now or later inside the Reference Image Library.
                </span>
              </div>
            </label>
          </div>
        </div>

        {/* Actions */}
        <div className="flex items-center justify-end gap-3 pt-4 border-t border-slate-800/80">
          <button
            type="button"
            onClick={() => navigate('/matches')}
            className="px-4 py-2 rounded-md text-xs font-medium text-slate-300 hover:text-white hover:bg-slate-800 transition-colors"
          >
            Cancel
          </button>
          <button
            type="submit"
            disabled={submitting}
            className="inline-flex items-center gap-2 px-5 py-2.5 rounded-md bg-rose-600 hover:bg-rose-500 disabled:opacity-50 text-white text-xs font-semibold tracking-wide transition-colors shadow-sm shadow-rose-950"
          >
            {submitting ? (
              <>
                <div className="w-3.5 h-3.5 border-2 border-white border-t-transparent rounded-full animate-spin" />
                <span>Saving Match...</span>
              </>
            ) : (
              <>
                <Check className="w-4 h-4" />
                <span>Create Match &amp; Open Hub</span>
              </>
            )}
          </button>
        </div>
      </form>
    </div>
  )
}
