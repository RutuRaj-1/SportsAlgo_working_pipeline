// frontend/src/pages/MatchCreatePage.tsx
import React, { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { useForm } from 'react-hook-form'
import { zodResolver } from '@hookform/resolvers/zod'
import * as z from 'zod'
import { Trophy, Calendar, MapPin, Shield, Check, AlertCircle, ArrowLeft } from 'lucide-react'
import { createMatch } from '@/services/api'

const matchSchema = z.object({
  name: z.string().min(3, 'Match name must be at least 3 characters'),
  match_date: z.string().min(1, 'Date is required'),
  venue: z.string().optional(),
  team_a: z.string().min(2, 'Team A name is required'),
  team_b: z.string().min(2, 'Team B name is required'),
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
      match_date: new Date().toISOString().split('T')[0],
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
      <div className="flex items-center gap-4">
        <button
          onClick={() => navigate('/matches')}
          className="p-2 rounded-lg bg-[#162032] hover:bg-[#1f2b42] text-slate-300 hover:text-white transition-colors"
        >
          <ArrowLeft className="w-5 h-5" />
        </button>
        <div>
          <h1 className="text-2xl font-bold text-white tracking-tight flex items-center gap-2">
            <Trophy className="w-6 h-6 text-[#e11d48]" />
            <span>Create New Football Match</span>
          </h1>
          <p className="text-sm text-slate-400">
            Define match teams, competition structure, and visual player-identification conditions.
          </p>
        </div>
      </div>

      {serverError && (
        <div className="p-4 rounded-lg bg-red-950/40 border border-red-800 text-red-300 text-sm flex items-center gap-2">
          <AlertCircle className="w-5 h-5 text-red-400 shrink-0" />
          <span>{serverError}</span>
        </div>
      )}

      {/* Form Container */}
      <form
        onSubmit={handleSubmit(onSubmit)}
        className="rounded-xl bg-[#101726] border border-[#1e293b] p-6 space-y-8 shadow-xl"
      >
        {/* Section 1: Basic Information */}
        <div className="space-y-4">
          <h3 className="text-sm font-semibold text-[#e11d48] uppercase tracking-wider flex items-center gap-2">
            <span>1. Match Overview</span>
          </h3>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
            {/* Match Name */}
            <div className="md:col-span-2 space-y-1.5">
              <label className="text-xs font-semibold text-slate-300">
                Match Title <span className="text-rose-500">*</span>
              </label>
              <input
                type="text"
                placeholder="e.g. London Derby: Arsenal FC vs Chelsea FC"
                {...register('name')}
                className="w-full bg-[#162032] border border-[#1e293b] rounded-lg px-3.5 py-2.5 text-sm text-white placeholder-slate-500 focus:outline-none focus:border-[#e11d48]"
              />
              {errors.name && <p className="text-xs text-rose-400">{errors.name.message}</p>}
            </div>

            {/* Date */}
            <div className="space-y-1.5">
              <label className="text-xs font-semibold text-slate-300">
                Match Date <span className="text-rose-500">*</span>
              </label>
              <input
                type="date"
                {...register('match_date')}
                className="w-full bg-[#162032] border border-[#1e293b] rounded-lg px-3.5 py-2.5 text-sm text-white focus:outline-none focus:border-[#e11d48]"
              />
              {errors.match_date && <p className="text-xs text-rose-400">{errors.match_date.message}</p>}
            </div>

            {/* Venue */}
            <div className="space-y-1.5">
              <label className="text-xs font-semibold text-slate-300">Venue / Stadium (Optional)</label>
              <input
                type="text"
                placeholder="e.g. Emirates Stadium, North London"
                {...register('venue')}
                className="w-full bg-[#162032] border border-[#1e293b] rounded-lg px-3.5 py-2.5 text-sm text-white placeholder-slate-500 focus:outline-none focus:border-[#e11d48]"
              />
            </div>

            {/* Team A */}
            <div className="space-y-1.5">
              <label className="text-xs font-semibold text-slate-300">
                Team A (Home / Primary) <span className="text-rose-500">*</span>
              </label>
              <input
                type="text"
                placeholder="e.g. Arsenal FC"
                {...register('team_a')}
                className="w-full bg-[#162032] border border-[#1e293b] rounded-lg px-3.5 py-2.5 text-sm text-white placeholder-slate-500 focus:outline-none focus:border-[#e11d48]"
              />
              {errors.team_a && <p className="text-xs text-rose-400">{errors.team_a.message}</p>}
            </div>

            {/* Team B */}
            <div className="space-y-1.5">
              <label className="text-xs font-semibold text-slate-300">
                Team B (Away / Opponent) <span className="text-rose-500">*</span>
              </label>
              <input
                type="text"
                placeholder="e.g. Chelsea FC"
                {...register('team_b')}
                className="w-full bg-[#162032] border border-[#1e293b] rounded-lg px-3.5 py-2.5 text-sm text-white placeholder-slate-500 focus:outline-none focus:border-[#e11d48]"
              />
              {errors.team_b && <p className="text-xs text-rose-400">{errors.team_b.message}</p>}
            </div>
          </div>
        </div>

        {/* Section 2: Competition Format & Visual Identification Conditions */}
        <div className="space-y-4 pt-4 border-t border-[#1e293b]">
          <h3 className="text-sm font-semibold text-[#e11d48] uppercase tracking-wider flex items-center gap-2">
            <span>2. Classification & Visual Kit Conditions</span>
          </h3>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
            {/* Independent Field 1: Competition Format */}
            <div className="space-y-1.5">
              <label className="text-xs font-semibold text-slate-300">
                Competition Format <span className="text-rose-500">*</span>
              </label>
              <select
                {...register('competition_format')}
                className="w-full bg-[#162032] border border-[#1e293b] rounded-lg px-3.5 py-2.5 text-sm text-white focus:outline-none focus:border-[#e11d48]"
              >
                <option value="League">League Match</option>
                <option value="Tournament">Tournament / Cup Fixture</option>
                <option value="Friendly">Friendly Match</option>
                <option value="Training">Training / Intra-squad Match</option>
                <option value="Casual">Casual / Unaffiliated</option>
              </select>
              <p className="text-[11px] text-slate-500">Defines game rules and roster constraints.</p>
            </div>

            {/* Independent Field 2: Player-Identification Conditions */}
            <div className="space-y-1.5">
              <label className="text-xs font-semibold text-slate-300">
                Player-Identification Conditions <span className="text-rose-500">*</span>
              </label>
              <select
                {...register('identification_conditions')}
                className="w-full bg-[#162032] border border-[#1e293b] rounded-lg px-3.5 py-2.5 text-sm text-white focus:outline-none focus:border-[#e11d48]"
              >
                <option value="Standard Jerseys">Standard Jerseys (Full contrasting official team kits)</option>
                <option value="Training Bibs">Training Bibs (Colored bibs worn over training kit)</option>
                <option value="Mixed Equipment">Mixed Equipment (Partial bibs / varied apparel)</option>
                <option value="No Standard Kit">No Standard Kit (Grassroots / street clothes)</option>
                <option value="Unknown">Unknown / Unspecified Conditions</option>
              </select>
              <p className="text-[11px] text-slate-500">Informs the ReID embedding extractor and color histogram thresholds.</p>
            </div>

            {/* Jersey Number Visibility */}
            <div className="space-y-1.5">
              <label className="text-xs font-semibold text-slate-300">Jersey-Number Visibility</label>
              <select
                {...register('jersey_number_visibility')}
                className="w-full bg-[#162032] border border-[#1e293b] rounded-lg px-3.5 py-2.5 text-sm text-white focus:outline-none focus:border-[#e11d48]"
              >
                <option value="Visible">Visible (Clear back/front numbers)</option>
                <option value="Partially Visible">Partially Visible (Low-res / obscured)</option>
                <option value="Not Visible">Not Visible (No printed numbers or unreadable)</option>
              </select>
            </div>
          </div>
        </div>

        {/* Section 3: Supporting Information Checklist */}
        <div className="space-y-4 pt-4 border-t border-[#1e293b]">
          <h3 className="text-sm font-semibold text-[#e11d48] uppercase tracking-wider flex items-center gap-2">
            <span>3. Roster & Visual References</span>
          </h3>

          <div className="space-y-3">
            <label className="flex items-start gap-3 p-3.5 rounded-lg bg-[#162032] border border-[#1e293b] cursor-pointer hover:bg-[#1d2b42] transition-colors">
              <input
                type="checkbox"
                {...register('roster_available')}
                className="mt-0.5 rounded border-slate-700 text-[#e11d48] focus:ring-[#e11d48] w-4 h-4 bg-[#0a0e17]"
              />
              <div className="text-xs space-y-0.5">
                <span className="font-semibold text-white block">Official Player Roster Available</span>
                <span className="text-slate-400 block">
                  Names, jersey numbers, and nominal player positions will be used to constrain candidate identity matching.
                </span>
              </div>
            </label>

            <label className="flex items-start gap-3 p-3.5 rounded-lg bg-[#162032] border border-[#1e293b] cursor-pointer hover:bg-[#1d2b42] transition-colors">
              <input
                type="checkbox"
                {...register('reference_images_available')}
                className="mt-0.5 rounded border-slate-700 text-[#e11d48] focus:ring-[#e11d48] w-4 h-4 bg-[#0a0e17]"
              />
              <div className="text-xs space-y-0.5">
                <span className="font-semibold text-white block">Reference Photographs Available</span>
                <span className="text-slate-400 block">
                  I plan to upload team squad photos, jersey front/back kits, or player portraits to the reference library.
                </span>
              </div>
            </label>
          </div>
        </div>

        {/* Action Buttons */}
        <div className="flex items-center justify-end gap-4 pt-4 border-t border-[#1e293b]">
          <button
            type="button"
            onClick={() => navigate('/matches')}
            className="px-5 py-2.5 rounded-lg text-sm font-medium text-slate-300 hover:text-white hover:bg-[#162032] transition-colors"
          >
            Cancel
          </button>
          <button
            type="submit"
            disabled={submitting}
            className="inline-flex items-center gap-2 px-6 py-2.5 rounded-lg bg-[#e11d48] hover:bg-[#be123c] disabled:opacity-50 text-white text-sm font-semibold tracking-wide transition-all shadow-lg shadow-rose-950/50"
          >
            {submitting ? (
              <>
                <div className="w-4 h-4 border-2 border-white border-t-transparent rounded-full animate-spin" />
                <span>Creating Match...</span>
              </>
            ) : (
              <>
                <Check className="w-4 h-4" />
                <span>Create Match & Open Hub</span>
              </>
            )}
          </button>
        </div>
      </form>
    </div>
  )
}
