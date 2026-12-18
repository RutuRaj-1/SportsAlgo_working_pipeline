// frontend/src/pages/RosterPage.tsx
import React, { useEffect, useMemo, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import {
  AlertTriangle,
  Archive,
  CheckCircle2,
  Loader2,
  Plus,
  Users,
} from 'lucide-react'
import {
  archivePlayer,
  associatePlayerReference,
  createPlayer,
  fetchMatch,
  fetchReferenceImages,
  fetchRoster,
  initializeRoster,
  updateTeam,
} from '@/services/api'
import { RECOGNITION_CUE_SUPPORT, rosterState } from '@/lib/overviewModel'
import { Tone } from '@/components/common/ui'
import { useMatchStore } from '@/store/useMatchStore'
import { StatusBadge } from '@/components/ui/StatusBadge'
import { cn } from '@/lib/utils'
import type { Match, PlayerRecord, ReferenceImage, RosterManifest, TeamRecord } from '@/types'

export const RosterPage: React.FC = () => {
  const { matchId: routeMatchId } = useParams<{ matchId: string }>()
  const { activeMatchId, setActiveMatch } = useMatchStore()
  const matchId = routeMatchId || activeMatchId

  const [match, setMatch] = useState<Match | null>(null)
  const [roster, setRoster] = useState<RosterManifest | null>(null)
  const [references, setReferences] = useState<ReferenceImage[]>([])
  const [selectedTeamFilter, setSelectedTeamFilter] = useState<string>('all')

  const [loading, setLoading] = useState(true)
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)

  // Add player form state
  const [newTeamId, setNewTeamId] = useState('')
  const [newPlayerName, setNewPlayerName] = useState('')
  const [newJerseyNumber, setNewJerseyNumber] = useState('')
  const [newPosition, setNewPosition] = useState('')
  const [newNotes, setNewNotes] = useState('')

  const loadAll = async () => {
    if (!matchId) {
      setLoading(false)
      return
    }
    try {
      setLoading(true)
      setError(null)
      const [mRes, rRes, refRes] = await Promise.all([
        fetchMatch(matchId),
        fetchRoster(matchId),
        fetchReferenceImages(matchId).catch(() => ({ images: [], total: 0 })),
      ])
      setMatch(mRes)
      setActiveMatch(mRes)
      setRoster(rRes)
      setReferences(refRes.images || [])
      if (rRes.teams.length > 0 && !newTeamId) {
        setNewTeamId(rRes.teams[0].team_id)
      }
    } catch (err: any) {
      setError(err?.message || 'Failed to load match roster.')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    loadAll()
  }, [matchId])

  const handleCreatePlayer = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!matchId || !newTeamId || !newPlayerName.trim()) return
    try {
      setSaving(true)
      setError(null)
      setNotice(null)
      const res = await createPlayer(matchId, {
        team_id: newTeamId,
        player_name: newPlayerName.trim(),
        jersey_number: newJerseyNumber.trim() || undefined,
        position: newPosition.trim() || undefined,
        notes: newNotes.trim() || undefined,
      })
      setNewPlayerName('')
      setNewJerseyNumber('')
      setNewPosition('')
      setNewNotes('')
      if (res.jersey_conflicts?.length) {
        setNotice(`Player "${res.player.player_name}" created with jersey conflict warning — review flagged conflicts below.`)
      } else {
        setNotice(`Added "${res.player.player_name}" to roster.`)
      }
      await loadAll()
    } catch (err: any) {
      setError(err?.message || 'Failed to create player.')
    } finally {
      setSaving(false)
    }
  }

  const handleAttachRef = async (player: PlayerRecord, assetId: string) => {
    if (!matchId || !assetId) return
    try {
      setSaving(true)
      setError(null)
      await associatePlayerReference(matchId, player.player_id, assetId)
      setNotice(`Linked reference image to ${player.player_name}.`)
      await loadAll()
    } catch (err: any) {
      setError(err?.message || 'Failed to link reference asset.')
    } finally {
      setSaving(false)
    }
  }

  const handleArchivePlayer = async (player: PlayerRecord) => {
    if (!matchId) return
    try {
      setSaving(true)
      setError(null)
      await archivePlayer(matchId, player.player_id)
      setNotice(`Archived "${player.player_name}" cleanly (review audit history preserved).`)
      await loadAll()
    } catch (err: any) {
      setError(err?.message || 'Failed to archive player.')
    } finally {
      setSaving(false)
    }
  }

  const handleUpdateKit = async (team: TeamRecord, kitInfo: string) => {
    if (!matchId) return
    try {
      await updateTeam(matchId, team.team_id, { kit_info: kitInfo })
      setNotice(`Updated kit notes for ${team.team_name}.`)
      await loadAll()
    } catch (err: any) {
      setError(err?.message || 'Failed to update team metadata.')
    }
  }

  const filteredPlayers = useMemo(() => {
    const all = roster?.players || []
    if (selectedTeamFilter === 'all') return all
    return all.filter((p) => p.team_id === selectedTeamFilter)
  }, [roster, selectedTeamFilter])

  const refMap = useMemo(() => {
    const map: Record<string, ReferenceImage> = {}
    references.forEach((r) => {
      map[r.image_id] = r
    })
    return map
  }, [references])

  if (!matchId) {
    return (
      <div className="bg-slate-900/60 border border-slate-800 rounded-xl p-10 text-center max-w-xl mx-auto mt-8">
        <Users className="w-10 h-10 text-slate-500 mx-auto mb-3" />
        <h2 className="text-lg font-semibold text-white">No Match Selected</h2>
        <p className="text-sm text-slate-400 mt-1 mb-5">Select a match first to manage teams and player rosters.</p>
        <Link to="/matches" className="px-4 py-2 rounded-lg bg-emerald-500 text-slate-950 font-semibold text-sm">
          Browse Matches
        </Link>
      </div>
    )
  }

  if (loading) {
    return (
      <div className="flex items-center justify-center py-20 text-slate-400 gap-2 text-sm">
        <Loader2 className="w-5 h-5 animate-spin text-emerald-400" />
        Loading match roster...
      </div>
    )
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
        <div>
          <div className="flex items-center gap-2 text-xs text-slate-400 mb-1">
            <Link to={`/matches/${matchId}`} className="hover:text-slate-200">{match?.name || 'Match'}</Link>
            <span>/</span>
            <span className="text-emerald-400 font-medium">Teams & Player Roster</span>
          </div>
          <h1 className="text-2xl font-bold text-white tracking-tight">Match Roster & Reference Linkage</h1>
          <p className="text-sm text-slate-400 mt-1">
            Operator-supplied teams, players, optional jersey numbers, and linked reference photos for identity verification.
          </p>
        </div>

        <div className="flex gap-2.5">
          <Link
            to={`/matches/${matchId}/reference-library`}
            className="px-3.5 py-2 rounded-lg border border-slate-700 hover:border-slate-600 bg-slate-900 text-slate-200 text-xs font-medium"
          >
            Reference Library ({references.length})
          </Link>
          <Link
            to={`/matches/${matchId}/review`}
            className="px-3.5 py-2 rounded-lg bg-emerald-500 hover:bg-emerald-600 text-slate-950 text-xs font-semibold"
          >
            Human Identity Review →
          </Link>
        </div>
      </div>

      {/* Phase 9A: pre-knowledge status (what is configured vs what the algorithms actually consume) */}
      {roster && (
        <section className="bg-slate-900/60 border border-slate-800 rounded-xl p-4 space-y-3" aria-label="Pre-knowledge status">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="text-xs text-slate-300 flex flex-wrap items-center gap-2">
              <span className="font-semibold text-white">Pre-knowledge</span>
              {rosterState(roster) === 'CONFIGURED' && <Tone tone="emerald">roster configured · {roster.players.filter((p) => p.status === 'active').length} active players</Tone>}
              {rosterState(roster) === 'EMPTY_ROSTER' && <Tone tone="slate">empty roster (valid: identities stay anonymous)</Tone>}
              {rosterState(roster) === 'NOT_INITIALISED' && <Tone tone="amber">roster not initialised (default teams shown in memory)</Tone>}
              <Tone tone={references.length ? 'emerald' : 'slate'}>{references.length} reference photos</Tone>
            </div>
            {roster.initialized === false && (
              <button type="button" disabled={saving}
                onClick={async () => { setSaving(true); try { await initializeRoster(matchId as string); setNotice('Roster initialised: default teams persisted.'); await loadAll() } catch (err: any) { setError(err?.message || 'Initialisation failed.') } finally { setSaving(false) } }}
                className="px-3 py-1.5 rounded-md bg-rose-600 hover:bg-rose-500 text-white text-xs font-semibold disabled:opacity-50">
                Initialise roster
              </button>
            )}
          </div>
          <p className="text-[11px] text-slate-400">An empty roster never blocks identity work: human reviewers create anonymous canonical identities (P1, P2 …); binding a roster player is optional.</p>
          <ul className="grid grid-cols-1 md:grid-cols-2 gap-1.5 text-[11px]">
            {RECOGNITION_CUE_SUPPORT.map((c) => (
              <li key={c.cue} className="flex items-start gap-2 text-slate-400">
                <Tone tone={c.status === 'USED' ? 'emerald' : c.status === 'EXPERIMENTAL' ? 'amber' : 'slate'}>{c.status.replace('_', ' ').toLowerCase()}</Tone>
                <span><span className="text-slate-200">{c.cue}</span> — {c.note}</span>
              </li>
            ))}
          </ul>
        </section>
      )}

      {error && (
        <div className="bg-rose-500/10 border border-rose-500/30 text-rose-300 text-sm px-4 py-3 rounded-lg">{error}</div>
      )}
      {notice && (
        <div className="bg-emerald-500/10 border border-emerald-500/30 text-emerald-300 text-sm px-4 py-3 rounded-lg flex items-center gap-2">
          <CheckCircle2 className="w-4 h-4 shrink-0" />
          <span>{notice}</span>
        </div>
      )}

      {/* Jersey Conflict Warnings */}
      {roster && roster.jersey_conflicts.length > 0 && (
        <div className="bg-amber-500/10 border border-amber-500/30 rounded-xl p-4 space-y-1.5">
          <div className="flex items-center gap-2 text-xs font-semibold text-amber-200">
            <AlertTriangle className="w-4 h-4 text-amber-400" />
            Duplicate Jersey Number Conflicts Detected ({roster.jersey_conflicts.length})
          </div>
          {roster.jersey_conflicts.map((c, idx) => (
            <div key={idx} className="text-xs text-amber-100/90">{c.message}</div>
          ))}
        </div>
      )}

      {/* Teams Summary */}
      <section className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {(roster?.teams || []).map((team) => (
          <div key={team.team_id} className="bg-slate-900/60 border border-slate-800 rounded-xl p-4 space-y-2">
            <div className="flex items-center justify-between">
              <div>
                <div className="text-sm font-semibold text-white">{team.team_name}</div>
                <div className="text-[11px] text-slate-400">{team.side || 'custom'} • <code>{team.team_id}</code></div>
              </div>
              <span className="text-xs text-slate-300 tabular-nums">
                {(roster?.players || []).filter((p) => p.team_id === team.team_id && p.status === 'active').length} active player(s)
              </span>
            </div>
            <div className="flex items-center gap-2 pt-1">
              <input
                type="text"
                defaultValue={team.kit_info || ''}
                placeholder="Kit description (e.g. White shirt, dark shorts)"
                onBlur={(e) => {
                  if (e.target.value !== (team.kit_info || '')) handleUpdateKit(team, e.target.value)
                }}
                className="flex-1 px-2.5 py-1.5 bg-slate-950 border border-slate-800 rounded text-xs text-white"
              />
            </div>
          </div>
        ))}
      </section>

      {/* Add Player Form */}
      <section className="bg-slate-900/60 border border-slate-800 rounded-xl p-5 space-y-4">
        <h2 className="text-base font-semibold text-white flex items-center gap-2">
          <Plus className="w-4 h-4 text-emerald-400" />
          Add Roster Player
        </h2>
        <form onSubmit={handleCreatePlayer} className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3 items-end">
          <div>
            <label className="block text-xs text-slate-400 mb-1">Team *</label>
            <select
              value={newTeamId}
              onChange={(e) => setNewTeamId(e.target.value)}
              className="w-full px-2.5 py-2 bg-slate-950 border border-slate-800 rounded-lg text-xs text-white"
            >
              {(roster?.teams || []).map((t) => (
                <option key={t.team_id} value={t.team_id}>{t.team_name}</option>
              ))}
            </select>
          </div>
          <div>
            <label className="block text-xs text-slate-400 mb-1">Player Name *</label>
            <input
              type="text"
              required
              value={newPlayerName}
              onChange={(e) => setNewPlayerName(e.target.value)}
              placeholder="e.g. Alex Rivera"
              className="w-full px-2.5 py-2 bg-slate-950 border border-slate-800 rounded-lg text-xs text-white"
            />
          </div>
          <div>
            <label className="block text-xs text-slate-400 mb-1">Jersey # (optional)</label>
            <input
              type="text"
              value={newJerseyNumber}
              onChange={(e) => setNewJerseyNumber(e.target.value)}
              placeholder="10"
              className="w-full px-2.5 py-2 bg-slate-950 border border-slate-800 rounded-lg text-xs text-white"
            />
          </div>
          <div>
            <label className="block text-xs text-slate-400 mb-1">Position / Note (optional)</label>
            <input
              type="text"
              value={newPosition}
              onChange={(e) => setNewPosition(e.target.value)}
              placeholder="Midfielder"
              className="w-full px-2.5 py-2 bg-slate-950 border border-slate-800 rounded-lg text-xs text-white"
            />
          </div>
          <button
            type="submit"
            disabled={saving || !newTeamId || !newPlayerName.trim()}
            className="px-4 py-2 rounded-lg bg-emerald-500 hover:bg-emerald-600 text-slate-950 font-semibold text-xs disabled:opacity-50"
          >
            {saving ? 'Saving...' : 'Add Player'}
          </button>
        </form>
      </section>

      {/* Roster Table */}
      <section className="bg-slate-900/60 border border-slate-800 rounded-xl p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h2 className="text-base font-semibold text-white">Registered Players ({filteredPlayers.length})</h2>
          <select
            value={selectedTeamFilter}
            onChange={(e) => setSelectedTeamFilter(e.target.value)}
            className="px-3 py-1.5 bg-slate-950 border border-slate-800 rounded-lg text-xs text-slate-200"
          >
            <option value="all">All Teams</option>
            {(roster?.teams || []).map((t) => (
              <option key={t.team_id} value={t.team_id}>{t.team_name}</option>
            ))}
          </select>
        </div>

        {filteredPlayers.length === 0 ? (
          <div className="bg-slate-950/60 border border-slate-800 rounded-lg p-6 text-center text-sm text-slate-400">
            No players registered yet. Add roster players above or manually assign later from Human Review.
          </div>
        ) : (
          <div className="space-y-3">
            {filteredPlayers.map((plr) => {
              const teamObj = roster?.teams.find((t) => t.team_id === plr.team_id)
              const unlinkedRefs = references.filter((r) => !plr.reference_asset_ids.includes(r.image_id))
              return (
                <div
                  key={plr.player_id}
                  className={cn(
                    'bg-slate-950/70 border border-slate-800 rounded-xl p-4 flex flex-col lg:flex-row lg:items-center justify-between gap-4',
                    plr.status === 'archived' && 'opacity-60'
                  )}
                >
                  <div className="space-y-1.5">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-sm font-semibold text-white">{plr.player_name}</span>
                      {plr.jersey_number && (
                        <span className="px-2 py-0.5 rounded bg-slate-800 text-xs text-emerald-300 tabular-nums font-medium">
                          #{plr.jersey_number}
                        </span>
                      )}
                      <span className="text-xs text-slate-400">{teamObj?.team_name || plr.team_id}</span>
                      {plr.position && <span className="text-xs text-slate-500">• {plr.position}</span>}
                      <StatusBadge status={plr.status} />
                    </div>
                    <div className="text-[11px] text-slate-500">ID: <code>{plr.player_id}</code></div>
                    {plr.reference_asset_ids.length > 0 && (
                      <div className="flex flex-wrap gap-2 pt-1">
                        {plr.reference_asset_ids.map((aid) => {
                          const rObj = refMap[aid]
                          return (
                            <div key={aid} className="flex items-center gap-1.5 bg-slate-900 border border-slate-800 rounded px-2 py-1 text-[11px] text-slate-300">
                              <img
                                src={`/api/reference-images/${aid}/file`}
                                alt={rObj?.file_name || aid}
                                className="w-6 h-6 object-cover rounded"
                              />
                              <span className="truncate max-w-[120px]">{rObj?.file_name || aid}</span>
                            </div>
                          )
                        })}
                      </div>
                    )}
                  </div>

                  {plr.status === 'active' && (
                    <div className="flex flex-wrap items-center gap-2.5">
                      {unlinkedRefs.length > 0 && (
                        <select
                          defaultValue=""
                          onChange={(e) => {
                            if (e.target.value) {
                              handleAttachRef(plr, e.target.value)
                              e.target.value = ''
                            }
                          }}
                          className="px-2.5 py-1.5 bg-slate-900 border border-slate-700 rounded-lg text-xs text-slate-200 max-w-[200px]"
                        >
                          <option value="">+ Link Reference Photo...</option>
                          {unlinkedRefs.map((r) => (
                            <option key={r.image_id} value={r.image_id}>
                              {r.file_name} ({r.category})
                            </option>
                          ))}
                        </select>
                      )}
                      <button
                        type="button"
                        onClick={() => handleArchivePlayer(plr)}
                        className="inline-flex items-center gap-1 px-3 py-1.5 rounded-lg border border-slate-700 hover:border-rose-500/40 text-xs text-slate-300 hover:text-rose-300"
                      >
                        <Archive className="w-3.5 h-3.5" />
                        Archive
                      </button>
                    </div>
                  )}
                </div>
              )
            })}
          </div>
        )}
      </section>
    </div>
  )
}
