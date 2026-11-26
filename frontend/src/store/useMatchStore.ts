// frontend/src/store/useMatchStore.ts
import { create } from 'zustand'
import { persist } from 'zustand/middleware'
import type { Match } from '../types'

interface MatchStoreState {
  activeMatchId: string | null
  activeMatch: Match | null
  setActiveMatch: (match: Match) => void
  setActiveMatchId: (matchId: string) => void
  clearActiveMatch: () => void
}

export const useMatchStore = create<MatchStoreState>()(
  persist(
    (set) => ({
      activeMatchId: 'match_night_01',
      activeMatch: null,
      setActiveMatch: (match) => set({ activeMatchId: match.match_id, activeMatch: match }),
      setActiveMatchId: (matchId) => set({ activeMatchId: matchId }),
      clearActiveMatch: () => set({ activeMatchId: null, activeMatch: null }),
    }),
    {
      name: 'sportsalgo-active-match',
    }
  )
)
