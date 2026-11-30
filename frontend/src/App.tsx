// frontend/src/App.tsx
import React from 'react'
import { BrowserRouter, Routes, Route, Navigate, useParams } from 'react-router-dom'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { AppLayout } from '@/components/layout/AppLayout'
import { DashboardPage } from '@/pages/DashboardPage'
import { MatchesListPage } from '@/pages/MatchesListPage'
import { MatchCreatePage } from '@/pages/MatchCreatePage'
import { MatchDetailPage } from '@/pages/MatchDetailPage'
import { ReferenceLibraryPage } from '@/pages/ReferenceLibraryPage'
import { VideoProcessingPage } from '@/pages/VideoProcessingPage'
import { AnalysisWorkspacePage } from '@/pages/AnalysisWorkspacePage'
import { HumanReviewPage } from '@/pages/HumanReviewPage'
import { PipelinesRegistryPage } from '@/pages/PipelinesRegistryPage'

import { useMatchStore } from '@/store/useMatchStore'

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      refetchOnWindowFocus: false,
      staleTime: 1000 * 5,
      retry: 1,
    },
  },
})

// Match router helper: redirects to active match hub or matches list if none selected
function DefaultMatchRedirect({ target }: { target: string }) {
  const activeMatchId = useMatchStore((s) => s.activeMatchId)
  if (!activeMatchId) {
    return <Navigate to="/matches" replace />
  }
  return <Navigate to={`/matches/${activeMatchId}/${target}`} replace />
}

export function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <BrowserRouter>
        <Routes>
          <Route element={<AppLayout />}>
            <Route index element={<DashboardPage />} />
            <Route path="matches" element={<MatchesListPage />} />
            <Route path="matches/new" element={<MatchCreatePage />} />
            <Route path="matches/:matchId" element={<MatchDetailPage />} />
            <Route path="matches/:matchId/reference-library" element={<ReferenceLibraryPage />} />
            <Route path="matches/:matchId/processing" element={<VideoProcessingPage />} />
            <Route path="matches/:matchId/analysis" element={<AnalysisWorkspacePage />} />
            <Route path="matches/:matchId/review" element={<HumanReviewPage />} />

            {/* Direct shortcuts */}
            <Route path="reference-library" element={<DefaultMatchRedirect target="reference-library" />} />
            <Route path="processing" element={<DefaultMatchRedirect target="processing" />} />
            <Route path="analysis" element={<DefaultMatchRedirect target="analysis" />} />
            <Route path="review" element={<DefaultMatchRedirect target="review" />} />

            <Route path="pipelines" element={<PipelinesRegistryPage />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Route>
        </Routes>
      </BrowserRouter>
    </QueryClientProvider>
  )
}

export default App
