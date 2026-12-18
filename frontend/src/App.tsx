// frontend/src/App.tsx
// Phase 9B: route-level code splitting. Every page is a lazy chunk (retried once on a failed chunk request) behind a
// Suspense fallback and an error boundary, so a slow or failed chunk never leaves a blank page.
import React, { lazy, Suspense } from 'react'
import { BrowserRouter, Routes, Route, Navigate, useLocation } from 'react-router-dom'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { AppLayout } from '@/components/layout/AppLayout'
import { useMatchStore } from '@/store/useMatchStore'
import { loadWithRetry } from '@/lib/loading'

const page = <K extends string>(factory: () => Promise<Record<K, React.ComponentType<any>>>, name: K) =>
  lazy(() => loadWithRetry(factory).then((m) => ({ default: m[name] })))

const DashboardPage = page(() => import('@/pages/DashboardPage'), 'DashboardPage')
const MatchesListPage = page(() => import('@/pages/MatchesListPage'), 'MatchesListPage')
const MatchCreatePage = page(() => import('@/pages/MatchCreatePage'), 'MatchCreatePage')
const MatchDetailPage = page(() => import('@/pages/MatchDetailPage'), 'MatchDetailPage')
const ReferenceLibraryPage = page(() => import('@/pages/ReferenceLibraryPage'), 'ReferenceLibraryPage')
const InputAnalysisPage = page(() => import('@/pages/InputAnalysisPage'), 'InputAnalysisPage')
const VideoProcessingPage = page(() => import('@/pages/VideoProcessingPage'), 'VideoProcessingPage')
const AnalysisWorkspacePage = page(() => import('@/pages/AnalysisWorkspacePage'), 'AnalysisWorkspacePage')
const HumanReviewPage = page(() => import('@/pages/HumanReviewPage'), 'HumanReviewPage')
const RosterPage = page(() => import('@/pages/RosterPage'), 'RosterPage')
const PipelinesRegistryPage = page(() => import('@/pages/PipelinesRegistryPage'), 'PipelinesRegistryPage')
const IdentitiesPage = page(() => import('@/pages/IdentitiesPage'), 'IdentitiesPage')
const VideoOutputsPage = page(() => import('@/pages/VideoOutputsPage'), 'VideoOutputsPage')
const EvaluationPage = page(() => import('@/pages/EvaluationPage'), 'EvaluationPage')
const TrackletInspectorPage = page(() => import('@/pages/TrackletInspectorPage'), 'TrackletInspectorPage')
const ExportsPage = page(() => import('@/pages/ExportsPage'), 'ExportsPage')

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      refetchOnWindowFocus: false,
      staleTime: 1000 * 5,
      retry: 1,
    },
  },
})

class RouteErrorBoundary extends React.Component<{ children: React.ReactNode; resetKey: string }, { error: Error | null }> {
  state: { error: Error | null } = { error: null }
  static getDerivedStateFromError(error: Error) {
    return { error }
  }
  componentDidUpdate(prev: { resetKey: string }) {
    if (prev.resetKey !== this.props.resetKey && this.state.error) this.setState({ error: null })
  }
  render() {
    if (!this.state.error) return this.props.children
    return (
      <div role="alert" className="rounded-lg border border-rose-800 bg-rose-950/30 p-4 text-sm text-rose-200 space-y-2">
        <p>This page could not be loaded: {this.state.error.message}</p>
        <button type="button" className="underline" onClick={() => window.location.reload()}>Reload the application</button>
      </div>
    )
  }
}

function RouteFallback() {
  return <div className="text-xs text-slate-500 p-4" role="status" aria-live="polite">Loading page…</div>
}

function Lazy({ children }: { children: React.ReactNode }) {
  const location = useLocation()
  return (
    <RouteErrorBoundary resetKey={location.pathname}>
      <Suspense fallback={<RouteFallback />}>{children}</Suspense>
    </RouteErrorBoundary>
  )
}

// Match router helper: redirects to active match hub or matches list if none selected
function DefaultMatchRedirect({ target }: { target: string }) {
  const activeMatchId = useMatchStore((s) => s.activeMatchId)
  if (!activeMatchId) {
    return <Navigate to="/matches" replace />
  }
  return <Navigate to={`/matches/${activeMatchId}/${target}`} replace />
}

const MATCH_SHORTCUTS = ['reference-library', 'input-analysis', 'processing', 'analysis', 'roster', 'review', 'identities', 'videos',
  'evaluation', 'inspect', 'exports']

export function App() {
  const el = (C: React.ComponentType) => <Lazy><C /></Lazy>
  return (
    <QueryClientProvider client={queryClient}>
      <BrowserRouter>
        <Routes>
          <Route element={<AppLayout />}>
            <Route index element={el(DashboardPage)} />
            <Route path="matches" element={el(MatchesListPage)} />
            <Route path="matches/new" element={el(MatchCreatePage)} />
            <Route path="matches/:matchId" element={el(MatchDetailPage)} />
            <Route path="matches/:matchId/reference-library" element={el(ReferenceLibraryPage)} />
            <Route path="matches/:matchId/input-analysis" element={el(InputAnalysisPage)} />
            <Route path="matches/:matchId/processing" element={el(VideoProcessingPage)} />
            <Route path="matches/:matchId/analysis" element={el(AnalysisWorkspacePage)} />
            <Route path="matches/:matchId/roster" element={el(RosterPage)} />
            <Route path="matches/:matchId/review" element={el(HumanReviewPage)} />
            <Route path="matches/:matchId/identities" element={el(IdentitiesPage)} />
            <Route path="matches/:matchId/videos" element={el(VideoOutputsPage)} />
            <Route path="matches/:matchId/evaluation" element={el(EvaluationPage)} />
            <Route path="matches/:matchId/inspect" element={el(TrackletInspectorPage)} />
            <Route path="matches/:matchId/exports" element={el(ExportsPage)} />

            {/* Direct shortcuts */}
            {MATCH_SHORTCUTS.map((target) => <Route key={target} path={target} element={<DefaultMatchRedirect target={target} />} />)}

            <Route path="pipelines" element={el(PipelinesRegistryPage)} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Route>
        </Routes>
      </BrowserRouter>
    </QueryClientProvider>
  )
}

export default App
