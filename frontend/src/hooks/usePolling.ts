// Phase 9A: React wrapper around createPoller (one request in flight, stops on terminal state and on unmount).
import { useEffect, useRef, useState } from 'react'
import { createPoller } from '../lib/poller'

export interface PollingState<T> {
  data: T | null
  error: string | null
  consecutiveFailures: number
  polling: boolean
}

export function usePolling<T>(
  key: string | null,
  fetcher: (signal: AbortSignal) => Promise<T>,
  isTerminal: (value: T) => boolean,
  intervalMs = 2500
): PollingState<T> & { restart: () => void } {
  const [state, setState] = useState<PollingState<T>>({ data: null, error: null, consecutiveFailures: 0, polling: false })
  const [epoch, setEpoch] = useState(0)
  const fetchRef = useRef(fetcher)
  const terminalRef = useRef(isTerminal)
  fetchRef.current = fetcher
  terminalRef.current = isTerminal

  useEffect(() => {
    if (!key) {
      setState({ data: null, error: null, consecutiveFailures: 0, polling: false })
      return
    }
    setState((s) => ({ ...s, data: null, error: null, polling: true }))
    const poller = createPoller<T>({
      fetch: (signal) => fetchRef.current(signal),
      isTerminal: (v) => terminalRef.current(v),
      onData: (value) => setState({ data: value, error: null, consecutiveFailures: 0, polling: true }),
      onError: (error, failures) => setState((s) => ({
        ...s, error: error instanceof Error ? error.message : String(error), consecutiveFailures: failures,
      })),
      onSettled: () => setState((s) => ({ ...s, polling: false })),
      intervalMs,
      maxIntervalMs: 30000,
      maxPolls: 4000,
    })
    poller.start()
    return () => poller.stop()
  }, [key, epoch, intervalMs])

  return { ...state, restart: () => setEpoch((e) => e + 1) }
}
