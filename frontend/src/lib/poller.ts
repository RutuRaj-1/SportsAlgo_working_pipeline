// Phase 9A: bounded polling without overlapping requests, with cancellation and stale-response protection.
// Pure TypeScript (scheduler injectable) so it can be unit-tested without a browser.

export interface Scheduler {
  setTimeout: (fn: () => void, ms: number) => unknown
  clearTimeout: (handle: unknown) => void
}

export const realScheduler: Scheduler = {
  setTimeout: (fn, ms) => globalThis.setTimeout(fn, ms),
  clearTimeout: (handle) => globalThis.clearTimeout(handle as ReturnType<typeof setTimeout>),
}

export interface PollerOptions<T> {
  fetch: (signal: AbortSignal) => Promise<T>
  isTerminal: (value: T) => boolean
  onData: (value: T) => void
  onError?: (error: unknown, consecutiveFailures: number) => void
  /** Called once when polling stops because the value is terminal or maxPolls was reached. */
  onSettled?: (reason: 'TERMINAL' | 'MAX_POLLS') => void
  intervalMs?: number
  maxIntervalMs?: number
  /** Upper bound on requests in one polling session (bounded polling). */
  maxPolls?: number
  scheduler?: Scheduler
}

export interface Poller {
  start: () => void
  stop: () => void
  isRunning: () => boolean
  /** Number of requests issued in the current session (diagnostics / tests). */
  requests: () => number
}

/** Poll until terminal. Never more than one request in flight; stop() aborts the request and ignores late results. */
export function createPoller<T>(options: PollerOptions<T>): Poller {
  const scheduler = options.scheduler ?? realScheduler
  const base = Math.max(250, options.intervalMs ?? 2000)
  const maxInterval = Math.max(base, options.maxIntervalMs ?? 30000)
  const maxPolls = options.maxPolls ?? 2000
  let running = false
  let generation = 0
  let timer: unknown = null
  let controller: AbortController | null = null
  let inFlight = false
  let failures = 0
  let count = 0

  const schedule = (ms: number, gen: number) => {
    timer = scheduler.setTimeout(() => {
      timer = null
      void tick(gen)
    }, ms)
  }

  const tick = async (gen: number) => {
    if (!running || gen !== generation || inFlight) return
    if (count >= maxPolls) {
      running = false
      options.onSettled?.('MAX_POLLS')
      return
    }
    inFlight = true
    count += 1
    controller = new AbortController()
    try {
      const value = await options.fetch(controller.signal)
      if (!running || gen !== generation) return
      failures = 0
      options.onData(value)
      if (options.isTerminal(value)) {
        running = false
        options.onSettled?.('TERMINAL')
        return
      }
      schedule(base, gen)
    } catch (error) {
      if (!running || gen !== generation) return
      failures += 1
      options.onError?.(error, failures)
      schedule(Math.min(maxInterval, base * 2 ** Math.min(failures, 6)), gen)
    } finally {
      if (gen === generation) {
        inFlight = false
        controller = null
      }
    }
  }

  return {
    start() {
      if (running) return
      running = true
      generation += 1
      failures = 0
      count = 0
      inFlight = false
      void tick(generation)
    },
    stop() {
      running = false
      generation += 1
      if (timer !== null) scheduler.clearTimeout(timer)
      timer = null
      controller?.abort()
      controller = null
      inFlight = false
    },
    isRunning: () => running,
    requests: () => count,
  }
}

/** Guards against stale responses: a response may update state only if its request is still the latest for the
 * same scope (e.g. the same match). Switching match invalidates every earlier request. */
export function createRequestGuard() {
  let latest = 0
  let scope: string | null = null
  return {
    begin(nextScope: string): { id: number; scope: string } {
      latest += 1
      scope = nextScope
      return { id: latest, scope: nextScope }
    },
    isCurrent(token: { id: number; scope: string }): boolean {
      return token.id === latest && token.scope === scope
    },
    invalidate() {
      latest += 1
    },
  }
}
