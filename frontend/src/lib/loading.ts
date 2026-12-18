// Phase 9B: bounded concurrency, cancellation and resilient lazy-chunk loading (pure; no React imports).

/**
 * Run `fn` over `items` with at most `limit` requests in flight. Aborting stops new work; results keep input order.
 * Failures are captured per item (never thrown) so one missing artifact does not blank a whole page.
 */
export async function mapWithConcurrency<T, R>(
  items: readonly T[],
  limit: number,
  fn: (item: T, index: number, signal?: AbortSignal) => Promise<R>,
  signal?: AbortSignal
): Promise<Array<{ ok: true; value: R } | { ok: false; error: unknown }>> {
  const results: Array<{ ok: true; value: R } | { ok: false; error: unknown }> = new Array(items.length)
  let next = 0
  const worker = async () => {
    while (next < items.length) {
      if (signal?.aborted) return
      const index = next
      next += 1
      try {
        results[index] = { ok: true, value: await fn(items[index], index, signal) }
      } catch (error) {
        results[index] = { ok: false, error }
      }
    }
  }
  await Promise.all(Array.from({ length: Math.max(1, Math.min(limit, items.length)) }, worker))
  if (signal?.aborted) throw new DOMException('Cancelled', 'AbortError')
  return results
}

export function isAbortError(error: unknown): boolean {
  return (error as { name?: string } | null)?.name === 'AbortError'
}

/**
 * Lazy-route loader: retry a failed dynamic import (e.g. a chunk request interrupted by a network blip) before
 * surfacing the error to the route's error boundary, instead of leaving a blank page.
 */
export async function loadWithRetry<T>(factory: () => Promise<T>, retries = 1, delayMs = 300,
                                       wait: (ms: number) => Promise<void> = (ms) => new Promise((r) => setTimeout(r, ms))): Promise<T> {
  let attempt = 0
  for (;;) {
    try {
      return await factory()
    } catch (error) {
      if (attempt >= retries) throw error
      attempt += 1
      await wait(delayMs * attempt)
    }
  }
}
