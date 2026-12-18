// Phase 9A: the reviewer name is explicit operator input. There is no default and nothing invents one; it is
// remembered locally only for convenience and is NOT authentication (the backend accepts any self-asserted name).
type KV = Pick<Storage, 'getItem' | 'setItem' | 'removeItem'>
const KEY = 'sportsalgo-reviewer-name'

export function loadReviewerName(storage: KV | null): string {
  if (!storage) return ''
  const value = storage.getItem(KEY)
  return typeof value === 'string' ? value : ''
}

export function saveReviewerName(storage: KV | null, name: string): void {
  if (!storage) return
  const trimmed = name.trim()
  if (trimmed) storage.setItem(KEY, trimmed)
  else storage.removeItem(KEY)
}

/** Null when acceptable, otherwise the reason. */
export function reviewerNameProblem(name: string | null | undefined): string | null {
  const value = String(name ?? '').trim()
  if (!value) return 'Reviewer name is required for every human decision.'
  if (value.length < 2) return 'Reviewer name is too short.'
  if (value.length > 120) return 'Reviewer name is too long (max 120 characters).'
  return null
}

export function browserStorage(): KV | null {
  try {
    return typeof window !== 'undefined' && window.localStorage ? window.localStorage : null
  } catch {
    return null
  }
}

/** Returns the trimmed name or throws (callers run inside try/catch that display the message). Never invents one. */
export function requireReviewerName(name: string | null | undefined, role = 'Reviewer'): string {
  const problem = reviewerNameProblem(name)
  if (problem) throw new Error(`${role} name required: enter your name before submitting. Nothing was recorded.`)
  return String(name).trim()
}
