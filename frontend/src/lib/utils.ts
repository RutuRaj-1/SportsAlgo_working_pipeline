import { clsx, type ClassValue } from 'clsx'
import { twMerge } from 'tailwind-merge'

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs))
}

export function formatIsoTimestamp(value?: string | null): string {
  if (!value) return 'Unavailable'
  const d = new Date(value)
  if (Number.isNaN(d.getTime())) return 'Unavailable'
  return d.toLocaleString(undefined, {
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  })
}

export function formatTimeOnly(value?: string | null): string {
  if (!value) return '—'
  const d = new Date(value)
  if (Number.isNaN(d.getTime())) return '—'
  return d.toLocaleTimeString(undefined, {
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  })
}

export function formatDurationSeconds(seconds?: number | null): string {
  if (seconds === undefined || seconds === null || !Number.isFinite(seconds) || seconds <= 0) {
    return 'Unavailable'
  }
  const mins = Math.floor(seconds / 60)
  const rem = Math.round(seconds % 60)
  return mins > 0 ? `${mins}m ${rem}s` : `${rem}s`
}
