// Phase 9B: lightweight accessible horizontal bar list (no chart library). One series, one hue; values are text in
// the normal ink beside the bar; each bar has a hover title; a table view is always available.
import React, { useState } from 'react'
import { barRows } from '../../lib/analyticsModel'

export function BarList({ title, rows, labels = {}, total, unit = 'tracklets', note, emptyText = 'No data recorded.' }: {
  title: string
  rows: Array<{ key: string; count: number }>
  labels?: Record<string, string>
  total?: number | null
  unit?: string
  note?: React.ReactNode
  emptyText?: string
}) {
  const [table, setTable] = useState(false)
  const bars = barRows(rows, labels, total)
  return (
    <figure className="space-y-1.5" aria-label={title}>
      <figcaption className="flex items-center justify-between gap-2">
        <span className="text-xs font-semibold text-slate-200">{title}</span>
        {bars.length > 0 && (
          <button type="button" className="text-[10px] text-slate-400 underline hover:text-slate-200" aria-pressed={table} onClick={() => setTable(!table)}>
            {table ? 'Show bars' : 'Show table'}
          </button>
        )}
      </figcaption>
      {bars.length === 0 ? <p className="text-[11px] text-slate-500">{emptyText}</p> : table ? (
        <table className="w-full text-[11px] text-slate-300">
          <thead><tr className="text-slate-500"><th className="text-left font-normal">Category</th><th className="text-right font-normal">{unit}</th><th className="text-right font-normal">share</th></tr></thead>
          <tbody>{bars.map((b) => (
            <tr key={b.key} className="border-t border-slate-800"><td className="py-0.5">{b.label}{b.label !== b.key && <span className="text-slate-500"> ({b.key})</span>}</td>
              <td className="text-right tabular-nums">{b.count}</td><td className="text-right tabular-nums">{b.share === null ? '—' : `${b.share}%`}</td></tr>
          ))}</tbody>
        </table>
      ) : (
        <ul className="space-y-1">
          {bars.map((b) => (
            <li key={b.key} className="grid grid-cols-[minmax(0,11rem)_1fr_auto] items-center gap-2 text-[11px]"
              title={`${b.label}: ${b.count} ${unit}${b.share !== null ? ` (${b.share}%)` : ''}`}>
              <span className="truncate text-slate-300">{b.label}</span>
              <span className="h-2.5 bg-slate-800/60 rounded-sm overflow-hidden" aria-hidden>
                <span className="block h-full rounded-r bg-sky-400" style={{ width: `${Math.max(b.count ? 1.5 : 0, b.fraction * 100)}%` }} />
              </span>
              <span className="tabular-nums text-slate-200">{b.count}{b.share !== null && <span className="text-slate-500"> · {b.share}%</span>}</span>
            </li>
          ))}
        </ul>
      )}
      {note && <p className="text-[10px] text-slate-500">{note}</p>}
    </figure>
  )
}
