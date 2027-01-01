import { CheckCircle2, Loader2, XCircle } from 'lucide-react';
import type { RunDetail } from '../../../shared/api/types';
import { RUN_STATUS_LABEL } from '../../../shared/lib/labels';

function msBetween(a: string, b: string): number {
  return new Date(b).getTime() - new Date(a).getTime();
}

export function RunTimelineTab({ run }: { run: RunDetail }) {
  const anchor = run.started_at ?? run.created_at;
  const end = run.ended_at ?? new Date().toISOString();
  const totalMs = Math.max(msBetween(anchor, end), 1);
  const hasTimestamps = run.tool_calls.every((call) => call.started_at);

  const totalToolMs = run.tool_calls.reduce((sum, call) => sum + (call.duration_ms ?? 0), 0);
  const thinkingPct = totalMs > 0 ? Math.max(0, ((totalMs - totalToolMs) / totalMs) * 100) : 0;

  return (
    <div className="space-y-4">
      <div
        className="rounded-lg p-3 text-xs"
        style={{ backgroundColor: 'var(--surface-muted)', color: 'var(--ink-secondary)' }}
      >
        {(totalMs / 1000).toFixed(1)}s total · {totalToolMs}ms in tools · {thinkingPct.toFixed(2)}% is the model/runtime processing
      </div>

      {!hasTimestamps && (
        <p className="text-xs italic text-ink-tertiary">
          This run has no complete tool-call timeline — the order below is correct, but the length proportions may be inaccurate.
        </p>
      )}

      <div className="space-y-2">
        {run.tool_calls.map((call) => {
          const offsetPct = call.started_at ? (msBetween(anchor, call.started_at) / totalMs) * 100 : 0;
          const widthPct = call.duration_ms ? Math.max((call.duration_ms / totalMs) * 100, 0.5) : 1;
          const icon =
            call.status === 'completed' ? (
              <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-success" />
            ) : call.status === 'error' || call.status === 'denied' ? (
              <XCircle className="h-3.5 w-3.5 shrink-0 text-danger" />
            ) : (
              <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin text-link" />
            );

          return (
            <div key={call.call_id} className="space-y-1">
              <div className="flex items-center justify-between text-xs">
                <span className="flex items-center gap-1.5 font-mono text-ink">
                  {icon}
                  {call.tool_name}
                  {call.error_code && <span style={{ color: 'var(--danger)' }}>· {call.error_code}</span>}
                </span>
                <span style={{ color: 'var(--ink-tertiary)' }}>{call.duration_ms ?? '—'}ms</span>
              </div>
              <div className="relative h-1.5 w-full rounded-full" style={{ backgroundColor: 'var(--line)' }}>
                <div
                  className="absolute h-full rounded-full"
                  style={{ left: `${offsetPct}%`, width: `${widthPct}%`, backgroundColor: 'var(--brand)' }}
                />
              </div>
            </div>
          );
        })}
        {run.tool_calls.length === 0 && (
          <p className="text-xs text-ink-tertiary">
            No tool calls yet.
          </p>
        )}
      </div>

      <p className="border-t pt-2 text-xs text-ink-tertiary">
        {RUN_STATUS_LABEL[run.status]} · deadline {new Date(run.deadline_at).toLocaleString('en-GB')}
      </p>
    </div>
  );
}
