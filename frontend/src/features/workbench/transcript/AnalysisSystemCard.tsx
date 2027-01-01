import { Link } from 'react-router';
import { CheckCircle2, Loader2, XCircle } from 'lucide-react';
import type { RunProjection } from '../../../shared/api/types';
import { ERROR_CODE_LABEL } from '../../../shared/lib/labels';

/** Lane D produces no assistant message (E2E doc section 1) — the only
 * visible trace of an `analysis`/`analysis_batch` run in the transcript is
 * this card. Without it, submitting a SMILES for analysis would look like
 * nothing happened. `analysisId` is only known once `analysis.created` has
 * actually landed (run completed); earlier statuses have nothing to link to
 * yet. */
export function AnalysisSystemCard({
  sessionId,
  run,
  analysisId,
}: {
  sessionId: string;
  run: RunProjection;
  analysisId?: string;
}) {
  const isStructureRecognition = run.intent === 'structure_recognition';
  const durationMs =
    run.started_at && run.ended_at
      ? new Date(run.ended_at).getTime() - new Date(run.started_at).getTime()
      : null;

  if (run.status === 'failed') {
    return (
      <div id={`run-anchor-${run.run_id}`} className="my-2 flex items-center gap-2 rounded-lg px-3 py-2 text-xs bg-surface-muted" role="status" aria-live="polite" aria-atomic="true">
        <XCircle className="h-3.5 w-3.5 shrink-0 text-danger" />
        <span style={{ color: 'var(--ink-secondary)' }}>
          {isStructureRecognition ? 'Structure recognition/analysis failed' : 'The analysis failed'} — {run.failure_code ? (ERROR_CODE_LABEL[run.failure_code] ?? run.failure_code) : 'unknown error'}
        </span>
      </div>
    );
  }

  if (run.status === 'cancelled') {
    return (
      <div id={`run-anchor-${run.run_id}`} className="my-2 flex items-center gap-2 rounded-lg px-3 py-2 text-xs bg-surface-muted" role="status" aria-live="polite" aria-atomic="true">
        <XCircle className="h-3.5 w-3.5 shrink-0 text-ink-tertiary" />
        <span style={{ color: 'var(--ink-secondary)' }}>{isStructureRecognition ? 'Structure recognition was cancelled' : 'The analysis was cancelled'}</span>
      </div>
    );
  }

  if (run.status === 'completed') {
    const label = (
      <span style={{ color: 'var(--ink-secondary)' }}>
        {isStructureRecognition ? 'Recognised and created an analysis' : 'Analysis created'}{durationMs !== null ? ` · ${durationMs} ms` : ''} — see the right-hand column
      </span>
    );
    return analysisId ? (
      <Link
        id={`run-anchor-${run.run_id}`}
        to={`/s/${sessionId}/analyses/${analysisId}`}
        className="my-2 flex items-center gap-2 rounded-lg px-3 py-2 text-xs hover:opacity-80"
        style={{ backgroundColor: 'var(--surface-muted)' }}
      >
        <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-success" />
        {label}
      </Link>
    ) : (
      <div id={`run-anchor-${run.run_id}`} className="my-2 flex items-center gap-2 rounded-lg px-3 py-2 text-xs bg-surface-muted" role="status" aria-live="polite" aria-atomic="true">
        <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-success" />
        {label}
      </div>
    );
  }

  return (
    <div className="my-2 flex items-center gap-2 rounded-lg px-3 py-2 text-xs bg-surface-muted" role="status" aria-live="polite" aria-atomic="true">
      <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin text-link" />
      <span style={{ color: 'var(--ink-secondary)' }}>
        {isStructureRecognition
          ? run.status === 'queued'
            ? 'Recognising the structure from the image…'
            : 'Analysing the recognised SMILES…'
          : 'Running the prediction model…'}
      </span>
    </div>
  );
}
