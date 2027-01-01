import { useQuery } from '@tanstack/react-query';
import { getRunDossier } from '../../../shared/api/endpoints';
import type { HypothesisStatus } from '../../../shared/api/types';
import { basisNote } from '../lib/trustedConclusion';
import { plural } from '../../../shared/lib/plural';

/**
 * The decision dossier under a decision-support answer (W9-05, RETHINK
 * §4.4 step 3). The answer is one view of the run's dossier; this block is the
 * compact other half: which hypotheses the turn weighed and where they stand,
 * what the case can and cannot say, and what would change it. The full record
 * is on the investigation board.
 */

const STATUS_LABEL: Record<HypothesisStatus, string> = {
  open: 'open',
  supported: 'supported',
  weakened: 'weakened',
  refuted: 'refuted',
  unresolvable: 'cannot be resolved yet',
};

export function DossierBlock({ sessionId, runId }: { sessionId: string; runId: string }) {
  const dossier = useQuery({
    queryKey: ['dossier', sessionId, runId],
    queryFn: () => getRunDossier(sessionId, runId),
    staleTime: Infinity, // a run's dossier is written once and never changes
  });
  if (dossier.isLoading || dossier.isError || !dossier.data) return null;
  const d = dossier.data;
  // The conclusion shown is the one the server says the case may be told to
  // hold (published, or the last published one); never the run's own proposal.
  const trusted = d.trusted_conclusion;
  const note = basisNote(trusted);
  const empty = d.hypotheses.length === 0 && trusted.can_say.length === 0
    && trusted.cannot_say.length === 0 && !trusted.unpublished_proposal_present;
  if (empty) return null;
  const blocking = d.open_uncertainties.filter((u) => u.severity === 'blocking').length;

  return (
    <section aria-label="Decision case file" className="mt-3 space-y-2 rounded-xl bg-surface-muted p-3 text-xs text-ink">
      <p className="font-semibold uppercase tracking-wide text-ink-tertiary">Decision case file</p>
      {d.hypotheses.length > 0 && (
        <ul className="space-y-1">
          {d.hypotheses.map((h) => (
            <li key={h.id}>
              <span className="font-medium">{h.id}</span> {h.statement}{' '}
              <span style={{ color: 'var(--ink-secondary)' }}>
                ({STATUS_LABEL[h.status] ?? h.status}; supporting {h.evidence_for.length}, counter-evidence {h.evidence_against.length})
              </span>
            </li>
          ))}
        </ul>
      )}
      {note && <p data-testid="conclusion-basis" style={{ color: 'var(--ink-secondary)' }}>{note}</p>}
      {trusted.can_say.length > 0 && (
        <div>
          <p className="font-medium">Can be said</p>
          <ul className="list-disc pl-4">
            {trusted.can_say.map((line, index) => (
              <li key={index}>{line.text} <span style={{ color: 'var(--ink-tertiary)' }}>({plural((line.sources ?? line.evidence_ids ?? []).length, 'source')})</span></li>
            ))}
          </ul>
        </div>
      )}
      {trusted.cannot_say.length > 0 && (
        <div>
          <p className="font-medium">Cannot be said yet</p>
          <ul className="list-disc pl-4">{trusted.cannot_say.map((line, index) => <li key={index}>{line}</li>)}</ul>
        </div>
      )}
      {trusted.what_would_change.length > 0 && (
        <div>
          <p className="font-medium">What would change the assessment</p>
          <ul className="list-disc pl-4">{trusted.what_would_change.map((line, index) => <li key={index}>{line}</li>)}</ul>
        </div>
      )}
      <p style={{ color: 'var(--ink-tertiary)' }}>
        {plural(d.open_uncertainties.length, 'unknown')}{blocking ? ` (${blocking} ${blocking === 1 ? 'blocks' : 'block'} the conclusion)` : ''}
        {' · '}has direct independent evidence: {d.coverage.with_independent_direct_evidence}/{d.coverage.hypotheses}
        {!d.data_scope.external_search ? ' · internal data only' : ''}
        {' · '}see the full view in the Investigation tab
      </p>
    </section>
  );
}
