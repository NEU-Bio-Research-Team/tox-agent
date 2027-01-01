import { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { getRunLineage, type LineageClaim, type LineageReview, type LineageStage, type RunStageLineage } from '../../../shared/api/endpoints';
import { ERROR_CODE_LABEL, LIMITATION_LABEL } from '../../../shared/lib/labels';
import { getDeveloperModeEnabled } from '../../../shared/lib/preferences';
import { Callout, type Tone } from '../../../shared/ui/callout';
import { StatusPill } from '../../../shared/ui/status-pill';
import { cn } from '../../../shared/ui/utils';
import { NO_CONFIRMED_FACTS } from '../answer/ReleaseBanner';
import { plural } from '../../../shared/lib/plural';

/**
 * The journey of an answer (AG-UI audit, §10.2, §14.2): the first draft, the
 * revisions, the source cross-checks, and what reached the reader. Shown claim by
 * claim, because two things the reader needs to judge cannot be seen in the
 * final answer: which claims a revision dropped or narrowed, and which inputs or
 * caveats are still missing.
 *
 * Everything is read from what the run recorded; nothing is judged again. The text of a
 * draft is reference material, not an answer — the label says so plainly.
 * Policy names, error codes and internal keys appear only in "Technical details".
 */

const PHASE_LABEL: Record<string, string> = {
  initial: 'First draft',
  hard_correction: 'After the format fix',
  semantic_repair: 'After the fix following the source cross-check',
};

const VERDICT_LABEL: Record<string, string> = {
  supported: 'matches the source',
  partially_supported: 'partial match',
  not_supported: 'without supporting source',
  contradicted: 'contradicted by the source',
  cannot_judge: 'not enough basis',
  no_verdict: 'not assessed',
};

const CHANGE: Record<LineageClaim['change'], { label: string; tone: Tone }> = {
  kept: { label: 'Keep as is', tone: 'neutral' },
  reworded: { label: 'Rewritten', tone: 'info' },
  removed: { label: 'Dropped', tone: 'warning' },
  added: { label: 'Newly added', tone: 'success' },
};

export function StageLineage({ sessionId, runId }: { sessionId: string; runId: string }) {
  const query = useQuery({
    queryKey: ['run-lineage', sessionId, runId],
    queryFn: () => getRunLineage(sessionId, runId),
  });
  if (query.isLoading) {
    return <p className="text-xs text-ink-tertiary">Loading the journey…</p>;
  }
  if (query.isError || !query.data) {
    return <p className="text-xs text-danger">Could not load the journey of the answer.</p>;
  }
  return <LineageBody lineage={query.data} />;
}

export function LineageBody({ lineage }: { lineage: RunStageLineage }) {
  const technical = getDeveloperModeEnabled();
  if (!lineage.recorded) {
    return (
      <p className="text-xs text-ink-secondary">
        This answer was created before the system recorded the check, so it is unclear whether it was cross-checked against sources.
      </p>
    );
  }
  return (
    <section className="space-y-4 text-xs" aria-label="Journey of the answer">
      <ol className="space-y-2" aria-label="Drafts in order">
        {lineage.stages.map((stage) => <StageRow key={stage.index} stage={stage} technical={technical} />)}
        {lineage.stages.length === 0 && <li className="text-ink-tertiary">No draft has been recorded yet.</li>}
      </ol>

      {lineage.reviews.map((review) => <ReviewRound key={review.round} review={review} technical={technical} />)}

      {lineage.claims.length > 0 && (
        <div className="space-y-1.5">
          <p className="font-semibold text-ink">Each claim, from the draft to the version you read</p>
          <ul className="space-y-2" aria-label="Journey of each claim">
            {lineage.claims.map((claim) => <ClaimRow key={claim.key} claim={claim} technical={technical} />)}
          </ul>
          {lineage.repair?.removal_only === true && (
            <p className="text-warning">
              The revision only dropped claims, it did not rewrite: accuracy may rise but required information may have been lost.
            </p>
          )}
        </div>
      )}

      <Missing lineage={lineage} />

      <details className="rounded-lg border border-line bg-canvas-subtle px-3 py-2">
        <summary className="cursor-pointer font-medium text-ink-secondary">Technical details</summary>
        <dl className="mt-2 space-y-1 font-mono text-ink-secondary">
          <div className="flex justify-between gap-3"><dt>release policy</dt><dd className="text-right">{lineage.release_policy}</dd></div>
          <div className="flex justify-between gap-3"><dt>result</dt><dd className="text-right">{lineage.disposition ?? 'not recorded'}</dd></div>
          <div className="flex justify-between gap-3"><dt>cross-check</dt><dd className="text-right">{lineage.review_status ?? 'not recorded'}</dd></div>
          {lineage.execution_outcome && lineage.execution_outcome !== 'completed' ? (
            <div className="flex justify-between gap-3"><dt>execution</dt><dd className="text-right">{lineage.execution_outcome}</dd></div>
          ) : null}
        </dl>
      </details>
    </section>
  );
}

function StageRow({ stage, technical }: { stage: LineageStage; technical: boolean }) {
  const [open, setOpen] = useState(false);
  return (
    <li className="rounded-xl border border-line bg-card p-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <p className="text-ink">
          <span className="font-semibold">{PHASE_LABEL[stage.phase] ?? 'Draft'}</span>
          <span className="text-ink-secondary">
            {' · '}{stage.hard_valid ? 'valid format' : 'invalid format'}
            {' · '}{plural(stage.claim_count, 'claim')}
          </span>
        </p>
        {stage.is_public ? (
          <StatusPill tone="success">is the answer you are seeing</StatusPill>
        ) : (
          <StatusPill tone="neutral">for reference only</StatusPill>
        )}
      </div>
      {technical && stage.violation_codes.length > 0 && (
        <p className="mt-1 font-mono text-warning">{stage.violation_codes.join(', ')}</p>
      )}
      {stage.answer_markdown && (
        <>
          <button type="button" onClick={() => setOpen((value) => !value)} aria-expanded={open} className="mt-1.5 text-link underline">
            {open ? 'Hide content' : 'View the content of this version'}
          </button>
          {open && (
            <div className="mt-1.5 space-y-1">
              {!stage.is_public && (
                <p className="italic text-ink-tertiary">Draft, for reference only — not a published answer.</p>
              )}
              <p className="whitespace-pre-wrap text-ink-secondary">{stage.answer_markdown}</p>
            </div>
          )}
        </>
      )}
    </li>
  );
}

function ReviewRound({ review, technical }: { review: LineageReview; technical: boolean }) {
  const counts = Object.entries(review.counts).map(([verdict, n]) => `${n} ${VERDICT_LABEL[verdict] ?? verdict}`);
  return (
    <div className="space-y-1.5">
      <p className="font-semibold text-ink">
        Source cross-check, pass {review.round} ({review.phase === 'review_final' ? 'after the fix' : 'first pass'})
        <span className="font-normal text-ink-secondary">
          {' · '}{review.status === 'completed' ? counts.join(', ') || 'not assessed yet' : 'not finished'}
        </span>
      </p>
      {review.verdicts.length > 0 && (
        <ul className="space-y-1">
          {review.verdicts.map((verdict, index) => (
            <li key={`${verdict.claim_id}-${index}`} className="text-ink-secondary">
              <span className={verdict.verdict === 'supported' ? 'font-medium text-success' : 'font-medium text-warning'}>
                {VERDICT_LABEL[verdict.verdict ?? ''] ?? verdict.verdict}
              </span>
              {technical ? <span className="font-mono text-ink-tertiary"> · {verdict.key ?? verdict.claim_id}</span> : null}
              {verdict.reason ? `: ${verdict.reason}` : ''}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

function ClaimRow({ claim, technical }: { claim: LineageClaim; technical: boolean }) {
  const change = CHANGE[claim.change];
  return (
    <li className="rounded-xl border border-line bg-card p-3">
      <div className="mb-1.5 flex flex-wrap items-center gap-2">
        <StatusPill tone={change.tone}>{change.label}</StatusPill>
        {claim.verdicts.length > 0 && (
          <span className="text-ink-tertiary">
            {claim.verdicts.map((v) => `pass ${String(v.round)}: ${VERDICT_LABEL[String(v.verdict)] ?? String(v.verdict)}`).join('; ')}
          </span>
        )}
        {technical ? <span className="font-mono text-ink-tertiary">{claim.key}</span> : null}
      </div>
      {claim.change === 'reworded' ? (
        <>
          <p className="text-ink-tertiary line-through">{claim.candidate_text}</p>
          <p className="text-ink">{claim.final_text}</p>
        </>
      ) : (
        <p className={cn(claim.change === 'removed' ? 'text-ink-tertiary line-through' : 'text-ink')}>
          {claim.final_text ?? claim.candidate_text}
        </p>
      )}
    </li>
  );
}

function Missing({ lineage }: { lineage: RunStageLineage }) {
  const missing = lineage.missing;
  const noFacts = lineage.disposition === 'partial_facts' && missing.confirmed_fact_count === 0;
  const lost = missing.lost_limitation_codes.map((code) => (LIMITATION_LABEL as Record<string, string>)[code] ?? code);
  const lines = [
    missing.needed_inputs.length > 0 && `Still needed: ${missing.needed_inputs.join('; ')}`,
    missing.unresolved_claim_ids.length > 0 && `${plural(missing.unresolved_claim_ids.length, 'claim')} still without source support`,
    lost.length > 0 && `The revision lost a caveat: ${lost.join(' ')}`,
    missing.failure_code && `Stopped because: ${ERROR_CODE_LABEL[missing.failure_code] ?? 'a system error'}`,
  ].filter(Boolean) as string[];
  if (!noFacts && lines.length === 0 && !missing.reason) return null;
  return (
    <Callout tone="warning" title={noFacts ? NO_CONFIRMED_FACTS : 'What you do not get, and why'} className="text-xs">
      {missing.reason && <p className="text-ink-secondary">{missing.reason}</p>}
      {lines.map((line) => <p key={line} className="text-ink-secondary">{line}</p>)}
    </Callout>
  );
}
