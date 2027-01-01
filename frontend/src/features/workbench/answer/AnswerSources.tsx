import { useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Link } from 'react-router';
import { checkSourceStatus, createAnswerFigure, listAllEvidence, listKnowledgeAssets } from '../../../shared/api/endpoints';
import { citedEvidenceOrder } from '../lib/answerMarkdown';
import type { Claim, EvidenceRecordView } from '../../../shared/api/types';

/**
 * The literature an answer cites, listed under the answer (K11 S3 / K08).
 *
 * Citations were reachable only by hovering a claim chip, and a chip only
 * exists where `linkifyClaims` could anchor a `rendered_value` in the prose.
 * `scientific`, `limitation` and `recommendation` claims are not field-backed,
 * so they have no rendered value and never became chips — which meant a claim
 * whose entire basis was a cited paper displayed its citation nowhere. The one
 * kind of claim a reader most needs a source for was the one that showed none.
 *
 * Built from `claim.citation_ids`, never from the prose: a source appears here
 * because the answer record says a claim cites it, not because something
 * matched text. An id whose record cannot be loaded is shown as an unresolved
 * id rather than dropped — a citation that silently disappears is worse than
 * one that admits it could not be read.
 */
export function AnswerSources({
  claims,
  sessionId,
  answerId,
}: {
  claims: Claim[];
  sessionId: string;
  /** Given, a cited paper whose figures the packs hold offers them: "Figure from the paper". */
  answerId?: string;
}) {
  // Ordered by first appearance, so the numbering matches reading order (and
  // the "[n]" numberEvidenceMarkers writes into the prose).
  const citedIds = citedEvidenceOrder(claims);

  const query = useQuery({
    queryKey: ['evidence', sessionId, 'accepted'],
    queryFn: () => listAllEvidence(sessionId, { status: 'accepted' }),
    enabled: citedIds.length > 0,
  });

  if (citedIds.length === 0) return null;

  const byId = new Map<string, EvidenceRecordView>(
    (query.data ?? []).map((record) => [record.evidence_id, record]),
  );

  return (
    <section
      className="space-y-1.5 border-t pt-3"
      aria-labelledby="answer-sources-heading"
      style={{ borderColor: 'var(--line)' }}
    >
      <h3
        id="answer-sources-heading"
        className="text-xs font-semibold"
        style={{ color: 'var(--ink)' }}
      >
        Cited sources ({citedIds.length})
      </h3>
      {query.isLoading && (
        <p className="text-xs text-ink-secondary">
          Loading sources…
        </p>
      )}
      <ol className="space-y-1">
        {citedIds.map((evidenceId, index) => {
          const record = byId.get(evidenceId);
          return (
            <li key={evidenceId} className="text-xs text-ink-secondary">
              <span style={{ color: 'var(--ink-tertiary)' }}>[{index + 1}]</span>{' '}
              <Link
                to={`/s/${sessionId}/evidence/${evidenceId}`}
                className="font-medium underline"
                style={{ color: 'var(--link)' }}
              >
                {/* The record's own title, never a title composed here. When
                    it cannot be loaded the id is shown: a citation that
                    disappears quietly is worse than one that says so. */}
                {record ? record.title : `evidence ${evidenceId}`}
              </Link>
              {record && (
                <span>
                  {record.published_at ? ` · ${record.published_at.slice(0, 4)}` : ''}
                  {` · ${record.provider}`}
                </span>
              )}
              {record && <BackgroundNote record={record} />}
              {record && record.identifier?.doi && <StatusCheck sessionId={sessionId} evidenceId={evidenceId} />}
              {record && answerId && record.identifier?.pmid && (
                <SourceFigures sessionId={sessionId} answerId={answerId} pmid={record.identifier.pmid} />
              )}
              {!record && !query.isLoading && (
                <span className="ml-1 italic text-ink-tertiary">
                  (record could not be read)
                </span>
              )}
            </li>
          );
        })}
      </ol>
    </section>
  );
}

type KnowledgeFacts = {
  pack_id?: string; pack_approved?: boolean; kind?: string; scope_note?: string;
};

const KIND_LABEL: Record<string, string> = {
  general_principle: 'general principle',
  model_documentation: 'model documentation',
  direct_measurement: 'measurement record on the compound itself',
  same_subject_context: 'context about the compound itself',
  analogue: 'similar compound',
};

/** A passage from a reviewed knowledge pack says what it is and what it is not: a background
 * source explains what an assay or method can show; it is never this compound's measurement. */
function BackgroundNote({ record }: { record: EvidenceRecordView }) {
  const facts = (record.normalized_facts as { knowledge?: KnowledgeFacts } | undefined)?.knowledge;
  if (record.provider !== 'knowledge_pack' || !facts) return null;
  const background = facts.kind !== 'direct_measurement';
  return (
    <span data-testid="background-note" className="block text-2xs text-ink-tertiary">
      Background documents · pack {facts.pack_id}{facts.pack_approved ? '' : ' (not yet reviewed by the science team)'}
      {' · '}{KIND_LABEL[facts.kind ?? ''] ?? facts.kind}
      {background ? ' — not a measurement of this compound' : ''}
    </span>
  );
}

const MODE_LABEL: Record<string, string> = {
  embed: 'can be shown', link_only: 'link only', unavailable: 'none',
};

/**
 * "Figure from the paper": the figures the packs hold for a cited paper, found by its own id and the
 * figure's own label. Each says how it may be shown; asking for one adds it under the answer.
 */
function SourceFigures({ sessionId, answerId, pmid }: { sessionId: string; answerId: string; pmid: string }) {
  const [open, setOpen] = useState(false);
  const client = useQueryClient();
  const query = useQuery({
    queryKey: ['knowledge-assets', pmid],
    queryFn: () => listKnowledgeAssets({ pmid }),
    enabled: open,
    staleTime: Infinity,
  });
  const add = useMutation({
    mutationFn: (assetRef: string) => createAnswerFigure(sessionId, answerId, { kind: 'source_figure', spec: { asset_ref: assetRef } }),
    onSuccess: () => client.invalidateQueries({ queryKey: ['answer-visuals', sessionId, answerId] }),
  });
  return (
    <details className="mt-0.5 print:hidden" onToggle={(event) => setOpen((event.currentTarget as HTMLDetailsElement).open)}>
      <summary className="cursor-pointer select-none text-2xs text-link underline">Figure from the paper</summary>
      {open && (
        <ul className="mt-1 space-y-1" data-testid="source-figure-list">
          {(query.data?.assets ?? []).map((asset) => (
            <li key={asset.asset_ref}>
              {asset.label} <span className="text-ink-tertiary">({MODE_LABEL[asset.display.mode] ?? asset.display.mode})</span>{' '}
              <button type="button" className="font-medium text-link underline" onClick={() => add.mutate(asset.asset_ref)}>
                Open below the answer
              </button>
            </li>
          ))}
          {query.data && query.data.assets.length === 0 && (
            <li className="text-ink-tertiary">This paper has no figure in the store yet.</li>
          )}
          {add.isError && <li className="text-danger" role="alert">Could not open this figure.</li>}
        </ul>
      )}
    </details>
  );
}

const STATE_TONE: Record<string, string> = {
  retracted: 'text-danger', partially_retracted: 'text-danger', expression_of_concern: 'text-danger',
};

/**
 * "Has it been corrected or retracted?": asks for the notices that name the paper's DOI. "No notice found" is
 * said as that, never as "nothing is wrong", and an outage is said as an outage.
 */
function StatusCheck({ sessionId, evidenceId }: { sessionId: string; evidenceId: string }) {
  const client = useQueryClient();
  const check = useMutation({
    mutationFn: () => checkSourceStatus(sessionId, evidenceId),
    onSuccess: (result) => {
      if (result.record_rejected) void client.invalidateQueries({ queryKey: ['evidence', sessionId] });
    },
  });
  const result = check.data;
  return (
    <span className="block print:hidden" data-testid="status-check">
      <button type="button" className="text-2xs font-medium text-link underline" disabled={check.isPending}
        onClick={() => check.mutate()}>
        {check.isPending ? 'Checking…' : 'Check for corrections / retractions'}
      </button>
      {check.isError && <span className="ml-1 text-2xs text-danger" role="alert">Could not check (this channel may not be enabled).</span>}
      {result && (
        <span className={`ml-1 text-2xs ${STATE_TONE[result.state] ?? 'text-ink-secondary'}`} data-testid="status-result">
          {result.label}
          {result.record_rejected ? ' The record has been removed from new answers.' : ''}
          {result.affected_claims.length > 0 ? ` ${result.affected_claims.length} ${result.affected_claims.length === 1 ? 'claim relying on this source needs' : 'claims relying on this source need'} to be reviewed again.` : ''}
        </span>
      )}
    </span>
  );
}
