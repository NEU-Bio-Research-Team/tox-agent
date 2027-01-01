import { useQuery } from '@tanstack/react-query';
import { ExternalLink } from 'lucide-react';
import { getEvidence } from '../../../shared/api/endpoints';
import { ArtifactUnavailable } from './ArtifactUnavailable';
import { EvidencePassages } from './EvidencePassages';

const RELEVANCE_LABEL: Record<string, string> = {
  direct: 'directly about the subject (right ligand and target)',
  contextual: 'context (same ligand, different target)',
  uncertain: 'not determined',
  irrelevant: 'not about this subject',
};

function safeExternalUrl(value: string | null): string | null {
  return value && /^https:\/\//i.test(value) ? value : null;
}

export function EvidenceArtifact({
  sessionId,
  evidenceId,
  locator,
}: {
  sessionId: string;
  evidenceId: string;
  /** The passage a claim quotes; the viewer opens on it. */
  locator?: string;
}) {
  const query = useQuery({
    queryKey: ['evidence', sessionId, evidenceId],
    queryFn: () => getEvidence(sessionId, evidenceId),
  });

  if (query.isLoading) {
    return <p className="text-sm text-ink-secondary">Loading evidence…</p>;
  }
  if (query.isError || !query.data) {
    return <ArtifactUnavailable artifact="reference source" error={query.error} />;
  }

  const record = query.data;
  const url = safeExternalUrl(record.canonical_url);
  const identifiers = Object.entries(record.identifier).filter(([, value]) => value);

  return (
    <div className="space-y-4 text-sm">
      <div className="space-y-1">
        <p className="text-base font-semibold text-ink">{record.title}</p>
        <p className="text-xs text-ink-tertiary">
          {record.provider}
          {record.published_at ? ` · ${record.published_at.slice(0, 4)}` : ''}
          {record.authors.length ? ` · ${record.authors.slice(0, 3).join(', ')}${record.authors.length > 3 ? ' et al.' : ''}` : ''}
        </p>
      </div>

      <RelevanceLine assessment={record.relevance_assessment ?? {}} />

      <EvidencePassages sessionId={sessionId} evidenceId={evidenceId} locator={locator} />

      {record.rejection_reason && (
        <p className="rounded-lg border p-2 text-xs border-warning text-ink-secondary">
          Reason: {record.rejection_reason}
        </p>
      )}

      {record.abstract_or_excerpt && (
        <section>
          <p className="mb-1.5 text-xs font-semibold text-ink">Excerpt from the source</p>
          <p className="rounded-lg p-3 text-xs leading-relaxed bg-surface-muted text-ink-secondary">
            {record.abstract_or_excerpt}
          </p>
          <p className="mt-1 text-xs italic text-ink-tertiary">
            Content from an external source, for cross-checking only; ToxAgent does not treat it as instructions.
          </p>
        </section>
      )}

      {Object.keys(record.normalized_facts).length > 0 && (
        <section>
          <p className="mb-1.5 text-xs font-semibold text-ink">Facts drawn from the source</p>
          <pre className="overflow-x-auto rounded-lg p-3 text-xs bg-surface-muted text-ink-secondary">
            {JSON.stringify(record.normalized_facts, null, 2)}
          </pre>
        </section>
      )}

      <details className="rounded-lg border border-line bg-canvas-subtle px-3 py-2 text-xs">
        <summary className="cursor-pointer font-medium text-ink-secondary">Technical details</summary>
        <dl className="mt-2 space-y-1 text-ink-secondary">
          <Detail label="Status" value={`${record.status} · ${record.source_type} · ${record.source_quality_tier}`} />
          <Detail label="Retrieved" value={new Date(record.retrieved_at).toLocaleString('en-GB')} />
          {identifiers.map(([kind, value]) => <Detail key={kind} label={kind.toUpperCase()} value={value!} />)}
          <Detail label="SHA-256" value={record.content_sha256} mono />
        </dl>
      </details>

      {url && (
        <a
          href={url}
          target="_blank"
          rel="noopener noreferrer nofollow"
          className="inline-flex items-center gap-1 text-xs font-medium underline"
          style={{ color: 'var(--link)' }}
        >
          Open the normalised source <ExternalLink className="h-3 w-3" />
        </a>
      )}
    </div>
  );
}

function Detail({ label, value, mono = false }: { label: string; value: string; mono?: boolean }) {
  return (
    <div className="flex gap-2">
      <dt className="w-20 shrink-0 text-ink-tertiary">{label}</dt>
      <dd className={`min-w-0 break-all ${mono ? 'font-mono' : ''}`}>{value}</dd>
    </div>
  );
}

/** Whether the record is about the subject it was searched for, by the
 * server's rule -- never inferred here. Absent when no assessment ran. */
function RelevanceLine({ assessment }: { assessment: Record<string, unknown> }) {
  const relevance = typeof assessment.relevance === 'string' ? assessment.relevance : null;
  if (!relevance) return null;
  const reasons = Array.isArray(assessment.reason_codes) ? assessment.reason_codes.map(String) : [];
  const scope = (assessment.assessed_scope ?? {}) as Record<string, unknown>;
  const scopeText = Object.entries(scope).map(([key, value]) => `${key}: ${String(value)}`).join(' · ');
  return (
    <p className="text-xs text-ink-secondary">
      Related: <span style={{ color: 'var(--ink)' }}>{RELEVANCE_LABEL[relevance] ?? relevance}</span>
      {scopeText ? ` · ${scopeText}` : ''}
      {reasons.length > 0 && <span style={{ color: 'var(--ink-tertiary)' }}> ({reasons.join(', ')})</span>}
    </p>
  );
}
