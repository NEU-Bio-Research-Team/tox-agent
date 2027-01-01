import { Link } from 'react-router';
import type { Claim } from '../../../shared/api/types';
import { HoverCard, HoverCardContent, HoverCardTrigger } from '../../../shared/ui/hover-card';
import { getDeveloperModeEnabled } from '../../../shared/lib/preferences';
import { artifactPath } from '../hooks/useArtifactSelection';
import { describeLocator } from '../lib/describeLocator';

/** N-3: citation lives at the claim, not the paragraph. A number in the answer
 * opens a card that says where it came from and links to the original result or
 * passage. The technical fields (field path, transform, ids) are shown only to
 * someone who turned on Run Details in Settings. */
export function ClaimChip({ claim, sessionId, index }: { claim: Claim; sessionId: string; index: number }) {
  const technical = getDeveloperModeEnabled();
  // A value that is a machine key (`found`) arrives with its words; the claim itself keeps the
  // raw value the validator checked, which stays in the card below and in Run Details.
  const words = claim.display_value ?? null;
  return (
    <HoverCard openDelay={150}>
      <HoverCardTrigger asChild>
        <button
          type="button"
          title={words ? (claim.rendered_value ?? undefined) : undefined}
          className={`mx-0.5 inline-flex items-center gap-0.5 rounded border-b border-dashed border-brand px-0.5 text-[0.95em] font-medium text-link ${words ? '' : 'font-mono'}`}
        >
          {words ?? claim.rendered_value}
          <sup className="text-[0.65em]">{index + 1}</sup>
        </button>
      </HoverCardTrigger>
      <HoverCardContent className="w-80 space-y-2 bg-surface text-xs">
        <p className="text-sm font-semibold text-ink">Where this number comes from</p>
        {claim.text ? <p className="text-13 leading-snug text-ink-secondary">{claim.text}</p> : null}

        <div className="space-y-1">
          {claim.observation_id && (
            <Link
              to={artifactPath(sessionId, { kind: 'observation', entityId: claim.observation_id, fieldPath: claim.field_path })}
              className="block font-medium text-link underline"
            >
              View the model's original result →
            </Link>
          )}
          {claim.citation_ids.map((evidenceId, i) => (
            <Link key={evidenceId} to={`/s/${sessionId}/evidence/${evidenceId}`} className="block font-medium text-link underline">
              View reference source {claim.citation_ids.length > 1 ? i + 1 : ''} →
            </Link>
          ))}
          {(claim.evidence_spans ?? []).map((span) => (
            <Link
              key={`${span.evidence_id}:${span.locator}`}
              to={artifactPath(sessionId, { kind: 'evidence', entityId: span.evidence_id, locator: span.locator })}
              className="block font-medium text-link underline"
            >
              View excerpt · {describeLocator(span.locator)} →
            </Link>
          ))}
        </div>

        <p className="border-t border-line pt-2 text-success">✓ This number was checked against its source</p>

        {technical ? (
          <dl className="space-y-1 border-t border-line pt-2">
            <Row label="displayed value" value={claim.display_value ?? claim.rendered_value ?? '—'} />
            {claim.display_value ? <Row label="original value" value={claim.rendered_value ?? '—'} /> : null}
            <Row label="type · transformation" value={`${claim.kind} · ${claim.transform}`} />
            {claim.source_value !== undefined && <Row label="source value" value={String(claim.source_value)} />}
            {claim.field_path && <Row label="field_path" value={claim.field_path} wrap />}
            {claim.observation_id && <Row label="observation" value={claim.observation_id} wrap />}
          </dl>
        ) : null}
      </HoverCardContent>
    </HoverCard>
  );
}

function Row({ label, value, wrap }: { label: string; value: string; wrap?: boolean }) {
  return (
    <div className="flex items-baseline justify-between gap-2">
      <dt className="text-ink-tertiary">{label}</dt>
      <dd className={`text-right font-mono text-ink-secondary ${wrap ? 'break-all' : 'truncate'}`}>{value}</dd>
    </div>
  );
}
