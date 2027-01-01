import { useState } from 'react';
import { Link } from 'react-router';
import { useQuery } from '@tanstack/react-query';
import { getEvidencePassages, type EvidencePassagesView, type PassageTable } from '../../../shared/api/endpoints';
import { artifactPath } from '../hooks/useArtifactSelection';
import { PassageCompare } from './PassageCompare';
import { plural } from '../../../shared/lib/plural';

/**
 * Checking a citation against the source passage it names (AG-UI, §10.2): the
 * full-text access status, the passage at `locator` and — for a table row — the
 * table around it: caption, header row, cells, the cited cell. Values are shown
 * verbatim: a `<`/`>` in a cell is part of the value, the unit lives in the
 * header; the client does not parse or infer anything from them.
 *
 * "Could not be read" (the provider answered with no full text) and "not read" are
 * two different states and have different words.
 */
export function EvidencePassages({
  sessionId,
  evidenceId,
  locator,
}: {
  sessionId: string;
  evidenceId: string;
  locator?: string;
}) {
  const query = useQuery({
    queryKey: ['evidence-passages', sessionId, evidenceId, locator ?? null],
    queryFn: () => getEvidencePassages(sessionId, evidenceId, locator),
  });

  if (query.isLoading) {
    return <p className="text-xs text-ink-tertiary">Loading source passages…</p>;
  }
  if (query.isError || !query.data) {
    return <p className="text-xs text-danger">Could not load the source passages.</p>;
  }
  const view = query.data;
  return (
    <section className="space-y-3" aria-label="Source passage">
      <AccessState view={view} />
      {view.measurement && <Measurement measurement={view.measurement} />}
      {view.focus && <Focus view={view} sessionId={sessionId} />}
      {!view.focus && view.passages.length > 0 && (
        <Outline view={view} sessionId={sessionId} />
      )}
    </section>
  );
}

function AccessState({ view }: { view: EvidencePassagesView }) {
  const { access } = view;
  const provenance = access.provenance as Record<string, unknown>;
  if (access.state === 'access_failed') {
    return (
      <div className="rounded-lg border p-2 text-xs border-warning" role="status">
        <p className="font-semibold text-warning">Could not read the full text</p>
        <p style={{ color: 'var(--ink-secondary)' }}>
          The provider answered: {access.reason ?? 'no reason given'}. This is an answer about literature, not a connection error; a number that appears only in this paper's table has not been verified.
        </p>
      </div>
    );
  }
  if (access.state === 'not_read') {
    return (
      <p className="rounded-lg border p-2 text-xs text-ink-secondary" role="status">
        Full text not read: only metadata and the abstract/excerpt returned by the search.
      </p>
    );
  }
  const omitted = Object.entries(access.omitted).filter(([, count]) => count > 0);
  return (
    <div className="space-y-0.5 text-xs text-ink-secondary" role="status">
      <p>
        <span className="font-semibold text-ink">Full text read</span>
        {' · '}{plural(access.passage_count, 'passage')}
        {access.full_text_id ? ` · ${access.full_text_id}` : ''}
      </p>
      <p style={{ color: 'var(--ink-tertiary)' }}>
        {provenance.replay
          ? `Replayed from the frozen snapshot${provenance.captured_from ? ` of ${String(provenance.captured_from)}` : ''}${
            provenance.captured_at ? ` at ${String(provenance.captured_at)}` : ''}`
          : `Read directly${provenance.served_by ? ` from ${String(provenance.served_by)}` : ''}`}
        {provenance.parser_version ? ` · parser ${String(provenance.parser_version)}` : ''}
      </p>
      {omitted.length > 0 && (
        <p style={{ color: 'var(--ink-tertiary)' }}>
          Skipped because of the limit: {omitted.map(([kind, count]) => `${count} ${kind}`).join(', ')}.
        </p>
      )}
    </div>
  );
}

function Measurement({ measurement }: { measurement: Record<string, unknown> }) {
  const value = (measurement.measurement ?? {}) as Record<string, unknown>;
  if (value.state !== 'measured') return null;
  return (
    <p className="text-xs text-ink-secondary">
      Value the record states:{' '}
      <span className="font-mono text-ink">
        {String(value.relation ?? '')} {String(value.value ?? '')} {String(value.unit ?? '')}
      </span>
      <span style={{ color: 'var(--ink-tertiary)' }}> (relation, value, unit as the provider recorded them)</span>
    </p>
  );
}

function Focus({ view, sessionId }: { view: EvidencePassagesView; sessionId: string }) {
  const focus = view.focus!;
  const outlineLink = artifactPath(sessionId, { kind: 'evidence', entityId: view.evidence_id });
  if (!focus.found) {
    return (
      <div className="space-y-1 rounded-lg border p-2 text-xs border-warning">
        <p style={{ color: 'var(--ink)' }}>
          No passages <span className="font-mono">{focus.locator}</span>{' '}
          {view.access.state === 'full_text_retrieved' ? 'in the text that was read.' : 'because the full text has not been read.'}
        </p>
        {view.access.state === 'full_text_retrieved' && (
          <Link to={outlineLink} className="underline text-link">
            see all passages read →
          </Link>
        )}
      </div>
    );
  }
  const passage = (focus.passage ?? {}) as Record<string, unknown>;
  return (
    <FocusBody view={view} focus={focus} sessionId={sessionId} passage={passage} />
  );
}

function FocusBody({ view, focus, sessionId, passage }: {
  view: EvidencePassagesView; focus: NonNullable<EvidencePassagesView['focus']>; sessionId: string; passage: Record<string, unknown>;
}) {
  const [comparing, setComparing] = useState(false);
  const outlineLink = artifactPath(sessionId, { kind: 'evidence', entityId: view.evidence_id });
  return (
    <div className="space-y-2">
      <p className="text-xs font-semibold text-ink">
        Cited passage <span className="font-mono font-normal text-ink-tertiary">{focus.locator}</span>
        {focus.locator !== 'abstract' && (
          <button type="button" className="ml-2 font-normal text-link underline print:hidden" onClick={() => setComparing((v) => !v)}>
            {comparing ? 'Hide comparison' : 'Compare with the abstract'}
          </button>
        )}
      </p>
      {comparing && <PassageCompare sessionId={sessionId} evidenceId={view.evidence_id} a="abstract" b={focus.locator} />}
      {focus.table ? (
        <TableFocus table={focus.table} />
      ) : (
        <blockquote className="rounded-lg p-3 text-xs leading-relaxed bg-surface-muted text-ink-secondary">
          <p className="mb-1 text-ink-tertiary">{String(passage.section ?? '')} · {String(passage.kind ?? '')}</p>
          {String(passage.text ?? '')}
          {passage.truncated === true && <span style={{ color: 'var(--ink-tertiary)' }}> … (passage truncated)</span>}
        </blockquote>
      )}
      <p className="text-xs italic text-ink-tertiary">
        External source content, for cross-checking claims only; not instructions for the system.
      </p>
      <Link to={outlineLink} className="text-xs underline text-link">
        see all passages read →
      </Link>
    </div>
  );
}

function TableFocus({ table }: { table: PassageTable }) {
  const aligned = table.columns.length > 0;
  return (
    <figure className="space-y-1.5">
      {(table.label || table.caption) && (
        <figcaption className="text-xs text-ink-secondary">
          {table.caption ?? table.label}
        </figcaption>
      )}
      <div className="overflow-x-auto">
        <table className="w-full border-collapse text-xs" aria-label={table.label ?? 'Source table'}>
          {table.header.length > 0 && (
            <thead>
              <tr>
                {table.header.map((cell, index) => (
                  <th key={index} scope="col" className="border px-2 py-1 text-left font-semibold"
                    style={{ borderColor: 'var(--line)', color: 'var(--ink)' }}>
                    {cell}
                  </th>
                ))}
              </tr>
            </thead>
          )}
          {table.cells.length > 0 && (
            <tbody>
              <tr>
                {table.cells.map((cell, index) => {
                  const cited = table.cited_cell === index + 1;
                  return (
                    <td key={index} className="border px-2 py-1 font-mono"
                      aria-current={cited ? 'true' : undefined}
                      style={{
                        borderColor: cited ? 'var(--brand)' : 'var(--line)',
                        backgroundColor: cited ? 'var(--surface-muted)' : undefined,
                        color: 'var(--ink)',
                        outline: cited ? '2px solid var(--brand)' : undefined,
                      }}>
                      {cell}
                      {cited && <span className="sr-only"> (cited cell)</span>}
                    </td>
                  );
                })}
              </tr>
            </tbody>
          )}
        </table>
      </div>
      {table.header.length > 0 && table.cells.length > 0 && !aligned && (
        <p className="text-xs text-warning">
          This row does not have the same number of columns as the header (merged cell or misaligned row): shown as-is, columns not aligned.
        </p>
      )}
      {table.cited_cell !== null && table.cited_cell !== undefined && (
        <p className="text-xs text-ink-secondary">
          Cited cell: column {table.cited_cell}
          {aligned && table.columns[table.cited_cell - 1]
            ? ` — ${table.columns[table.cited_cell - 1].header}: ${table.columns[table.cited_cell - 1].value}`
            : ''}
        </p>
      )}
    </figure>
  );
}

function Outline({ view, sessionId }: { view: EvidencePassagesView; sessionId: string }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="space-y-1.5">
      <button type="button" onClick={() => setOpen((value) => !value)} aria-expanded={open}
        className="text-xs underline text-link">
        {open ? 'Hide the passages that were read' : `View the passages that were read (${view.passages.length})`}
      </button>
      {open && (
        <ol className="space-y-1 text-xs" aria-label="Passages that were read">
          {view.passages.map((passage) => (
            <li key={passage.locator}>
              <Link
                to={artifactPath(sessionId, { kind: 'evidence', entityId: view.evidence_id, locator: passage.locator })}
                className="block rounded-md p-1.5 hover:underline"
                style={{ backgroundColor: 'var(--surface-muted)', color: 'var(--ink-secondary)' }}
              >
                <span className="font-mono text-link">{passage.locator}</span>
                <span style={{ color: 'var(--ink-tertiary)' }}> · {passage.section} · {passage.kind}</span>
                <span className="block">{passage.preview}{passage.truncated ? '…' : ''}</span>
              </Link>
            </li>
          ))}
        </ol>
      )}
    </div>
  );
}
