import { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { getCaseRunChanges, type CaseRunChanges, type CaseSectionChanges } from '../../../shared/api/endpoints';
import type { ScientificCase } from '../../../shared/api/types';
import { NativeSelect } from '../../../shared/ui/native-select';

/**
 * "What this turn changed and what it kept" (AG-UI, US4). The two halves matter equally: a
 * turn that silently rewrites a screening's number looks, in a list of changes alone,
 * exactly like a turn that never touched it. So the "kept" part states the frozen
 * artifacts with the same hash as the previous turn, and that the subject belongs to the case file.
 *
 * Before/after is the case file's log replayed to two revisions (done by the server); the client
 * only displays it and does no comparison of its own.
 */

const STATUS_LABEL: Record<string, string> = {
  open: 'open', supported: 'supported', weakened: 'weakened', refuted: 'refuted',
  unresolvable: 'cannot be resolved yet', resolved: 'resolved',
};

const ACTOR_LABEL: Record<string, string> = { user: 'researcher', model: 'model', server: 'server' };

type Entry = Record<string, unknown>;

function text(value: unknown): string {
  return value === null || value === undefined ? '' : String(value);
}

export function CaseChanges({ sessionId, data }: { sessionId: string; data: ScientificCase }) {
  const runs = data.runs;
  const [runId, setRunId] = useState<string | null>(null);
  const selected = runId ?? runs[runs.length - 1]?.run_id ?? null;
  const query = useQuery({
    queryKey: ['case-changes', sessionId, data.case_id, selected, data.revision],
    queryFn: () => getCaseRunChanges(sessionId, data.case_id, selected as string),
    enabled: selected !== null,
  });
  if (selected === null) return null;
  return (
    <section className="space-y-2" aria-label="What this turn changed and what it kept">
      <div className="flex items-center justify-between gap-2">
        <h3 className="text-xs font-semibold uppercase tracking-wide text-ink-tertiary">
          What this turn changed and what it kept
        </h3>
        {runs.length > 1 && (
          <NativeSelect aria-label="Choose a turn" className="h-7 w-auto text-xs"
            value={selected} onChange={(event) => setRunId(event.target.value)}>
            {runs.map((run, index) => (
              <option key={run.run_id} value={run.run_id}>Turn {index + 1}</option>
            ))}
          </NativeSelect>
        )}
      </div>
      {query.isLoading && <p className="text-xs text-ink-tertiary">Comparing…</p>}
      {query.isError && <p className="text-xs text-danger">Could not load the changes of this turn.</p>}
      {query.data && <ChangesBody changes={query.data} />}
    </section>
  );
}

export function ChangesBody({ changes }: { changes: CaseRunChanges }) {
  const first = changes.previous_run_id === null;
  const changed = changedLines(changes);
  const kept = keptLines(changes);
  return (
    <div className="space-y-2 text-xs">
      {first && (
        <p style={{ color: 'var(--ink-secondary)' }}>First turn of the case file: every item is new, there is nothing to compare.</p>
      )}
      <div className="rounded-md p-2 bg-surface-muted">
        <p className="mb-1 font-semibold text-ink">Changed ({changed.length})</p>
        {changed.length === 0
          ? <p style={{ color: 'var(--ink-tertiary)' }}>This turn changed no item of the case file.</p>
          : <ul className="list-disc space-y-0.5 pl-4 text-ink" aria-label="Changed">
            {changed.map((line, index) => <li key={index}>{line}</li>)}
          </ul>}
      </div>
      <div className="rounded-md border p-2">
        <p className="mb-1 font-semibold text-ink">Keep as is</p>
        <ul className="list-disc space-y-0.5 pl-4 text-ink-secondary" aria-label="Keep as is">
          {kept.map((line, index) => <li key={index}>{line}</li>)}
        </ul>
      </div>
      <p className="text-2xs text-ink-tertiary">
        Revision {changes.from_revision} → {changes.to_revision}
        {Object.keys(changes.updates_by_actor).length > 0 && ' · '}
        {Object.entries(changes.updates_by_actor).map(([actor, n]) => `${n} from the ${ACTOR_LABEL[actor] ?? actor}`).join(', ')}
      </p>
    </div>
  );
}

function changedLines(changes: CaseRunChanges): string[] {
  const lines: string[] = [];
  for (const item of changes.context.added as Entry[]) {
    lines.push(`${ACTOR_LABEL[text(item.actor)] ?? text(item.actor)} added context: ${text(item.key)} = ${text(item.value)}${item.unit ? ` ${text(item.unit)}` : ''}${item.source ? ` (source: ${text(item.source)})` : ''}`);
  }
  for (const h of changes.hypotheses.added as Entry[]) {
    lines.push(`New hypotheses ${text(h.id)}: ${text(h.statement)}`);
  }
  for (const h of changes.hypotheses.changed as Entry[]) {
    const status = fieldChange(h, 'status');
    lines.push(status
      ? `${text(h.id)}: ${STATUS_LABEL[text(status.before)] ?? text(status.before)} → ${STATUS_LABEL[text(status.after)] ?? text(status.after)}${h.status_reason ? ` — ${text(h.status_reason)}` : ''}`
      : `${text(h.id)} rewritten: ${text(h.statement)}`);
  }
  for (const e of changes.evidence.added as Entry[]) {
    lines.push(`New evidence ${text(e.id)} (${text(e.stance)}, ${text(e.directness)}): ${text(e.claim)}`);
  }
  for (const u of changes.uncertainties.added as Entry[]) {
    lines.push(`New unknowns ${text(u.id)}: ${text(u.description)}`);
  }
  for (const u of changes.uncertainties.changed as Entry[]) {
    lines.push(`${text(u.id)} ${STATUS_LABEL[text(u.status)] ?? text(u.status)}${u.resolution ? `: ${text(u.resolution)}` : ''}`);
  }
  for (const t of changes.next_tests.added as Entry[]) {
    lines.push(`New proposed test ${text(t.id)}: ${text(t.test)}`);
  }
  const conclusion = changes.conclusion as Entry;
  if (conclusion.changed) {
    const after = (conclusion.after ?? {}) as Entry;
    const proposed = after.status === 'proposed';
    lines.push(`Conclusions ${proposed ? 'proposed (not yet released)' : 'changed'}: ${summarise(after)}`);
    if (proposed && conclusion.released_kept) {
      lines.push(`The conclusion released earlier is kept: ${summarise(conclusion.released_kept as Entry)}`);
    }
  }
  if ((changes.data_scope as Entry).changed) {
    const after = ((changes.data_scope as Entry).after ?? {}) as Entry;
    lines.push(after.external_search ? 'Data scope: external literature search allowed' : `Data scope: internal only — ${text(after.reason)}`);
  }
  for (const a of changes.artifacts.changed as Entry[]) {
    lines.push(`Input differs from the previous turn: ${text(a.kind)} ${text(a.source_id)} hash changed ${text(a.before_sha256).slice(0, 12)}… → ${text(a.after_sha256).slice(0, 12)}…`);
  }
  for (const a of changes.artifacts.added as Entry[]) {
    if (changes.artifacts.compared) lines.push(`New artifact: ${text(a.kind)} ${text(a.source_id)}`);
  }
  return lines;
}

function keptLines(changes: CaseRunChanges): string[] {
  const lines: string[] = [
    `Subject of the case file (${text((changes.subject as Entry).subject_key)}). Changing the target or ligand is a different case file, not this turn.`,
  ];
  for (const a of changes.artifacts.kept as Entry[]) {
    lines.push(`${text(a.kind)} ${text(a.source_id)}: same hash ${text(a.content_sha256).slice(0, 12)}… with the previous turn — estimate, confidence interval, policy decision and stage state unchanged.`);
  }
  if (!changes.artifacts.compared && changes.previous_run_id !== null) {
    lines.push(`Cannot compare artifact: ${text(changes.artifacts.reason)}.`);
  }
  const counts = ([
    ['context', changes.context], ['hypotheses', changes.hypotheses], ['evidence', changes.evidence],
    ['unknowns', changes.uncertainties], ['test', changes.next_tests],
  ] as [string, CaseSectionChanges][])
    .filter(([, section]) => section.kept.length > 0)
    .map(([label, section]) => `${section.kept.length} ${label} (${section.kept.join(', ')})`);
  if (counts.length > 0) lines.push(`Unchanged: ${counts.join('; ')}.`);
  if (!(changes.conclusion as Entry).changed && changes.previous_run_id !== null) lines.push('Conclusion of the case file.');
  return lines;
}

function fieldChange(entry: Entry, field: string): { before: unknown; after: unknown } | null {
  const list = Array.isArray(entry.changes) ? (entry.changes as Entry[]) : [];
  const found = list.find((change) => change.field === field);
  return found ? { before: found.before, after: found.after } : null;
}

function summarise(conclusion: Entry): string {
  const canSay = Array.isArray(conclusion.can_say) ? (conclusion.can_say as Entry[]).map((line) => text(line.text)) : [];
  const cannotSay = Array.isArray(conclusion.cannot_say) ? (conclusion.cannot_say as unknown[]).map(text) : [];
  const parts = [
    canSay.length > 0 && `can be said: ${canSay.join('; ')}`,
    cannotSay.length > 0 && `cannot be said yet: ${cannotSay.join('; ')}`,
  ].filter(Boolean);
  return parts.length > 0 ? parts.join(' · ') : 'empty';
}
