import { useState, type FormEvent, type ReactNode } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import {
  addScientificCaseContext, getScientificCase, getScientificCaseEvents, listScientificCases,
  setScientificCaseScope,
} from '../../../shared/api/endpoints';
import type { CaseEvidenceEntry, HypothesisStatus, ScientificCase, ScientificCaseEvent } from '../../../shared/api/types';
import { CaseChanges } from './CaseChanges';
import { basisNote } from '../lib/trustedConclusion';
import { NativeSelect } from '../../../shared/ui/native-select';
import { plural } from '../../../shared/lib/plural';

/**
 * The investigation board (ADR 0012, RETHINK §4.4 step 4): the session's
 * scientific case as a researcher reads it — the decision question, competing
 * hypotheses with the evidence for and against each, what is still unknown,
 * what would change the conclusion, and the proposed next test. The researcher
 * can add context (an in-house result, an exposure); the next turn sees it.
 * It also shows who the case is for, what data it may reach (the researcher
 * can restrict it to internal data), and the case's history: every change,
 * by whom and in which turn (W9-06, W9-07).
 *
 * Coverage numbers are shown side by side and never combined: "has a source"
 * is not "has direct independent evidence".
 */

const STATUS_LABEL: Record<HypothesisStatus, string> = {
  open: 'open',
  supported: 'supported',
  weakened: 'weakened',
  refuted: 'refuted',
  unresolvable: 'cannot be resolved yet',
};

const STATUS_COLOR: Record<HypothesisStatus, string> = {
  open: 'var(--ink-secondary)',
  supported: 'var(--brand)',
  weakened: 'var(--warning)',
  refuted: 'var(--danger)',
  unresolvable: 'var(--ink-tertiary)',
};

const SOURCE_LABEL: Record<string, string> = {
  predictor_fact: 'model score',
  explanation_fact: 'model attribution',
  external_experimental: 'experimental data',
  external_regulatory: 'governing source',
  report_fact: 'report',
  user_supplied: 'researcher data',
};

const MODEL_SIGNALS = new Set(['predictor_fact', 'explanation_fact']);

const SEVERITY_LABEL: Record<string, string> = {
  low: 'low', medium: 'medium', high: 'high', blocking: 'blocks the conclusion',
};

const OP_LABEL: Record<string, string> = {
  open: 'case file opened',
  set_question: 'question asked',
  set_scope: 'data scope set',
  add_context: 'context added',
  add_hypothesis: 'hypothesis added',
  revise_hypothesis: 'hypothesis updated',
  record_evidence: 'evidence recorded',
  record_uncertainty: 'unknown recorded',
  resolve_uncertainty: 'unknown resolved',
  record_action: 'action recorded',
  propose_next_test: 'test proposed',
  set_conclusion: 'conclusion set',
  attach_run: 'turn started',
  finish_run: 'turn ended',
  close: 'case file closed',
};

const ACTOR_LABEL: Record<ScientificCaseEvent['actor'], string> = {
  user: 'researcher', model: 'model', server: 'server',
};

/** The first readable field of an update, for a one-line history entry. */
function eventSummary(event: ScientificCaseEvent): string {
  const p = event.payload;
  if (event.op === 'set_scope') {
    return p.external_search ? 'external literature search allowed' : `internal data only — ${String(p.reason ?? '')}`;
  }
  if (event.op === 'revise_hypothesis') return `${String(p.hypothesis_id)} → ${String(p.status)}: ${String(p.reason ?? '')}`;
  if (event.op === 'add_context') return `${String(p.key)}: ${String(p.value)}`;
  if (event.op === 'finish_run') return String(p.stop_reason ?? 'no stop reason');
  for (const key of ['statement', 'claim', 'question', 'description', 'test', 'action', 'goal']) {
    const value = p[key];
    if (typeof value === 'string' && value) return value;
  }
  return '';
}

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="space-y-2">
      <h3 className="text-xs font-semibold uppercase tracking-wide text-ink-tertiary">{title}</h3>
      {children}
    </section>
  );
}

function EvidenceLine({ entry }: { entry: CaseEvidenceEntry }) {
  const scope = Object.entries(entry.scope).map(([k, v]) => `${k}: ${v}`).join(' · ');
  return (
    <li className="rounded-md p-2 text-xs bg-surface-muted text-ink">
      <p>{entry.claim}</p>
      <p className="mt-1 text-ink-tertiary">
        {entry.id} · {SOURCE_LABEL[entry.source_class] ?? entry.source_class} · {entry.directness}
        {scope ? ` · ${scope}` : ''}
      </p>
      {MODEL_SIGNALS.has(entry.source_class) && (
        <p className="mt-1 text-warning">
          A signal about the model, not independent evidence.
        </p>
      )}
    </li>
  );
}

/** The subject the case is about, as the server bound it (#44): one ligand on
 * one target in one assay context. Another target is another case. */
function CaseSubject({ data }: { data: ScientificCase }) {
  const subject = ((data as Record<string, unknown>).subject ?? {}) as Record<string, unknown>;
  const identity = (subject.identity ?? {}) as Record<string, unknown>;
  const target = (identity.target ?? null) as Record<string, unknown> | null;
  if (!identity.canonical_smiles && !target) {
    return <p className="text-xs text-ink-tertiary">Subject: {data.subject_key}</p>;
  }
  return (
    <p className="text-xs text-ink-secondary" aria-label="Subject of the case file">
      Subject: <span className="font-mono text-ink">{String(identity.canonical_smiles ?? '')}</span>
      {target && ` · target ${String(target.target_id ?? 'unknown')}${target.variant ? ` (${String(target.variant)})` : ''}`}
      {identity.assay_context ? ` · ${String(identity.assay_context)}` : ''}
    </p>
  );
}

function CaseHistory({ sessionId, data }: { sessionId: string; data: ScientificCase }) {
  const [open, setOpen] = useState(false);
  const events = useQuery({
    queryKey: ['case-events', sessionId, data.case_id, data.revision],
    queryFn: () => getScientificCaseEvents(sessionId, data.case_id),
    enabled: open,
  });
  const rows = [...(events.data?.events ?? [])].reverse();
  return (
    <Section title="Case file history">
      <button type="button" onClick={() => setOpen((value) => !value)} aria-expanded={open}
        className="text-xs underline text-link">
        {open ? 'Hide history' : `View history (${plural(data.revision, 'change')})`}
      </button>
      {open && events.isLoading && <p className="text-xs text-ink-tertiary">Loading history…</p>}
      {open && events.isError && <p className="text-xs text-danger">Could not load the history.</p>}
      {open && rows.length > 0 && (
        <ol className="space-y-1 text-xs text-ink" aria-label="Case file history">
          {rows.map((event) => (
            <li key={event.revision} className="rounded-md p-2 bg-surface-muted">
              <p>
                <span className="font-medium">#{event.revision} {OP_LABEL[event.op] ?? event.op}</span>
                {' · '}{ACTOR_LABEL[event.actor] ?? event.actor}
                {event.run_id ? ` · ${event.run_id.slice(0, 12)}…` : ''}
              </p>
              {eventSummary(event) && <p style={{ color: 'var(--ink-secondary)' }}>{eventSummary(event)}</p>}
              <p className="text-2xs text-ink-tertiary">{new Date(event.at).toLocaleString('en-GB')}</p>
            </li>
          ))}
        </ol>
      )}
    </Section>
  );
}

function CaseScope({ sessionId, data }: { sessionId: string; data: ScientificCase }) {
  const queryClient = useQueryClient();
  const [reason, setReason] = useState('');
  const scope = data.data_scope;
  const update = useMutation({
    mutationFn: (externalSearch: boolean) => setScientificCaseScope(sessionId, data.case_id, {
      external_search: externalSearch, ...(externalSearch ? {} : { reason: reason.trim() }),
    }),
    onSuccess: () => {
      setReason('');
      void queryClient.invalidateQueries({ queryKey: ['case', sessionId, data.case_id] });
      void queryClient.invalidateQueries({ queryKey: ['cases', sessionId] });
    },
  });
  return (
    <Section title="Requester and data scope">
      <p className="text-xs text-ink-secondary">Requested by: {data.requester || 'not recorded'}</p>
      <p className="text-xs text-ink">
        {scope.external_search
          ? 'External literature search is allowed for this compound.'
          : `Internal data only: ${scope.reason}. The agent is not allowed to send the compound to external literature sources.`}
      </p>
      {data.status === 'open' && (scope.external_search ? (
        <form className="flex gap-2" aria-label="Limit the data scope"
          onSubmit={(event) => { event.preventDefault(); if (reason.trim()) update.mutate(false); }}>
          <input className="min-w-0 flex-1 rounded-md border px-2 py-1 text-xs"
            style={{ borderColor: 'var(--line)', backgroundColor: 'var(--surface)' }}
            placeholder="Reason (e.g. structure not yet published)" aria-label="Reason for the limit"
            value={reason} onChange={(event) => setReason(event.target.value)} />
          <button type="submit" disabled={!reason.trim() || update.isPending}
            className="shrink-0 rounded-md border px-2 py-1 text-xs disabled:opacity-50">
            Internal data only
          </button>
        </form>
      ) : (
        <button type="button" disabled={update.isPending} onClick={() => update.mutate(true)}
          className="rounded-md border px-2 py-1 text-xs disabled:opacity-50">
          Allow external literature search
        </button>
      ))}
      {update.isError && <p className="text-xs text-danger">Could not change the data scope.</p>}
    </Section>
  );
}

/**
 * What the case may be said to conclude. The server picks the conclusion
 * (`trusted_conclusion`); a proposal no published answer carries is shown only
 * inside a closed, separately labelled block, never under "Can be said".
 */
function ConclusionSection({ data }: { data: ScientificCase }) {
  const trusted = data.trusted_conclusion;
  const note = basisNote(trusted);
  const proposal = data.conclusion.status === 'proposed' ? data.conclusion : null;
  return (
    <>
      {note && <p data-testid="conclusion-basis" className="text-xs text-ink-secondary">{note}</p>}
      {trusted.can_say.length > 0 && (
        <div className="text-xs text-ink">
          <p className="font-medium">Can be said</p>
          <ul className="list-disc pl-4">
            {trusted.can_say.map((line, index) => <li key={index}>{line.text} <span style={{ color: 'var(--ink-tertiary)' }}>({line.evidence_ids.join(', ')})</span></li>)}
          </ul>
        </div>
      )}
      {trusted.cannot_say.length > 0 && (
        <div className="text-xs text-ink">
          <p className="font-medium">Cannot be said yet</p>
          <ul className="list-disc pl-4">{trusted.cannot_say.map((line, index) => <li key={index}>{line}</li>)}</ul>
        </div>
      )}
      <div className="text-xs text-ink">
        <p className="font-medium">What would change the assessment</p>
        {trusted.what_would_change.length === 0
          ? <p style={{ color: 'var(--ink-tertiary)' }}>Not stated.</p>
          : <ul className="list-disc pl-4">{trusted.what_would_change.map((line, index) => <li key={index}>{line}</li>)}</ul>}
      </div>
      {proposal && trusted.unpublished_proposal_present && (
        <details data-testid="unpublished-proposal" className="text-xs text-ink-secondary">
          <summary>Proposal not approved (not a conclusion)</summary>
          <p className="mt-1">This turn wrote the proposal below but its answer was not published. Treat it as something to check, not something the case can state.</p>
          <ul className="list-disc pl-4">{proposal.can_say.map((line, index) => <li key={index}>{line.text}</li>)}</ul>
        </details>
      )}
    </>
  );
}

function CaseBody({ sessionId, data }: { sessionId: string; data: ScientificCase }) {
  const queryClient = useQueryClient();
  const [key, setKey] = useState('');
  const [value, setValue] = useState('');
  const [note, setNote] = useState('');
  const addContext = useMutation({
    mutationFn: () => addScientificCaseContext(sessionId, data.case_id, {
      key: key.trim(), value: value.trim(), ...(note.trim() ? { note: note.trim() } : {}),
    }),
    onSuccess: () => {
      setKey(''); setValue(''); setNote('');
      void queryClient.invalidateQueries({ queryKey: ['case', sessionId, data.case_id] });
      void queryClient.invalidateQueries({ queryKey: ['cases', sessionId] });
    },
  });
  const submit = (event: FormEvent) => {
    event.preventDefault();
    if (key.trim() && value.trim()) addContext.mutate();
  };
  const cov = data.coverage;
  const openUncertainties = data.uncertainties.filter((u) => u.status === 'open');

  return (
    <div className="space-y-4">
      <Section title="Decision question">
        <p className="text-sm text-ink">{data.question || 'No question recorded.'}</p>
        {data.decision_context && <p className="text-xs text-ink-secondary">{data.decision_context}</p>}
        <CaseSubject data={data} />
      </Section>

      <CaseChanges sessionId={sessionId} data={data} />

      <CaseScope sessionId={sessionId} data={data} />

      <Section title="Evidence coverage">
        <ul className="grid grid-cols-2 gap-2 text-xs text-ink-secondary" aria-label="Evidence coverage">
          <li>Has a source: {cov.with_any_source}/{cov.hypotheses}</li>
          <li>Direct independent evidence: {cov.with_independent_direct_evidence}/{cov.hypotheses}</li>
          <li>Counter-evidence considered: {cov.with_counterevidence_considered}/{cov.hypotheses}</li>
          <li>Open uncertainty: {cov.open_uncertainties} (blocking: {cov.blocking_uncertainties})</li>
        </ul>
        <p className="text-2xs text-ink-tertiary">The metrics are kept separate, not merged into one score.</p>
      </Section>

      <Section title="Competing hypotheses">
        {data.hypotheses.length === 0 && <p className="text-xs text-ink-tertiary">No hypothesis yet.</p>}
        {data.hypotheses.map((h) => {
          const forIt = data.evidence.filter((e) => e.hypothesis_ids.includes(h.id) && e.stance === 'supports');
          const against = data.evidence.filter((e) => e.hypothesis_ids.includes(h.id) && e.stance === 'contradicts');
          return (
            <article key={h.id} className="space-y-2 rounded-lg border p-3">
              <div className="flex items-baseline justify-between gap-2">
                <p className="text-sm font-medium text-ink">{h.id}. {h.statement}</p>
                <span className="shrink-0 text-xs font-medium" style={{ color: STATUS_COLOR[h.status] }}>{STATUS_LABEL[h.status]}</span>
              </div>
              <p className="text-xs text-ink-secondary">Refuted if: {h.refutation_condition}</p>
              {h.status_reason && <p className="text-xs text-ink-secondary">Reason for the status: {h.status_reason}</p>}
              <p className="text-xs font-medium text-ink">Supporting ({forIt.length})</p>
              <ul className="space-y-1">{forIt.map((e) => <EvidenceLine key={e.id} entry={e} />)}</ul>
              <p className="text-xs font-medium text-ink">Counter-evidence ({against.length})</p>
              <ul className="space-y-1">{against.map((e) => <EvidenceLine key={e.id} entry={e} />)}</ul>
            </article>
          );
        })}
      </Section>

      <Section title="Unknowns">
        {openUncertainties.length === 0
          ? <p className="text-xs text-ink-tertiary">No open uncertainty is recorded.</p>
          : (
            <ul className="space-y-1 text-xs text-ink">
              {openUncertainties.map((u) => (
                <li key={u.id}>{u.id} · {u.kind} · {SEVERITY_LABEL[u.severity] ?? u.severity}: {u.description}</li>
              ))}
            </ul>
          )}
      </Section>

      <Section title="Conditional conclusion">
        <ConclusionSection data={data} />
      </Section>

      <Section title="Proposed test">
        {data.next_tests.length === 0
          ? <p className="text-xs text-ink-tertiary">No test has been proposed yet.</p>
          : data.next_tests.map((t) => (
            <div key={t.id} className="rounded-md p-2 text-xs bg-surface-muted text-ink">
              <p className="font-medium">{t.test}</p>
              <p style={{ color: 'var(--ink-secondary)' }}>{t.rationale}</p>
              <p style={{ color: 'var(--ink-tertiary)' }}>Distinguishes: {t.discriminates.join(', ')}</p>
              {t.expected_readouts.length > 0 && <ul className="list-disc pl-4">{t.expected_readouts.map((r, index) => <li key={index}>{r}</li>)}</ul>}
            </div>
          ))}
      </Section>

      <Section title="Context from the researcher">
        {data.context.length > 0 && (
          <ul className="space-y-1 text-xs text-ink">
            {data.context.map((c) => <li key={c.id}>{c.id} · {c.key}: {c.value}{c.note ? ` — ${c.note}` : ''}</li>)}
          </ul>
        )}
        {data.status === 'open' && (
          <form onSubmit={submit} className="space-y-2" aria-label="Add context">
            <input className="w-full rounded-md border px-2 py-1 text-xs bg-surface"
              placeholder="Data type (e.g. patch_clamp_ic50)" aria-label="Data type" value={key} onChange={(e) => setKey(e.target.value)} />
            <input className="w-full rounded-md border px-2 py-1 text-xs bg-surface"
              placeholder="Value (e.g. 30 µM, in-house, HEK293)" aria-label="Value" value={value} onChange={(e) => setValue(e.target.value)} />
            <input className="w-full rounded-md border px-2 py-1 text-xs bg-surface"
              placeholder="Note (optional)" aria-label="Note" value={note} onChange={(e) => setNote(e.target.value)} />
            <button type="submit" disabled={!key.trim() || !value.trim() || addContext.isPending}
              className="rounded-md px-3 py-1 text-xs font-medium disabled:opacity-50" style={{ backgroundColor: 'var(--brand)', color: 'white' }}>
              Add to the case file
            </button>
            {addContext.isError && <p className="text-xs text-danger">Could not add the context.</p>}
            <p className="text-2xs text-ink-tertiary">The next question will see this context in the case file.</p>
          </form>
        )}
      </Section>

      <CaseHistory sessionId={sessionId} data={data} />

      <p className="text-2xs text-ink-tertiary">
        Case file {data.case_id} · version {data.revision} · {plural(data.runs.length, 'investigation turn')}
      </p>
    </div>
  );
}

export function InvestigationBoard({ sessionId }: { sessionId: string }) {
  const [selected, setSelected] = useState<string | null>(null);
  const list = useQuery({ queryKey: ['cases', sessionId], queryFn: () => listScientificCases(sessionId) });
  const cases = list.data?.cases ?? [];
  const caseId = selected ?? cases.find((c) => c.status === 'open')?.case_id ?? cases[0]?.case_id ?? null;
  const detail = useQuery({
    queryKey: ['case', sessionId, caseId],
    queryFn: () => getScientificCase(sessionId, caseId as string),
    enabled: caseId !== null,
  });

  if (list.isLoading) return <p className="text-xs text-ink-tertiary">Loading the investigation case file…</p>;
  if (list.isError) return <p className="text-xs text-danger">Could not load the investigation case file.</p>;
  if (cases.length === 0) {
    return (
      <p className="text-xs text-ink-tertiary">
        This session has no investigation case file yet. A case file is created when a decision-support turn runs on a deployment with case files enabled.
      </p>
    );
  }
  return (
    <div className="space-y-3">
      {cases.length > 1 && (
        <NativeSelect aria-label="Choose a case file" className="h-8 text-xs"
          value={caseId ?? ''} onChange={(event) => setSelected(event.target.value)}>
          {cases.map((c) => <option key={c.case_id} value={c.case_id}>{c.question.slice(0, 80) || c.case_id} ({c.status})</option>)}
        </NativeSelect>
      )}
      {detail.isLoading && <p className="text-xs text-ink-tertiary">Loading…</p>}
      {detail.isError && <p className="text-xs text-danger">Could not load the case file.</p>}
      {detail.data && <CaseBody sessionId={sessionId} data={detail.data} />}
    </div>
  );
}
