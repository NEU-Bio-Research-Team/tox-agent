import { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { exploreWithoutSources } from '../../../shared/api/endpoints';
import type { ScenarioSource, StandingScenario } from '../../../shared/api/types';
import { plural } from '../../../shared/lib/plural';

/**
 * "What if this source is dropped?" — the independent-evidence check recomputed on a
 * copy (M1, U31).
 *
 * Nothing here writes. Each choice is a read of the server's scenario endpoint,
 * so the stored check, the model's score and the case are what they were, and
 * "Revert" is only clearing the choice: asking again with nothing set aside
 * returns the stored check. The scenario carries its own label ("hypothetical")
 * and says so on screen, so a screenshot of it cannot pass for the record.
 */

const SIDE: Record<string, string> = {
  active: 'below the threshold, supports inhibition',
  inactive: 'at or above the threshold, does not support inhibition',
  unsettled: 'not settled against the threshold',
};
const RUNG: Record<string, string> = {
  measured_here: 'measured on this molecule itself',
  recorded_here: 'records about this molecule itself',
  measured_nearby: 'measured on a similar compound',
  mechanism: 'theory that could be retrieved',
};
const CHANGED: Record<string, string> = {
  verdict: 'cross-check conclusion', mode: 'mode', why_undetermined: 'reason not settled',
  independent_origins: 'number of independent sources', proposal_direction: 'direction suggested by similar compounds',
};

function describe(source: ScenarioSource): string {
  const value = source.kind === 'measurement'
    ? `${source.relation && source.relation !== '=' ? `${source.relation} ` : ''}${source.written ?? '?'} ${source.unit ?? ''}`.trim()
    : source.kind === 'statement' ? 'records, not measurements' : 'theory documents';
  return `${value} · ${RUNG[source.rung] ?? source.rung}${source.molecule ? ` · ${source.molecule}` : ''}`;
}

export function WhatIfPanel({ sessionId, observationId }: { sessionId: string; observationId: string }) {
  const [excluded, setExcluded] = useState<string[]>([]);
  const query = useQuery({
    queryKey: ['what-if', sessionId, observationId, [...excluded].sort()],
    queryFn: () => exploreWithoutSources(sessionId, observationId, excluded),
    staleTime: Infinity,
    retry: false,
    // Keep the table on screen while the next scenario loads.
    placeholderData: (previous) => previous,
  });
  const scenario: StandingScenario | undefined = query.data;
  if (query.isError) {
    return <p className="text-xs text-danger" role="alert">This test could not be computed. The saved check result is not affected.</p>;
  }
  if (!scenario) return <p className="text-xs text-ink-secondary">Loading…</p>;

  const setAside = new Map(scenario.set_aside.map((item) => [item.ref, item.reason]));
  const toggle = (ref: string) => setExcluded((current) => (
    current.includes(ref) ? current.filter((item) => item !== ref) : [...current, ref]
  ));
  const touched = excluded.length > 0;
  // While the next scenario loads the table keeps its place, but the previous
  // result must not be shown as the answer to the new choice.
  const pending = query.isPlaceholderData;

  return (
    <div className="space-y-3 text-xs" data-testid="what-if-panel">
      <p className="text-ink-secondary">
        Choose a source to try dropping and see how the cross-check conclusion changes. This is a test on a copy: the record, the model score and the saved result do not change.
      </p>

      {scenario.sources.length === 0 ? (
        <p className="text-ink-tertiary">This check does not rely on any source that can be dropped on its own.</p>
      ) : (
        <ul className="space-y-1" aria-label="Sources of the check result">
          {scenario.sources.map((source) => {
            const reason = setAside.get(source.ref);
            const checked = reason !== undefined;
            const alongside = reason === 'same_document';
            return (
              <li key={source.ref} className="flex items-start gap-2">
                <input
                  id={`whatif-${source.ref}`}
                  type="checkbox"
                  checked={checked}
                  disabled={alongside}
                  onChange={() => toggle(source.ref)}
                  className="mt-0.5"
                />
                <label htmlFor={`whatif-${source.ref}`} className={checked ? 'text-ink-tertiary line-through' : 'text-ink'}>
                  {describe(source)}
                  <span className="ml-1 text-ink-tertiary">({SIDE[source.side ?? ''] ?? source.kind})</span>
                  {alongside && <span className="ml-1 text-ink-tertiary">— same document as the chosen source, so it is dropped under</span>}
                </label>
              </li>
            );
          })}
        </ul>
      )}

      <div
        className="rounded-lg border border-dashed border-line-strong bg-card p-3"
        data-testid="what-if-result"
        aria-live="polite"
        aria-busy={pending}
      >
        <p className="mb-1 inline-block rounded bg-surface-muted px-1.5 py-0.5 text-2xs font-semibold uppercase tracking-wide text-ink-secondary">
          {touched ? 'Hypothetical — not a saved result' : 'Saved result'}
        </p>
        <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-0.5">
          <dt className="text-ink-tertiary">Saved</dt>
          <dd data-testid="what-if-base">{scenario.base.verdict_label} · {scenario.base.independent_origins} independent sources</dd>
          {touched && (
            <>
              <dt className="text-ink-tertiary">When dropping</dt>
              {pending ? (
                <dd data-testid="what-if-pending" className="text-ink-tertiary">Computing…</dd>
              ) : (
                <dd data-testid="what-if-scenario" className="font-medium">
                  {scenario.scenario.verdict_label} · {scenario.scenario.independent_origins} independent sources
                </dd>
              )}
            </>
          )}
          <dt className="text-ink-tertiary">Model score</dt>
          <dd>unchanged</dd>
        </dl>
        {touched && !pending && (
          <>
            <p className="mt-2">{scenario.sentence}</p>
            {scenario.changed.length > 0 && (
              <p className="mt-1 text-ink-secondary">
                Changes: {scenario.changed.map((name) => CHANGED[name] ?? name).join(', ')}.
              </p>
            )}
            {scenario.unknown_refs.length > 0 && (
              <p className="mt-1 text-ink-secondary">{plural(scenario.unknown_refs.length, 'source')} {scenario.unknown_refs.length === 1 ? 'is' : 'are'} not part of this check, so {scenario.unknown_refs.length === 1 ? 'it has' : 'they have'} no effect.</p>
            )}
          </>
        )}
      </div>

      <button
        type="button"
        onClick={() => setExcluded([])}
        disabled={!touched}
        className="rounded-md border border-line px-2 py-1 font-medium text-ink disabled:cursor-not-allowed disabled:opacity-50"
      >
        Revert
      </button>
    </div>
  );
}
