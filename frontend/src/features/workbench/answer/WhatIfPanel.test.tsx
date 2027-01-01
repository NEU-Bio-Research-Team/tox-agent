import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';

const { exploreWithoutSources } = vi.hoisted(() => ({ exploreWithoutSources: vi.fn() }));
vi.mock('../../../shared/api/endpoints', () => ({ exploreWithoutSources }));

import { WhatIfPanel } from './WhatIfPanel';
import type { StandingScenario } from '../../../shared/api/types';

const OUTCOME = (verdict: string, label: string, origins: number) => ({
  verdict, verdict_label: label, mode: 'direct', why_undetermined: null,
  independent_origins: origins, proposal_direction: null,
});
const SOURCES = [
  { ref: 'evd_d1', rung: 'measured_here', kind: 'measurement' as const, side: 'inactive', written: '45000', unit: 'nM', relation: '=', origin: 'doc1' },
  { ref: 'evd_d2', rung: 'measured_here', kind: 'measurement' as const, side: 'active', written: '3000', unit: 'nM', relation: '=', origin: 'doc2' },
];

function scenario(exclude: string[]): StandingScenario {
  const base = OUTCOME('undetermined', 'not settled', 2);
  const none = exclude.length === 0;
  return {
    schema_version: 'standing-scenario-v1', label: 'hypothetical', record_changed: false,
    observation_id: 'obs_1', base,
    scenario: none ? base : OUTCOME('corroborated', 'supported', 1),
    changed: none ? [] : ['verdict', 'independent_origins'], unchanged: ['model_prediction'],
    asked: exclude, set_aside: exclude.map((ref) => ({ ref, reason: 'named' as const })),
    unknown_refs: [], missing: [],
    sources: SOURCES.map((source) => ({ ...source, set_aside: exclude.includes(source.ref) })),
    sentence: none ? 'No source dropped yet.' : 'Dropping 1 source changes the conclusion from “not settled” to “supported”.',
  };
}

function renderPanel() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}><WhatIfPanel sessionId="ses_1" observationId="obs_1" /></QueryClientProvider>,
  );
}

describe('WhatIfPanel', () => {
  afterEach(() => exploreWithoutSources.mockReset());

  it('shows the stored check first, labelled as such, with every source listed', async () => {
    exploreWithoutSources.mockImplementation(async (_s: string, _o: string, exclude: string[]) => scenario(exclude));
    renderPanel();
    expect(await screen.findByTestId('what-if-base')).toHaveTextContent('not settled · 2 independent sources');
    expect(screen.getByText('Saved result')).toBeInTheDocument();
    expect(screen.queryByTestId('what-if-scenario')).toBeNull();
    expect(screen.getAllByRole('checkbox')).toHaveLength(2);
    expect(screen.getByRole('button', { name: 'Revert' })).toBeDisabled();
    expect(exploreWithoutSources).toHaveBeenCalledWith('ses_1', 'obs_1', []);
  });

  it('sets a source aside on a copy, says it is a hypothesis, and restores with one click', async () => {
    exploreWithoutSources.mockImplementation(async (_s: string, _o: string, exclude: string[]) => scenario(exclude));
    renderPanel();
    fireEvent.click((await screen.findAllByRole('checkbox'))[0]);

    expect(await screen.findByTestId('what-if-scenario')).toHaveTextContent('supported · 1 independent source');
    expect(screen.getByText('Hypothetical — not a saved result')).toBeInTheDocument();
    // What stays true is stated, not implied.
    expect(screen.getByText('unchanged')).toBeInTheDocument();
    expect(screen.getByTestId('what-if-base')).toHaveTextContent('not settled');
    expect(screen.getByText(/Changes: cross-check conclusion, number of independent sources\./)).toBeInTheDocument();
    expect(exploreWithoutSources).toHaveBeenLastCalledWith('ses_1', 'obs_1', ['evd_d1']);

    fireEvent.click(screen.getByRole('button', { name: 'Revert' }));
    await waitFor(() => expect(screen.queryByTestId('what-if-scenario')).toBeNull());
    expect(screen.getByText('Saved result')).toBeInTheDocument();
    expect((screen.getAllByRole('checkbox')[0] as HTMLInputElement).checked).toBe(false);
  });

  it('explains a failure without implying the stored check changed', async () => {
    exploreWithoutSources.mockRejectedValue(new Error('boom'));
    renderPanel();
    expect(await screen.findByRole('alert')).toHaveTextContent('The saved check result is not affected');
  });
});
