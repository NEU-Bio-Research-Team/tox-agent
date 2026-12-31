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
  const base = OUTCOME('undetermined', 'chưa phân định', 2);
  const none = exclude.length === 0;
  return {
    schema_version: 'standing-scenario-v1', label: 'hypothetical', record_changed: false,
    observation_id: 'obs_1', base,
    scenario: none ? base : OUTCOME('corroborated', 'được ủng hộ', 1),
    changed: none ? [] : ['verdict', 'independent_origins'], unchanged: ['model_prediction'],
    asked: exclude, set_aside: exclude.map((ref) => ({ ref, reason: 'named' as const })),
    unknown_refs: [], missing: [],
    sources: SOURCES.map((source) => ({ ...source, set_aside: exclude.includes(source.ref) })),
    sentence: none ? 'Chưa bỏ nguồn nào.' : 'Bỏ 1 nguồn làm kết luận đổi từ “chưa phân định” sang “được ủng hộ”.',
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
    expect(await screen.findByTestId('what-if-base')).toHaveTextContent('chưa phân định · 2 nguồn độc lập');
    expect(screen.getByText('Kết quả đã lưu')).toBeInTheDocument();
    expect(screen.queryByTestId('what-if-scenario')).toBeNull();
    expect(screen.getAllByRole('checkbox')).toHaveLength(2);
    expect(screen.getByRole('button', { name: 'Hoàn nguyên' })).toBeDisabled();
    expect(exploreWithoutSources).toHaveBeenCalledWith('ses_1', 'obs_1', []);
  });

  it('sets a source aside on a copy, says it is a hypothesis, and restores with one click', async () => {
    exploreWithoutSources.mockImplementation(async (_s: string, _o: string, exclude: string[]) => scenario(exclude));
    renderPanel();
    fireEvent.click((await screen.findAllByRole('checkbox'))[0]);

    expect(await screen.findByTestId('what-if-scenario')).toHaveTextContent('được ủng hộ · 1 nguồn độc lập');
    expect(screen.getByText('Giả định — không phải kết quả đã lưu')).toBeInTheDocument();
    // What stays true is stated, not implied.
    expect(screen.getByText('không đổi')).toBeInTheDocument();
    expect(screen.getByTestId('what-if-base')).toHaveTextContent('chưa phân định');
    expect(screen.getByText(/Thay đổi: kết luận đối chiếu, số nguồn độc lập\./)).toBeInTheDocument();
    expect(exploreWithoutSources).toHaveBeenLastCalledWith('ses_1', 'obs_1', ['evd_d1']);

    fireEvent.click(screen.getByRole('button', { name: 'Hoàn nguyên' }));
    await waitFor(() => expect(screen.queryByTestId('what-if-scenario')).toBeNull());
    expect(screen.getByText('Kết quả đã lưu')).toBeInTheDocument();
    expect((screen.getAllByRole('checkbox')[0] as HTMLInputElement).checked).toBe(false);
  });

  it('explains a failure without implying the stored check changed', async () => {
    exploreWithoutSources.mockRejectedValue(new Error('boom'));
    renderPanel();
    expect(await screen.findByRole('alert')).toHaveTextContent('Kết quả kiểm tra đã lưu không bị ảnh hưởng');
  });
});
