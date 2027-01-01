import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';

const { getRunDossier } = vi.hoisted(() => ({ getRunDossier: vi.fn() }));
vi.mock('../../../shared/api/endpoints', () => ({ getRunDossier }));

import { DossierBlock } from './DossierBlock';
import type { DecisionDossier } from '../../../shared/api/types';

const DOSSIER: DecisionDossier = {
  schema_version: 'decision-dossier-v1',
  case_id: 'scase_1',
  case_revision: 7,
  run_id: 'run_1',
  answer_id: 'ans_1',
  question: 'Should hERG stop us?',
  data_scope: { external_search: false, reason: 'unpublished', run_id: null },
  hypotheses: [{
    id: 'h1', statement: 'A blocks hERG at exposure', kind: 'mechanism', refutation_condition: 'x',
    status: 'weakened', status_reason: '', actor: 'model', run_id: 'run_1',
    evidence_for: [], evidence_against: [],
  }],
  open_uncertainties: [{ id: 'u1', kind: 'missing_exposure', description: 'no Cmax', severity: 'blocking',
    hypothesis_ids: ['h1'], status: 'open', resolution: '', resolving_refs: [], actor: 'model', run_id: 'run_1' }],
  next_tests: [],
  conclusion: { can_say: [{ text: 'In-house block is weak', evidence_ids: ['e2'], sources: ['context:c1'] }],
    cannot_say: ['whether A blocks at exposure'], what_would_change: ['a free Cmax'], approver: '', run_id: 'run_1' },
  trusted_conclusion: { basis: 'released', unpublished_proposal_present: false,
    can_say: [{ text: 'In-house block is weak', evidence_ids: ['e2'], sources: ['context:c1'] }],
    cannot_say: ['whether A blocks at exposure'], what_would_change: ['a free Cmax'] },
  coverage: { hypotheses: 1, with_any_source: 1, with_independent_direct_evidence: 1,
    with_counterevidence_considered: 0, open_uncertainties: 1, blocking_uncertainties: 1 },
  stop_reason: 'sufficient',
};

const PROPOSED_ONLY: DecisionDossier = {
  ...DOSSIER,
  conclusion: { ...DOSSIER.conclusion, status: 'proposed',
    can_say: [{ text: 'The block is strong and clinically relevant', evidence_ids: ['e1'], sources: ['obs_1'] }] },
  trusted_conclusion: { basis: 'none', unpublished_proposal_present: true, can_say: [], cannot_say: [], what_would_change: [] },
};

function renderBlock() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}><DossierBlock sessionId="ses_1" runId="run_1" /></QueryClientProvider>,
  );
}

describe('DossierBlock', () => {
  afterEach(() => getRunDossier.mockReset());

  it('shows the run dossier under the answer', async () => {
    getRunDossier.mockResolvedValue(DOSSIER);
    renderBlock();
    expect(await screen.findByRole('region', { name: 'Decision case file' })).toBeInTheDocument();
    expect(getRunDossier).toHaveBeenCalledWith('ses_1', 'run_1');
    expect(screen.getByText(/weakened; supporting 0, counter-evidence 0/)).toBeInTheDocument();
    expect(screen.getByText('whether A blocks at exposure')).toBeInTheDocument();
    expect(screen.getByText('a free Cmax')).toBeInTheDocument();
    expect(screen.getByText(/1 blocks the conclusion/)).toBeInTheDocument();
    expect(screen.getByText(/internal data only/)).toBeInTheDocument();
  });

  it('renders nothing for a dossier with nothing to show', async () => {
    getRunDossier.mockResolvedValue({ ...DOSSIER, hypotheses: [],
      trusted_conclusion: { ...DOSSIER.trusted_conclusion, can_say: [], cannot_say: [] } });
    const { container } = renderBlock();
    await vi.waitFor(() => expect(getRunDossier).toHaveBeenCalled());
    expect(container.querySelector('section')).toBeNull();
  });

  it('never presents a withheld proposal as what the case can say', async () => {
    getRunDossier.mockResolvedValue(PROPOSED_ONLY);
    renderBlock();
    expect(await screen.findByTestId('conclusion-basis')).toHaveTextContent('No approved conclusion yet');
    expect(screen.queryByText('Can be said')).toBeNull();
    expect(screen.queryByText(/clinically relevant/)).toBeNull();
  });

  it('says when it shows an earlier published conclusion instead of the newest proposal', async () => {
    getRunDossier.mockResolvedValue({
      ...PROPOSED_ONLY,
      trusted_conclusion: { basis: 'earlier_release', unpublished_proposal_present: true,
        can_say: [{ text: 'The model scores A above its cut-off', evidence_ids: ['e0'], sources: ['obs_1'] }],
        cannot_say: [], what_would_change: [] },
    });
    renderBlock();
    expect(await screen.findByText('The model scores A above its cut-off', { exact: false })).toBeInTheDocument();
    expect(screen.getByTestId('conclusion-basis')).toHaveTextContent('approved earlier');
    expect(screen.queryByText(/clinically relevant/)).toBeNull();
  });
});
