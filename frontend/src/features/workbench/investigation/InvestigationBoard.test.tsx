import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const {
  listScientificCases, getScientificCase, addScientificCaseContext, getScientificCaseEvents,
  setScientificCaseScope, getCaseRunChanges,
} = vi.hoisted(() => ({
  listScientificCases: vi.fn(),
  getScientificCase: vi.fn(),
  addScientificCaseContext: vi.fn(),
  getScientificCaseEvents: vi.fn(),
  setScientificCaseScope: vi.fn(),
  getCaseRunChanges: vi.fn(),
}));
vi.mock('../../../shared/api/endpoints', () => ({
  listScientificCases, getScientificCase, addScientificCaseContext, getScientificCaseEvents,
  setScientificCaseScope, getCaseRunChanges,
}));

import { InvestigationBoard } from './InvestigationBoard';
import type { ScientificCase } from '../../../shared/api/types';

const CASE: ScientificCase = {
  schema_version: 'scientific-case-v1',
  case_id: 'scase_1',
  session_id: 'ses_1',
  subject_key: 'analysis:ana_1',
  question: 'Should hERG stop us developing compound A?',
  decision_context: '',
  subject_refs: ['analysis:ana_1'],
  requester: 'user-1',
  data_scope: { external_search: true, reason: '', run_id: null },
  status: 'open',
  context: [{ id: 'c1', key: 'patch_clamp_ic50', value: '30 µM', note: '', actor: 'user', run_id: null }],
  hypotheses: [
    { id: 'h1', statement: 'A blocks hERG at relevant exposure', kind: 'mechanism',
      refutation_condition: 'IC50 far above free Cmax', status: 'weakened',
      status_reason: 'in-house data shows weak block', actor: 'model', run_id: 'run_1' },
  ],
  evidence: [
    { id: 'e1', claim: 'The model scores A as a likely blocker', source_class: 'predictor_fact',
      source_ref: 'observation:obs_1', stance: 'supports', directness: 'direct', hypothesis_ids: ['h1'],
      locator: null, scope: { endpoint: 'herg' }, actor: 'model', run_id: 'run_1' },
    { id: 'e2', claim: 'In-house IC50 is 30 µM', source_class: 'user_supplied', source_ref: 'context:c1',
      stance: 'contradicts', directness: 'direct', hypothesis_ids: ['h1'], locator: null, scope: {},
      actor: 'model', run_id: 'run_2' },
  ],
  uncertainties: [
    { id: 'u1', kind: 'missing_exposure', description: 'No free Cmax known', severity: 'blocking',
      hypothesis_ids: ['h1'], status: 'open', resolution: '', resolving_refs: [], actor: 'model', run_id: 'run_1' },
  ],
  actions: [],
  next_tests: [
    { id: 't1', test: 'Measure free Cmax at the intended dose', rationale: 'Sets the margin',
      discriminates: ['h1'], expected_readouts: ['a margin above 30-fold weakens h1'], actor: 'model', run_id: 'run_2' },
  ],
  conclusion: { can_say: [{ text: 'In-house block is weak', evidence_ids: ['e2'] }],
    cannot_say: ['whether A is safe'], what_would_change: ['a free Cmax near 30 µM'], approver: '', run_id: 'run_2' },
  trusted_conclusion: { basis: 'released', unpublished_proposal_present: false,
    can_say: [{ text: 'In-house block is weak', evidence_ids: ['e2'] }],
    cannot_say: ['whether A is safe'], what_would_change: ['a free Cmax near 30 µM'] },
  runs: [{ run_id: 'run_1', goal: 'q', stop_reason: 'sufficient', answer_id: 'ans_1' }],
  coverage: { hypotheses: 1, with_any_source: 1, with_independent_direct_evidence: 1,
    with_counterevidence_considered: 1, open_uncertainties: 1, blocking_uncertainties: 1 },
  revision: 9,
  created_at: '2026-09-25T00:00:00Z',
  updated_at: '2026-09-25T00:00:00Z',
};

const SECTION = { added: [], changed: [], kept: [], removed: [] };
const CHANGES = {
  schema_version: 'case-changes-v1' as const, case_id: 'scase_1', run_id: 'run_2', previous_run_id: 'run_1',
  from_revision: 5, to_revision: 9, subject: { subject_key: 'activity:abc', kept: true },
  updates_by_actor: { model: 3, server: 1 }, operations: [],
  context: SECTION,
  hypotheses: { ...SECTION, changed: [{ id: 'h1', statement: 's', status: 'weakened', status_reason: 'weak block',
    actor: 'model', changes: [{ field: 'status', before: 'open', after: 'weakened' }] }] },
  evidence: SECTION, uncertainties: SECTION, next_tests: SECTION,
  conclusion: { changed: false, before: null, after: {}, released_kept: null },
  data_scope: { changed: false, before: null, after: {} }, run: {},
  artifacts: { compared: true, reason: null, added: [], changed: [], removed: [],
    kept: [{ kind: 'screening', source_id: 'scr_1', content_sha256: 'a'.repeat(64) }] },
};

function renderBoard() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <InvestigationBoard sessionId="ses_1" />
    </QueryClientProvider>,
  );
}

describe('InvestigationBoard', () => {
  beforeEach(() => {
    getCaseRunChanges.mockResolvedValue(CHANGES);
  });

  afterEach(() => {
    listScientificCases.mockReset();
    getScientificCase.mockReset();
    addScientificCaseContext.mockReset();
    getScientificCaseEvents.mockReset();
    setScientificCaseScope.mockReset();
    getCaseRunChanges.mockReset();
  });

  const summary = { ...CASE, hypotheses: 1, evidence: 2, open_uncertainties: 1, runs: 1, external_search: true };

  it('shows the case history, newest first, only when asked', async () => {
    listScientificCases.mockResolvedValue({ cases: [summary] });
    getScientificCase.mockResolvedValue(CASE);
    getScientificCaseEvents.mockResolvedValue({ case_id: 'scase_1', events: [
      { op: 'open', payload: { question: 'Should hERG stop us?' }, actor: 'server', at: '2026-09-25T00:00:00Z', run_id: 'run_1', revision: 1 },
      { op: 'add_context', payload: { key: 'patch_clamp_ic50', value: '30 µM' }, actor: 'user', at: '2026-09-25T01:00:00Z', run_id: null, revision: 2 },
      { op: 'revise_hypothesis', payload: { hypothesis_id: 'h1', status: 'weakened', reason: 'weak block' }, actor: 'model', at: '2026-09-25T02:00:00Z', run_id: 'run_2', revision: 3 },
    ] });
    renderBoard();

    await screen.findByText('Should hERG stop us developing compound A?');
    expect(getScientificCaseEvents).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole('button', { name: /View history/ }));
    const history = await screen.findByRole('list', { name: 'Case file history' });
    const items = history.querySelectorAll('li');
    expect(items).toHaveLength(3);
    expect(items[0]).toHaveTextContent('#3 hypothesis updated · model');
    expect(items[0]).toHaveTextContent('h1 → weakened: weak block');
    expect(items[1]).toHaveTextContent('#2 context added · researcher');
    expect(items[2]).toHaveTextContent('#1 case file opened · server');
  });

  it('keeps a proposal no published answer carries out of "Can be said"', async () => {
    const proposed: ScientificCase = {
      ...CASE,
      conclusion: { ...CASE.conclusion, status: 'proposed',
        can_say: [{ text: 'A blocks hERG at relevant exposure', evidence_ids: ['e1'] }] },
      trusted_conclusion: { basis: 'none', unpublished_proposal_present: true,
        can_say: [], cannot_say: [], what_would_change: [] },
    };
    listScientificCases.mockResolvedValue({ cases: [summary] });
    getScientificCase.mockResolvedValue(proposed);
    renderBoard();

    expect(await screen.findByTestId('conclusion-basis')).toHaveTextContent('No approved conclusion yet');
    expect(screen.queryByText('Can be said')).toBeNull();
    // The proposal is reachable, closed, under its own label.
    const details = screen.getByTestId('unpublished-proposal');
    expect(details).toHaveTextContent('Proposal not approved (not a conclusion)');
    expect(details.hasAttribute('open')).toBe(false);
  });

  it('lets the researcher restrict the case to internal data, with a reason', async () => {
    listScientificCases.mockResolvedValue({ cases: [summary] });
    getScientificCase.mockResolvedValue(CASE);
    setScientificCaseScope.mockResolvedValue(CASE);
    renderBoard();

    expect(await screen.findByText('Requested by: user-1')).toBeInTheDocument();
    const restrict = screen.getByRole('button', { name: 'Internal data only' });
    expect(restrict).toBeDisabled();
    fireEvent.change(screen.getByLabelText('Reason for the limit'), { target: { value: 'unpublished structure' } });
    fireEvent.click(restrict);
    await waitFor(() => expect(setScientificCaseScope).toHaveBeenCalledWith(
      'ses_1', 'scase_1', { external_search: false, reason: 'unpublished structure' },
    ));
  });

  it('states a restricted scope and can lift it', async () => {
    const restricted = { ...CASE, data_scope: { external_search: false, reason: 'unpublished structure', run_id: null } };
    listScientificCases.mockResolvedValue({ cases: [{ ...summary, external_search: false }] });
    getScientificCase.mockResolvedValue(restricted);
    setScientificCaseScope.mockResolvedValue(CASE);
    renderBoard();

    expect(await screen.findByText(/Internal data only: unpublished structure/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Allow external literature search' }));
    await waitFor(() => expect(setScientificCaseScope).toHaveBeenCalledWith(
      'ses_1', 'scase_1', { external_search: true },
    ));
  });

  it('shows the case: question, evidence for and against, unknowns and what would change it', async () => {
    listScientificCases.mockResolvedValue({ cases: [{ ...CASE, hypotheses: 1, evidence: 2, open_uncertainties: 1, runs: 1 }] });
    getScientificCase.mockResolvedValue(CASE);
    renderBoard();

    expect(await screen.findByText('Should hERG stop us developing compound A?')).toBeInTheDocument();
    expect(screen.getByText('weakened')).toBeInTheDocument();
    expect(screen.getByText('Supporting (1)')).toBeInTheDocument();
    expect(screen.getByText('Counter-evidence (1)')).toBeInTheDocument();
    // A model score is labelled as a model signal, never as independent evidence.
    expect(screen.getByText(/A signal about the model, not independent evidence/)).toBeInTheDocument();
    expect(screen.getByText(/missing_exposure · blocks the conclusion/)).toBeInTheDocument();
    expect(screen.getByText('a free Cmax near 30 µM')).toBeInTheDocument();
    expect(screen.getByText('Measure free Cmax at the intended dose')).toBeInTheDocument();
    expect(screen.getByText(/not merged into one score/)).toBeInTheDocument();
  });

  it('files researcher context against the open case', async () => {
    listScientificCases.mockResolvedValue({ cases: [{ ...CASE, hypotheses: 1, evidence: 2, open_uncertainties: 1, runs: 1 }] });
    getScientificCase.mockResolvedValue(CASE);
    addScientificCaseContext.mockResolvedValue(CASE);
    renderBoard();

    await screen.findByText('Should hERG stop us developing compound A?');
    fireEvent.change(screen.getByLabelText('Data type'), { target: { value: 'free_cmax' } });
    fireEvent.change(screen.getByLabelText('Value'), { target: { value: '0.05 µM' } });
    fireEvent.click(screen.getByRole('button', { name: 'Add to the case file' }));
    await waitFor(() => expect(addScientificCaseContext).toHaveBeenCalledWith(
      'ses_1', 'scase_1', { key: 'free_cmax', value: '0.05 µM' },
    ));
  });

  it('shows the subject and what the latest turn changed and kept', async () => {
    const twoRuns = {
      ...CASE,
      subject_key: 'activity:abc',
      subject: { kind: 'activity_screening', identity: {
        canonical_smiles: 'CCO', target: { target_id: 'EGFR', variant: 'T790M' }, assay_context: 'IC50|binding' } },
      runs: [...CASE.runs, { run_id: 'run_2', goal: 'q2', stop_reason: 'sufficient', answer_id: 'ans_2' }],
    };
    listScientificCases.mockResolvedValue({ cases: [summary] });
    getScientificCase.mockResolvedValue(twoRuns);
    getCaseRunChanges.mockResolvedValue(CHANGES);
    renderBoard();

    expect(await screen.findByLabelText('Subject of the case file')).toHaveTextContent('CCO · target EGFR (T790M) · IC50|binding');
    const changed = await screen.findByRole('list', { name: 'Changed' });
    expect(getCaseRunChanges).toHaveBeenCalledWith('ses_1', 'scase_1', 'run_2');
    expect(changed).toHaveTextContent('h1: open → weakened');
    expect(screen.getByRole('list', { name: 'Keep as is' })).toHaveTextContent('same hash aaaaaaaaaaaa');
    fireEvent.change(screen.getByLabelText('Choose a turn'), { target: { value: 'run_1' } });
    await waitFor(() => expect(getCaseRunChanges).toHaveBeenCalledWith('ses_1', 'scase_1', 'run_1'));
  });

  it('says plainly when the session has no case', async () => {
    listScientificCases.mockResolvedValue({ cases: [] });
    renderBoard();
    expect(await screen.findByText(/no investigation case file yet/i)).toBeInTheDocument();
    expect(getScientificCase).not.toHaveBeenCalled();
  });
});
