import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter } from 'react-router';
import { afterEach, describe, expect, it, vi } from 'vitest';

afterEach(cleanup);
import type { AnalysisProjection } from '../../shared/api/types';

const {
  quickPredict,
  quickPredictBatch,
  quickPredictCapabilities,
  recognizeStructure,
  explainPrediction,
  resolveCompoundName,
} = vi.hoisted(() => ({
  quickPredict: vi.fn(),
  quickPredictBatch: vi.fn(),
  quickPredictCapabilities: vi.fn(),
  recognizeStructure: vi.fn(),
  explainPrediction: vi.fn(),
  resolveCompoundName: vi.fn(),
}));
vi.mock('../../shared/api/endpoints', () => ({
  quickPredict,
  quickPredictBatch,
  quickPredictCapabilities,
  recognizeStructure,
  explainPrediction,
  resolveCompoundName,
}));

const { getEndpointSelection, getExpertModeEnabled, setEndpointSelection } = vi.hoisted(() => ({ getEndpointSelection: vi.fn(), getExpertModeEnabled: vi.fn(), setEndpointSelection: vi.fn() }));
vi.mock('../../shared/lib/preferences', () => ({ getEndpointSelection, getExpertModeEnabled, setEndpointSelection }));

import { QuickPredictContent } from './QuickPredictPage';

const FIXTURE: AnalysisProjection = {
  analysis_id: 'ana_x',
  input_smiles: 'CCO',
  canonical_smiles: 'CCO',
  requested_endpoints: ['herg', 'tox21'],
  served_endpoints: ['herg', 'tox21'],
  unavailable_endpoints: [],
  sections: {
    herg: {
      measurement: 'hERG channel blockade liability',
      probability_blocker: 0.73,
      label: 'blocker',
      threshold: 0.5,
      threshold_source: 'model_default',
      model_id: 'm',
    },
  },
  applicability: { status: 'ok', method: 'element_rules_v1', reasons: [] },
  provenance: { content_sha256: 'abc' },
  policy_snapshot: {},
  required_limitations: ['uncalibrated_probability'],
  created_at: '2026-09-06T00:00:00Z',
};

const CAPS = {
  capability_version: 'predict-capabilities-v2' as const,
  default_endpoints: ['herg', 'tox21'] as const,
  served_endpoints: ['herg', 'tox21'] as const,
  endpoints: [
    { id: 'herg' as const, display_name: 'hERG blockade', enabled: true, model_id: 'm', supports_explanation: true, explanation_target_required: false, tasks: [], blocked_reason: null },
    { id: 'tox21' as const, display_name: 'Tox21 assays', enabled: true, model_id: 'm', supports_explanation: true, explanation_target_required: true, tasks: ['SR-p53'], blocked_reason: null },
    { id: 'clintox' as const, display_name: 'Clinical toxicity', enabled: false, model_id: null, supports_explanation: false, explanation_target_required: false, tasks: [], blocked_reason: 'Unavailable' },
  ],
  models: [], predictor_id: 'toxpred-local', ocr_available: false,
};

function renderPage() {
  return render(
    <MemoryRouter>
      <QuickPredictContent />
    </MemoryRouter>,
  );
}

describe('QuickPredictPage', () => {
  afterEach(() => {
    vi.clearAllMocks();
  });

  it('renders the analysis panel from the quickPredict result', async () => {
    getExpertModeEnabled.mockReturnValue(false);
    quickPredictCapabilities.mockResolvedValue(CAPS);
    quickPredict.mockResolvedValue({ ...FIXTURE, analysis_id: null, persisted: false });

    renderPage();
    fireEvent.change(screen.getByLabelText('SMILES string'), { target: { value: 'CCO' } });
    fireEvent.click(screen.getByRole('button', { name: 'Analyse' }));

    await waitFor(() => expect(quickPredict).toHaveBeenCalledOnce());
    expect(quickPredict.mock.calls[0][0]).toMatchObject({ smiles: 'CCO', endpoints: ['herg', 'tox21'] });
    expect(await screen.findByRole('heading', { name: 'hERG' })).toBeInTheDocument();
  });

  it('disables an unavailable endpoint from the capability inventory', async () => {
    getExpertModeEnabled.mockReturnValue(false);
    quickPredictCapabilities.mockResolvedValue(CAPS);

    renderPage();
    await waitFor(() => expect(quickPredictCapabilities).toHaveBeenCalled());
    const clintox = screen.getByRole('checkbox', { name: /ClinTox/ });
    await waitFor(() => expect(clintox).toBeDisabled());
    expect(clintox).not.toBeChecked();
  });

  it('hides the threshold override field for a non-expert', async () => {
    getExpertModeEnabled.mockReturnValue(false);
    quickPredictCapabilities.mockResolvedValue(CAPS);

    renderPage();
    fireEvent.click(screen.getByRole('button', { name: /Advanced options/ }));
    expect(screen.queryByLabelText(/override hERG threshold/i)).not.toBeInTheDocument();
  });

  it('runs a batch and renders one panel per result plus the error list', async () => {
    getExpertModeEnabled.mockReturnValue(false);
    quickPredictCapabilities.mockResolvedValue(CAPS);
    quickPredictBatch.mockResolvedValue({
      count: 3,
      results: [
        { ...FIXTURE, analysis_id: null, persisted: false, canonical_smiles: 'CCO' },
        { ...FIXTURE, analysis_id: null, persisted: false, canonical_smiles: 'CCN' },
      ],
      errors: [{ index: 1, input_smiles: 'nope', error: 'invalid_smiles', detail: '' }],
    });

    renderPage();
    const batchToggle = screen.getByRole('button', { name: 'List' });
    fireEvent.click(batchToggle);
    await waitFor(() => expect(batchToggle).toHaveAttribute('aria-pressed', 'true'));
    fireEvent.change(await screen.findByLabelText('SMILES list'), {
      target: { value: 'CCO\nnope\nCCN' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Analyse' }));

    await waitFor(() => expect(quickPredictBatch).toHaveBeenCalledOnce());
    expect(quickPredictBatch.mock.calls[0][0].smiles).toEqual(['CCO', 'nope', 'CCN']);
    expect(await screen.findByText(/1 failed molecule/)).toBeInTheDocument();
    expect(screen.getAllByRole('heading', { name: 'hERG' })).toHaveLength(2);
  });

  it('keeps Analyze disabled until there is something to send', async () => {
    getExpertModeEnabled.mockReturnValue(false);
    quickPredictCapabilities.mockResolvedValue(CAPS);

    renderPage();
    const analyze = screen.getByRole('button', { name: 'Analyse' });
    expect(analyze).toBeDisabled();
    fireEvent.click(screen.getByRole('button', { name: /Aspirin/ }));
    expect(screen.getByLabelText('SMILES string')).toHaveValue('CC(=O)Oc1ccccc1C(=O)O');
    expect(analyze).toBeEnabled();
  });

  it('says so when image recognition is not enabled on the deployment', async () => {
    getExpertModeEnabled.mockReturnValue(false);
    quickPredictCapabilities.mockResolvedValue(CAPS);

    renderPage();
    const tab = screen.getByRole('tab', { name: 'Image' });
    fireEvent.mouseDown(tab);
    fireEvent.click(tab);
    expect(await screen.findByText(/Structure recognition from images is not enabled/)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Choose an image/ })).toBeDisabled();
  });

  it('looks a name up, and fills the SMILES tab only with the structure the person chooses', async () => {
    getExpertModeEnabled.mockReturnValue(false);
    quickPredictCapabilities.mockResolvedValue(CAPS);
    resolveCompoundName.mockResolvedValue({
      query: 'paracetamol', terms: ['paracetamol'], status: 'found', not_found: [], truncated: false,
      source: { provider: 'pubchem', retrieved_at: '2026-12-30T09:00:00+00:00' },
      candidates: [{
        cid: 1983, name: 'Acetaminophen', matched_term: 'paracetamol', smiles: 'CC(=O)NC1=CC=C(O)C=C1',
        formula: 'C8H9NO2', molecular_weight: 151.16, inchikey: 'RZVAJINKPMORJF-UHFFFAOYSA-N', charge: 0,
        heavy_atoms: 11, caution_codes: [], canonical_url: 'https://pubchem.ncbi.nlm.nih.gov/compound/1983',
      }],
    });

    renderPage();
    const tab = screen.getByRole('tab', { name: 'Name' });
    fireEvent.mouseDown(tab);
    fireEvent.click(tab);
    fireEvent.change(await screen.findByLabelText('Substance name'), { target: { value: 'paracetamol' } });
    fireEvent.click(screen.getByRole('button', { name: /Search PubChem/ }));
    await screen.findByText('Acetaminophen');
    // nothing is analysed or even filled in until a candidate is chosen
    expect(quickPredict).not.toHaveBeenCalled();

    fireEvent.click(screen.getByRole('button', { name: 'Use structure Acetaminophen' }));
    expect(await screen.findByLabelText('SMILES string')).toHaveValue('CC(=O)NC1=CC=C(O)C=C1');
    expect(screen.getByRole('button', { name: 'Analyse' })).toBeEnabled();
    expect(quickPredict).not.toHaveBeenCalled();
  });

  it('starts on the declared default model, not the first one listed, and names each release', async () => {
    getExpertModeEnabled.mockReturnValue(false);
    const model = (id: string, extra: Record<string, unknown>) => ({
      model_id: id, capabilities: ['herg', 'tox21'], loaded: true, required: false, detail: '', blocked_reason: null, ...extra,
    });
    // Listed by identifier, so the quick release comes first.
    const models = [
      model('herg-tox21-chemberta-quick-v1', { display_name: 'ChemBERTa quick', notes: 'Short training run.', default_for: [] }),
      model('herg-tox21-chemberta-v1', { display_name: 'ChemBERTa full', notes: 'The standard release.', default_for: ['herg', 'tox21'] }),
    ];
    quickPredictCapabilities.mockResolvedValue({
      ...CAPS,
      endpoints: CAPS.endpoints.map((endpoint) => (endpoint.enabled ? { ...endpoint, models } : endpoint)),
    });
    quickPredict.mockResolvedValue({ ...FIXTURE, analysis_id: null, persisted: false });

    renderPage();
    fireEvent.click(screen.getByRole('button', { name: /Advanced options/ }));
    const select = (await screen.findByLabelText('Model for hERG')) as HTMLSelectElement;
    await waitFor(() => expect(select.value).toBe('herg-tox21-chemberta-v1'));
    expect(Array.from(select.options).map((option) => option.textContent)).toEqual([
      'ChemBERTa quick',
      'ChemBERTa full · default',
    ]);
    expect(screen.getAllByText('The standard release.').length).toBeGreaterThan(0);

    fireEvent.change(select, { target: { value: 'herg-tox21-chemberta-quick-v1' } });
    expect(screen.getAllByText('Short training run.').length).toBeGreaterThan(0);

    fireEvent.change(screen.getByLabelText('SMILES string'), { target: { value: 'CCO' } });
    fireEvent.click(screen.getByRole('button', { name: 'Analyse' }));
    await waitFor(() => expect(quickPredict).toHaveBeenCalledOnce());
    expect(quickPredict.mock.calls[0][0].model_selection).toMatchObject({
      herg: 'herg-tox21-chemberta-quick-v1',
      tox21: 'herg-tox21-chemberta-v1',
    });
  });

  it('sends a model choice only for the measurements that are asked for', async () => {
    // Every served measurement has a default model, ClinTox included, but the default selection is hERG + Tox21.
    const model = (id: string, capability: string) => ({
      model_id: id, display_name: id, capabilities: [capability], loaded: true, required: false, detail: '', blocked_reason: null, notes: '', default_for: [capability],
    });
    quickPredictCapabilities.mockResolvedValue({
      ...CAPS,
      served_endpoints: ['herg', 'tox21', 'clintox'] as const,
      endpoints: [
        { ...CAPS.endpoints[0], models: [model('herg-model', 'herg')] },
        { ...CAPS.endpoints[1], models: [model('tox21-model', 'tox21')] },
        { ...CAPS.endpoints[2], enabled: true, blocked_reason: null, model_id: 'clintox-model', models: [model('clintox-model', 'clintox')] },
      ],
    });
    quickPredict.mockResolvedValue({ ...FIXTURE, analysis_id: null, persisted: false });
    renderPage();
    fireEvent.click(screen.getByRole('button', { name: /Advanced options/ }));
    const select = (await screen.findByLabelText('Model for hERG')) as HTMLSelectElement;
    await waitFor(() => expect(select.value).toBe('herg-model'));
    fireEvent.change(screen.getByLabelText('SMILES string'), { target: { value: 'CCO' } });
    fireEvent.click(screen.getByRole('button', { name: 'Analyse' }));
    await waitFor(() => expect(quickPredict).toHaveBeenCalledOnce());
    const call = quickPredict.mock.calls[0][0];
    expect(call.endpoints).toEqual(['herg', 'tox21']);
    expect(call.model_selection).toEqual({ herg: 'herg-model', tox21: 'tox21-model' });
  });

  it('shows the threshold override field for an expert', async () => {
    getExpertModeEnabled.mockReturnValue(true);
    quickPredictCapabilities.mockResolvedValue(CAPS);

    renderPage();
    fireEvent.click(screen.getByRole('button', { name: /Advanced options/ }));
    expect(screen.getByLabelText(/override hERG threshold/i)).toBeInTheDocument();
  });
});
