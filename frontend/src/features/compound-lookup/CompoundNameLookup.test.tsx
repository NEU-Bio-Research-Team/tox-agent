import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { ApiError, type CompoundNameResult } from '../../shared/api/types';
import { CompoundNameLookup } from './CompoundNameLookup';

const resolveCompoundName = vi.hoisted(() => vi.fn());
vi.mock('../../shared/api/endpoints', () => ({ resolveCompoundName }));

const cyanides: CompoundNameResult = {
  query: 'xyanua',
  terms: ['cyanide', 'hydrogen cyanide', 'sodium cyanide', 'potassium cyanide'],
  status: 'found',
  candidates: [
    {
      cid: 5975, name: 'Cyanide', matched_term: 'cyanide', smiles: '[C-]#N', formula: 'CN-',
      molecular_weight: 26.017, inchikey: 'XFXPMWWXUTWYJX-UHFFFAOYSA-N', charge: -1, heavy_atoms: 2,
      caution_codes: ['charged', 'very_small'], canonical_url: 'https://pubchem.ncbi.nlm.nih.gov/compound/5975',
    },
    {
      cid: 768, name: 'Hydrogen Cyanide', matched_term: 'hydrogen cyanide', smiles: 'C#N', formula: 'CHN',
      molecular_weight: 27.025, inchikey: 'LELOWRISYMNNSU-UHFFFAOYSA-N', charge: 0, heavy_atoms: 2,
      caution_codes: ['very_small'], canonical_url: 'https://pubchem.ncbi.nlm.nih.gov/compound/768',
    },
    {
      cid: 8929, name: null, matched_term: 'sodium cyanide', smiles: '[C-]#N.[Na+]', formula: 'CNNa',
      molecular_weight: 49.007, inchikey: null, charge: 0, heavy_atoms: 3,
      caution_codes: ['multi_component', 'very_small'], canonical_url: 'https://pubchem.ncbi.nlm.nih.gov/compound/8929',
    },
  ],
  not_found: ['potassium cyanide'],
  truncated: false,
  source: { provider: 'pubchem', retrieved_at: '2026-12-30T09:00:00+00:00' },
};

const search = () => fireEvent.click(screen.getByRole('button', { name: /Search PubChem/i }));

describe('CompoundNameLookup', () => {
  beforeEach(() => resolveCompoundName.mockReset());

  it('sends nothing until the person asks, and then only the name', async () => {
    resolveCompoundName.mockResolvedValue(cyanides);
    render(<CompoundNameLookup initialName="xyanua" onUseSmiles={vi.fn()} />);
    expect(screen.getByLabelText('Substance name')).toHaveValue('xyanua');
    expect(resolveCompoundName).not.toHaveBeenCalled();
    expect(screen.getByText(/Only the substance name is sent to PubChem/)).toBeInTheDocument();

    search();
    await screen.findByText(/Found 3 structures/);
    expect(resolveCompoundName).toHaveBeenCalledExactlyOnceWith('xyanua');
  });

  it('lists every candidate with what is needed to check it, and chooses none', async () => {
    resolveCompoundName.mockResolvedValue(cyanides);
    const onUseSmiles = vi.fn();
    render(<CompoundNameLookup initialName="xyanua" onUseSmiles={onUseSmiles} />);
    search();
    await screen.findByText(/Found 3 structures for «xyanua»/);

    expect(screen.getByText(/searched: cyanide, hydrogen cyanide, sodium cyanide, potassium cyanide/)).toBeInTheDocument();
    expect(screen.getByText('Cyanide')).toBeInTheDocument();
    expect(screen.getByText('[C-]#N')).toBeInTheDocument();
    expect(screen.getByText('C#N')).toBeInTheDocument();
    expect(screen.getByText('[C-]#N.[Na+]')).toBeInTheDocument();
    expect(screen.getByRole('link', { name: /PubChem CID 5975/ })).toHaveAttribute(
      'href', 'https://pubchem.ncbi.nlm.nih.gov/compound/5975',
    );
    // a record with no title says so, instead of borrowing the search term
    expect(screen.getByText('PubChem lists no name for this record')).toBeInTheDocument();
    expect(screen.getByText(/ion \(charged\); very small/)).toBeInTheDocument();
    expect(screen.getByText(/multi-component \(salt or mixture\)/)).toBeInTheDocument();
    expect(screen.getByText(/PubChem has no record for: potassium cyanide/)).toBeInTheDocument();
    expect(onUseSmiles).not.toHaveBeenCalled();
  });

  it('prefills the SMILES of the one candidate the person chooses, and only that', async () => {
    resolveCompoundName.mockResolvedValue(cyanides);
    const onUseSmiles = vi.fn();
    render(<CompoundNameLookup initialName="xyanua" onUseSmiles={onUseSmiles} />);
    search();
    await screen.findByText(/Found 3 structures/);

    fireEvent.click(screen.getByRole('button', { name: 'Use structure Hydrogen Cyanide' }));
    expect(onUseSmiles).toHaveBeenCalledExactlyOnceWith('C#N');
    expect(screen.getByRole('button', { name: 'Use structure Hydrogen Cyanide' })).toHaveTextContent('Added to the SMILES box');
  });

  it('searches when Enter is pressed in the field', async () => {
    resolveCompoundName.mockResolvedValue(cyanides);
    render(<CompoundNameLookup onUseSmiles={vi.fn()} />);
    const field = screen.getByLabelText('Substance name');
    expect(screen.getByRole('button', { name: /Search PubChem/i })).toBeDisabled();
    fireEvent.change(field, { target: { value: '  paracetamol ' } });
    fireEvent.submit(field.closest('form')!);
    await waitFor(() => expect(resolveCompoundName).toHaveBeenCalledExactlyOnceWith('paracetamol'));
  });

  it('says plainly when PubChem holds nothing under the name', async () => {
    resolveCompoundName.mockResolvedValue({ ...cyanides, query: 'zzqqxx', terms: ['zzqqxx'], status: 'not_found', candidates: [], not_found: ['zzqqxx'] });
    render(<CompoundNameLookup initialName="zzqqxx" onUseSmiles={vi.fn()} />);
    search();
    expect(await screen.findByText(/PubChem has no record for «zzqqxx»/)).toBeInTheDocument();
  });

  it('does not mistake an outage for a missing substance', async () => {
    resolveCompoundName.mockResolvedValue({ ...cyanides, status: 'unavailable', candidates: [], not_found: [], source: null });
    render(<CompoundNameLookup initialName="aspirin" onUseSmiles={vi.fn()} />);
    search();
    expect(await screen.findByText(/PubChem could not be reached. It is unknown whether/)).toBeInTheDocument();
    expect(screen.queryByText(/has no record for/)).not.toBeInTheDocument();
  });

  it('tells a deployment without the feature, and a pasted structure, apart', async () => {
    resolveCompoundName.mockRejectedValueOnce(
      new ApiError(503, { error: { code: 'capability_unavailable', message: 'x', retryable: true, details: {} } }),
    );
    render(<CompoundNameLookup initialName="aspirin" onUseSmiles={vi.fn()} />);
    search();
    expect(await screen.findByRole('alert')).toHaveTextContent('Name-based structure lookup is not enabled');

    resolveCompoundName.mockRejectedValueOnce(
      new ApiError(400, { error: { code: 'invalid_request', message: 'x', retryable: false, details: {} } }),
    );
    search();
    await waitFor(() => expect(screen.getByRole('alert')).toHaveTextContent('Enter only a substance name'));
  });

  it('shows the cut-off when there are more records than were listed', async () => {
    resolveCompoundName.mockResolvedValue({ ...cyanides, truncated: true, not_found: [] });
    render(<CompoundNameLookup initialName="glucose" onUseSmiles={vi.fn()} />);
    search();
    expect(await screen.findByText(/There are more records/)).toBeInTheDocument();
  });
});
