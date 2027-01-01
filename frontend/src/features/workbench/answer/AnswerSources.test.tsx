import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter } from 'react-router';
import { afterEach, describe, expect, it, vi } from 'vitest';
import type { Claim, EvidenceRecordView } from '../../../shared/api/types';

const { listAllEvidence, listKnowledgeAssets, createAnswerFigure, checkSourceStatus } = vi.hoisted(() => ({
  listAllEvidence: vi.fn(), listKnowledgeAssets: vi.fn(), createAnswerFigure: vi.fn(), checkSourceStatus: vi.fn(),
}));
vi.mock('../../../shared/api/endpoints', () => ({ listAllEvidence, listKnowledgeAssets, createAnswerFigure, checkSourceStatus }));

import { AnswerSources } from './AnswerSources';

function claim(overrides: Partial<Claim>): Claim {
  return {
    claim_id: 'clm_1',
    kind: 'scientific',
    text: 'hERG blockade is associated with QT prolongation.',
    transform: 'identity',
    citation_ids: [],
    ...overrides,
  };
}

function record(id: string, title: string): EvidenceRecordView {
  return {
    evidence_id: id,
    title,
    authors: ['A. Author'],
    published_at: '2021-04-01',
    source_type: 'literature',
    source_quality_tier: 'authoritative_secondary',
    identifier: { doi: '10.1/x' },
    canonical_url: 'https://europepmc.org/article/MED/1',
    abstract_or_excerpt: null,
    normalized_facts: {},
    status: 'accepted',
    rejection_reason: null,
    provider: 'europepmc',
    retrieved_at: '2026-09-06T00:00:00Z',
    content_sha256: 'x',
    untrusted_external_content: true,
  };
}

function renderSources(claims: Claim[], answerId?: string) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter>
        <AnswerSources claims={claims} sessionId="ses_1" answerId={answerId} />
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

afterEach(() => {
  cleanup();
  listAllEvidence.mockReset();
});

describe('AnswerSources', () => {
  it('shows a source for a claim that has no rendered value', async () => {
    // The gap this closes. `scientific` claims are not field-backed, so they
    // have no rendered_value, so linkifyClaims never anchors them and they
    // never became chips — and their citation appeared nowhere at all. The
    // one kind of claim a reader most needs a source for showed none.
    listAllEvidence.mockResolvedValue([record('evd_1', 'hERG and QT prolongation')]);
    renderSources([claim({ citation_ids: ['evd_1'], rendered_value: undefined })]);

    expect(await screen.findByText('hERG and QT prolongation')).toBeTruthy();
    expect(screen.getByText(/Cited sources \(1\)/)).toBeTruthy();
  });

  it('renders nothing at all when no claim cites anything', () => {
    const { container } = renderSources([claim({ citation_ids: [] })]);
    expect(container.textContent).toBe('');
    expect(listAllEvidence).not.toHaveBeenCalled();
  });

  it('lists one entry per source, in reading order, without repeats', async () => {
    listAllEvidence.mockResolvedValue([record('evd_1', 'First'), record('evd_2', 'Second')]);
    renderSources([
      claim({ claim_id: 'clm_1', citation_ids: ['evd_2', 'evd_1'] }),
      claim({ claim_id: 'clm_2', citation_ids: ['evd_1'] }),
    ]);

    await screen.findByText('Second');
    const items = screen.getAllByRole('listitem');
    expect(items).toHaveLength(2);
    expect(items[0].textContent).toContain('Second');
    expect(items[1].textContent).toContain('First');
  });

  it('shows the id when the record cannot be read, rather than dropping it', async () => {
    // A citation that disappears quietly is worse than one that admits it
    // could not be loaded: the reader would never know a claim was sourced.
    listAllEvidence.mockResolvedValue([]);
    renderSources([claim({ citation_ids: ['evd_missing'] })]);

    await waitFor(() => {
      expect(screen.getByText(/evidence evd_missing/)).toBeTruthy();
      expect(screen.getByText(/record could not be read/)).toBeTruthy();
    });
  });

  it('shows the record title as the provider gave it, not one composed here', async () => {
    listAllEvidence.mockResolvedValue([record('evd_1', 'An awkward <title> with punctuation')]);
    renderSources([claim({ citation_ids: ['evd_1'] })]);
    expect(await screen.findByText('An awkward <title> with punctuation')).toBeTruthy();
  });

  it('links each source to its evidence record', async () => {
    listAllEvidence.mockResolvedValue([record('evd_1', 'First')]);
    renderSources([claim({ citation_ids: ['evd_1'] })]);
    const link = await screen.findByRole('link', { name: 'First' });
    expect(link.getAttribute('href')).toBe('/s/ses_1/evidence/evd_1');
  });

  it('has a heading its list is labelled by', async () => {
    listAllEvidence.mockResolvedValue([record('evd_1', 'First')]);
    renderSources([claim({ citation_ids: ['evd_1'] })]);
    await screen.findByText('First');
    expect(screen.getByRole('region', { name: /Cited sources/ })).toBeTruthy();
  });
});

describe('a passage from a reviewed knowledge pack', () => {
  it('says it is background, that its pack is not approved, and that it is not a measurement', async () => {
    const id = 'evd_' + 'a'.repeat(32);
    listAllEvidence.mockResolvedValue([{
      ...record(id, 'A Data Analysis Pipeline Accounting for Artifacts in Tox21 qHTS'),
      provider: 'knowledge_pack',
      normalized_facts: { knowledge: { pack_id: 'K2', pack_approved: false, kind: 'general_principle' } },
    }]);
    renderSources([claim({ citation_ids: [id] })]);
    const note = await screen.findByTestId('background-note');
    expect(note).toHaveTextContent('pack K2 (not yet reviewed by the science team)');
    expect(note).toHaveTextContent('general principle — not a measurement of this compound');
  });

  it('shows no such note on an ordinary literature record', async () => {
    const id = 'evd_' + 'b'.repeat(32);
    listAllEvidence.mockResolvedValue([record(id, 'A paper')]);
    renderSources([claim({ citation_ids: [id] })]);
    await screen.findByText('A paper');
    expect(screen.queryByTestId('background-note')).toBeNull();
  });
});

describe('the figures of a cited paper', () => {
  it('lists them with how each may be shown and opens one under the answer on request', async () => {
    const id = 'evd_' + 'c'.repeat(32);
    listAllEvidence.mockResolvedValue([{ ...record(id, 'A Tox21 paper'), identifier: { pmid: '26811972' } }]);
    listKnowledgeAssets.mockResolvedValue({ assets: [
      { asset_ref: 'K4:PMID26811972:f4', label: 'Figure 4', display: { mode: 'link_only' } },
    ] });
    createAnswerFigure.mockResolvedValue({ figure_id: 'afg_1', kind: 'source_figure', revision: 1, created: true });
    renderSources([claim({ citation_ids: [id] })], 'ans_1');
    fireEvent.click(await screen.findByText('Figure from the paper'));
    await screen.findByText(/Figure 4/);
    expect(screen.getByTestId('source-figure-list')).toHaveTextContent('Figure 4 (link only)');
    expect(listKnowledgeAssets).toHaveBeenCalledWith({ pmid: '26811972' });
    fireEvent.click(screen.getByRole('button', { name: 'Open below the answer' }));
    await waitFor(() => expect(createAnswerFigure).toHaveBeenCalledWith(
      'ses_1', 'ans_1', { kind: 'source_figure', spec: { asset_ref: 'K4:PMID26811972:f4' } }));
  });

  it('offers nothing without an answer to put a figure under', async () => {
    const id = 'evd_' + 'd'.repeat(32);
    listAllEvidence.mockResolvedValue([{ ...record(id, 'A Tox21 paper'), identifier: { pmid: '26811972' } }]);
    renderSources([claim({ citation_ids: [id] })]);
    await screen.findByText('A Tox21 paper');
    expect(screen.queryByText('Figure from the paper')).toBeNull();
  });
});

describe('has a cited paper been corrected or retracted', () => {
  const withDoi = (id: string) => ({ ...record(id, 'A paper with a DOI'), identifier: { doi: '10.1000/example.doi' } });

  it('says a retraction plainly, what it did and how many claims rested on the paper', async () => {
    const id = 'evd_' + 'e'.repeat(32);
    listAllEvidence.mockResolvedValue([withDoi(id)]);
    checkSourceStatus.mockResolvedValue({ evidence_id: id, doi: '10.1000/example.doi', state: 'retracted',
      label: 'A retraction notice names this paper.', notices: [], checked_at: 't', record_rejected: true,
      affected_claims: [{ claim_id: 'clm_1', answer_id: 'ans_1', text: 'x' }] });
    renderSources([claim({ citation_ids: [id] })]);
    fireEvent.click(await screen.findByRole('button', { name: 'Check for corrections / retractions' }));
    const result = await screen.findByTestId('status-result');
    expect(result).toHaveTextContent('A retraction notice names this paper.');
    expect(result).toHaveTextContent('The record has been removed from new answers.');
    expect(result).toHaveTextContent('1 claim relying on this source needs to be reviewed again.');
    expect(checkSourceStatus).toHaveBeenCalledWith('ses_1', id);
  });

  it('is not offered for a record with no DOI', async () => {
    const id = 'evd_' + 'f'.repeat(32);
    listAllEvidence.mockResolvedValue([{ ...record(id, 'A paper without one'), identifier: {} }]);
    renderSources([claim({ citation_ids: [id] })]);
    await screen.findByText('A paper without one');
    expect(screen.queryByTestId('status-check')).toBeNull();
  });
});

