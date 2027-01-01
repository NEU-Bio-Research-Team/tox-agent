import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { cleanup, render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';

const { comparePassages } = vi.hoisted(() => ({ comparePassages: vi.fn() }));
vi.mock('../../../shared/api/endpoints', () => ({ comparePassages }));

import { PassageCompare } from './PassageCompare';

const passage = (locator: string, section: string, text: string) => ({ locator, section, kind: 'x', text });
const q = (text: string) => ({ text, value: '1', unit: null, nano_molar: null, relation: '=' });

function show() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(<QueryClientProvider client={client}><PassageCompare sessionId="ses_1" evidenceId="evd_1" a="abstract" b="table-wrap:1/row:3" /></QueryClientProvider>);
}

afterEach(() => { cleanup(); comparePassages.mockReset(); });

describe('PassageCompare', () => {
  it('puts both passages side by side, marks the number only one states, and decides nothing', async () => {
    comparePassages.mockResolvedValue({
      evidence_id: 'evd_1', note: '',
      a: passage('abstract', 'Abstract', 'The most potent compound had an IC50 of 4.5 µM.'),
      b: passage('table-wrap:1/row:3', 'Table 1', 'Compound 3 45 µM'),
      numbers: { agree: false, only_in_a: [q('4.5 µM')], only_in_b: [q('45 µM')], same_value_written_differently: [] },
    });
    const { container } = show();
    expect(await screen.findByTestId('passage-compare')).toBeTruthy();
    const marks = [...container.querySelectorAll('mark')].map((m) => m.textContent);
    expect(marks).toEqual(['4.5 µM', '45 µM']);
    expect(screen.getByTestId('compare-verdict')).toHaveTextContent('2 numbers appear in only one passage');
    expect(screen.getByTestId('compare-verdict')).toHaveTextContent('does not say which passage is right');
  });

  it('says a value is the same when only its unit is written differently', async () => {
    comparePassages.mockResolvedValue({
      evidence_id: 'evd_1', note: '',
      a: passage('abstract', 'Abstract', 'IC50 of 45 µM.'), b: passage('table-wrap:1/row:3', 'Table 1', 'IC50 45000 nM'),
      numbers: { agree: true, only_in_a: [], only_in_b: [],
        same_value_written_differently: [{ a: q('45 µM'), b: q('45000 nM') }] },
    });
    show();
    expect(await screen.findByTestId('same-value')).toHaveTextContent('45 µM = 45000 nM');
    expect(screen.getByTestId('compare-verdict')).toHaveTextContent('the same');
  });

  it('explains a failure to fetch instead of showing half a comparison', async () => {
    comparePassages.mockRejectedValue(new Error('404'));
    show();
    expect(await screen.findByRole('alert')).toHaveTextContent('Could not compare these two passages');
  });
});
