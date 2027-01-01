import { cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import { MemoryRouter, Route, Routes, useLocation } from 'react-router';
import { afterEach, describe, expect, it } from 'vitest';
import { LogStripChart } from './LogStripChart';
import { parseLogStrip } from './logStrip';

const words = {
  title: 'Prediction against the measured IC50 values',
  subtitle: 'Model: blocker (score 0.68, uncalibrated). Threshold: IC50 below 10 µM counts as blocker.',
  side_below: 'blocker side', side_above: 'non-blocker side', axis: 'IC50, log scale',
  no_values: 'no comparable measurement yet',
  slider: 'Try another threshold (view only; the system\'s conclusion still uses 10 µM)',
  reset: 'Back to 10 µM',
  counts: 'At threshold {cutoff}: {below} below the threshold, {above} at or above the threshold, {unsettled} unsettled',
  unplaced: 'No number to plot: {items}',
  bound_note: 'The arrow is a bound (< or >), not a point value.',
};

const data = parseLogStrip({
  type: 'log_strip', version: 1,
  cutoff: { nm: 10000, text: '10 µM' },
  prediction: { active: true, label: 'blocker', score: 0.68 },
  skipped: 0, words,
  lanes: [
    { id: 'this', kind: 'measured', label: 'This molecule itself (measured)', points: [
      { nm: 8.9, relation: '=', stated: '8.9 nM', ref: 'evd_aaa' }, { nm: 200, relation: '=', stated: '200 nM', ref: 'evd_bbb' },
      { nm: 52000, relation: '=', stated: '52 µM', ref: 'evd_ccc' }] },
    { id: 'other', kind: 'other_readout', label: 'Other measurement (not comparable)', points: [
      { nm: 30000, relation: '>', readout: 'AC50', stated: 'AC50 > 30 µM', ref: 'evd_ddd' }],
      unplaced: [{ text: 'IC50, no value recorded', readout: 'IC50', ref: 'evd_eee' }] },
    { id: 'reference', kind: 'reference', label: 'Known drug', note: 'ChEMBL median; for positioning only.', points: [
      { nm: 15.5, relation: '=', name: 'Dofetilide', low: 4, high: 60, documents: 16, ref: 'CHEMBL473' },
      { nm: 56, relation: '=', name: 'Terfenadine', low: 10, high: 300, documents: 15, ref: 'CHEMBL17157' }] },
  ],
})!;

function Where() {
  return <p data-testid="where">{useLocation().pathname}</p>;
}

function renderChart() {
  return render(
    <MemoryRouter initialEntries={['/s/ses_1']}>
      <Routes>
        <Route path="*" element={<><LogStripChart data={data} sessionId="ses_1" altText="Chart" /><Where /></>} />
      </Routes>
    </MemoryRouter>,
  );
}

afterEach(cleanup);

describe('LogStripChart', () => {
  it('draws every lane and every point from the data, with the figure described for a screen reader', () => {
    renderChart();
    expect(screen.getByRole('img', { name: 'Chart' })).toBeInTheDocument();
    expect(screen.getAllByTestId('strip-point')).toHaveLength(6);
    expect(screen.getByText('This molecule itself (measured)')).toBeInTheDocument();
    expect(screen.getByText('Dofetilide')).toBeInTheDocument();
    expect(screen.getByText('No number to plot: IC50, no value recorded')).toBeInTheDocument();
    expect(screen.getByText('The arrow is a bound (< or >), not a point value.')).toBeInTheDocument();
  });

  it('counts the values of this molecule at the declared cut-off, as the server does', () => {
    renderChart();
    const line = within(screen.getByTestId('strip-counts')).getByText(/At threshold 10 µM/);
    expect(line.textContent).toContain('2 below the threshold, 1 at or above the threshold, 0 unsettled');
    expect(screen.queryByRole('button', { name: 'Back to 10 µM' })).toBeNull();
  });

  it('moves the cut-off, recounts, and goes back', () => {
    renderChart();
    const slider = screen.getByRole('slider');
    fireEvent.change(slider, { target: { value: String(Math.log10(100)) } });
    expect(screen.getByTestId('strip-cutoff').textContent).toBe('100 nM');
    expect(screen.getByTestId('strip-counts').textContent).toContain('1 below the threshold, 2 at or above the threshold');
    fireEvent.click(screen.getByRole('button', { name: 'Back to 10 µM' }));
    expect(screen.getByTestId('strip-cutoff').textContent).toBe('10 µM');
    expect(screen.getByTestId('strip-counts').textContent).toContain('2 below the threshold, 1 at or above the threshold');
  });

  it('snaps to the declared cut-off when the slider is left near it', () => {
    renderChart();
    fireEvent.change(screen.getByRole('slider'), { target: { value: String(Math.log10(10000) + 0.01) } });
    expect(screen.getByTestId('strip-cutoff').textContent).toBe('10 µM');
  });

  it('opens the record behind a measured value, and nothing for a known drug', () => {
    renderChart();
    const point = screen.getAllByTestId('strip-point').find((p) => p.getAttribute('aria-label')?.startsWith('8.9 nM'))!;
    fireEvent.click(point);
    expect(screen.getByTestId('where').textContent).toBe('/s/ses_1/evidence/evd_aaa');
    expect(screen.getByLabelText(/Dofetilide: 15.5 nM/)).not.toHaveAttribute('role');
  });

  it('says which side each value is on in words and in a tooltip, and marks the predicted side', () => {
    renderChart();
    expect(screen.getByText('blocker side')).toHaveClass('font-semibold');
    expect(screen.getByText('non-blocker side')).not.toHaveClass('font-semibold');
    expect(screen.getByLabelText('AC50 > 30 µM')).toBeInTheDocument();
  });
});
