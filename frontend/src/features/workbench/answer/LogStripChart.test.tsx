import { cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import { MemoryRouter, Route, Routes, useLocation } from 'react-router';
import { afterEach, describe, expect, it } from 'vitest';
import { LogStripChart } from './LogStripChart';
import { parseLogStrip } from './logStrip';

const words = {
  title: 'Dự đoán so với các giá trị IC50 đã đo',
  subtitle: 'Mô hình: blocker (điểm 0.68, chưa hiệu chuẩn). Ngưỡng: IC50 dưới 10 µM tính là blocker.',
  side_below: 'phía blocker', side_above: 'phía non-blocker', axis: 'IC50, thang log',
  no_values: 'chưa có phép đo so sánh được',
  slider: 'Thử ngưỡng khác (chỉ để xem; kết luận của hệ thống vẫn dùng 10 µM)',
  reset: 'Về 10 µM',
  counts: 'Ở ngưỡng {cutoff}: {below} dưới ngưỡng, {above} từ ngưỡng trở lên, {unsettled} chưa phân định',
  unplaced: 'Không có số để vẽ: {items}',
  bound_note: 'Mũi tên là một cận (< hoặc >), không phải giá trị điểm.',
};

const data = parseLogStrip({
  type: 'log_strip', version: 1,
  cutoff: { nm: 10000, text: '10 µM' },
  prediction: { active: true, label: 'blocker', score: 0.68 },
  skipped: 0, words,
  lanes: [
    { id: 'this', kind: 'measured', label: 'Chính phân tử này (đã đo)', points: [
      { nm: 8.9, relation: '=', stated: '8.9 nM', ref: 'evd_aaa' }, { nm: 200, relation: '=', stated: '200 nM', ref: 'evd_bbb' },
      { nm: 52000, relation: '=', stated: '52 µM', ref: 'evd_ccc' }] },
    { id: 'other', kind: 'other_readout', label: 'Phép đo khác (không so sánh được)', points: [
      { nm: 30000, relation: '>', readout: 'AC50', stated: 'AC50 > 30 µM', ref: 'evd_ddd' }],
      unplaced: [{ text: 'IC50, không ghi giá trị', readout: 'IC50', ref: 'evd_eee' }] },
    { id: 'reference', kind: 'reference', label: 'Thuốc đã biết', note: 'Trung vị ChEMBL; chỉ để định vị.', points: [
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
        <Route path="*" element={<><LogStripChart data={data} sessionId="ses_1" altText="Biểu đồ" /><Where /></>} />
      </Routes>
    </MemoryRouter>,
  );
}

afterEach(cleanup);

describe('LogStripChart', () => {
  it('draws every lane and every point from the data, with the figure described for a screen reader', () => {
    renderChart();
    expect(screen.getByRole('img', { name: 'Biểu đồ' })).toBeInTheDocument();
    expect(screen.getAllByTestId('strip-point')).toHaveLength(6);
    expect(screen.getByText('Chính phân tử này (đã đo)')).toBeInTheDocument();
    expect(screen.getByText('Dofetilide')).toBeInTheDocument();
    expect(screen.getByText('Không có số để vẽ: IC50, không ghi giá trị')).toBeInTheDocument();
    expect(screen.getByText('Mũi tên là một cận (< hoặc >), không phải giá trị điểm.')).toBeInTheDocument();
  });

  it('counts the values of this molecule at the declared cut-off, as the server does', () => {
    renderChart();
    const line = within(screen.getByTestId('strip-counts')).getByText(/Ở ngưỡng 10 µM/);
    expect(line.textContent).toContain('2 dưới ngưỡng, 1 từ ngưỡng trở lên, 0 chưa phân định');
    expect(screen.queryByRole('button', { name: 'Về 10 µM' })).toBeNull();
  });

  it('moves the cut-off, recounts, and goes back', () => {
    renderChart();
    const slider = screen.getByRole('slider');
    fireEvent.change(slider, { target: { value: String(Math.log10(100)) } });
    expect(screen.getByTestId('strip-cutoff').textContent).toBe('100 nM');
    expect(screen.getByTestId('strip-counts').textContent).toContain('1 dưới ngưỡng, 2 từ ngưỡng trở lên');
    fireEvent.click(screen.getByRole('button', { name: 'Về 10 µM' }));
    expect(screen.getByTestId('strip-cutoff').textContent).toBe('10 µM');
    expect(screen.getByTestId('strip-counts').textContent).toContain('2 dưới ngưỡng, 1 từ ngưỡng trở lên');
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
    expect(screen.getByText('phía blocker')).toHaveClass('font-semibold');
    expect(screen.getByText('phía non-blocker')).not.toHaveClass('font-semibold');
    expect(screen.getByLabelText('AC50 > 30 µM')).toBeInTheDocument();
  });
});
