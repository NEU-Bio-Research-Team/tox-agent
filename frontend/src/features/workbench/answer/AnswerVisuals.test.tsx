import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import type { AnswerVisual } from '../../../shared/api/types';

const getAnswerVisuals = vi.fn();
const deleteAnswerFigure = vi.fn();
vi.mock('../../../shared/api/endpoints', () => ({
  getAnswerVisuals: (...args: unknown[]) => getAnswerVisuals(...args),
  deleteAnswerFigure: (...args: unknown[]) => deleteAnswerFigure(...args),
  getKnowledgeAssetFile: vi.fn(),
  exploreWithoutSources: vi.fn(),
}));
import { AnswerSummaryCard, AnswerVisuals } from './AnswerVisuals';

function visual(over: Partial<AnswerVisual> = {}): AnswerVisual {
  return {
    visual_id: 'vis_1',
    kind: 'standing_strip',
    title: 'Dự đoán đối chiếu với giá trị đã đo',
    caption: 'Nhãn mô hình dự đoán đặt cạnh các giá trị IC50 đã đo.',
    alt_text: 'Biểu đồ thang log các giá trị IC50 hERG đã đo.',
    svg: '<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10"><rect width="10" height="10"/></svg>',
    observation_id: 'obs_1',
    content_sha256: 'abc',
    renderer_version: 'toxagent-answer-visuals-v1',
    media_type: 'image/svg+xml',
    ...over,
  };
}

function renderIt() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <AnswerVisuals sessionId="ses_1" answerId="ans_1" />
    </QueryClientProvider>,
  );
}

afterEach(() => {
  cleanup();
  getAnswerVisuals.mockReset();
  deleteAnswerFigure.mockReset();
});

describe('AnswerVisuals', () => {
  it('shows each figure with its alt text and its caption', async () => {
    getAnswerVisuals.mockResolvedValue({ answer_id: 'ans_1', visuals: [visual(), visual({ visual_id: 'vis_2', kind: 'ladder_status', alt_text: 'Sơ đồ kiểm tra bằng chứng độc lập.' })] });
    renderIt();
    expect(await screen.findByAltText('Biểu đồ thang log các giá trị IC50 hERG đã đo.')).toBeTruthy();
    expect(screen.getByAltText('Sơ đồ kiểm tra bằng chứng độc lập.')).toBeTruthy();
    expect(screen.getAllByText(/Nhãn mô hình dự đoán/)).toHaveLength(2);
    expect(getAnswerVisuals).toHaveBeenCalledWith('ses_1', 'ans_1');
  });

  it('hands the SVG to an <img> as a data URL, never into the DOM as markup', async () => {
    getAnswerVisuals.mockResolvedValue({ answer_id: 'ans_1', visuals: [visual({ svg: '<svg xmlns="http://www.w3.org/2000/svg"><title>x</title></svg>' })] });
    const { container } = renderIt();
    const img = await screen.findByRole('img');
    expect(img.getAttribute('src')?.startsWith('data:image/svg+xml;charset=utf-8,')).toBe(true);
    expect(container.querySelector('svg')).toBeNull();
  });

  it('keeps a figure at a readable width and lets it scroll sideways on a narrow screen', async () => {
    getAnswerVisuals.mockResolvedValue({ answer_id: 'ans_1', visuals: [visual()] });
    renderIt();
    const img = await screen.findByRole('img');
    expect(img.className).toMatch(/min-w-\[\d+px\]/);
    expect(screen.getByTestId('answer-figure-scroller').className).toContain('overflow-x-auto');
  });

  it('renders nothing when the run never ran the check', async () => {
    getAnswerVisuals.mockResolvedValue({ answer_id: 'ans_1', visuals: [] });
    const { container } = renderIt();
    await waitFor(() => expect(getAnswerVisuals).toHaveBeenCalled());
    expect(container.querySelector('[data-testid="answer-visuals"]')).toBeNull();
  });

  it('leaves the answer alone when the request fails', async () => {
    getAnswerVisuals.mockRejectedValue(new Error('boom'));
    const { container } = renderIt();
    await waitFor(() => expect(getAnswerVisuals).toHaveBeenCalled());
    expect(container.querySelector('[data-testid="answer-visuals"]')).toBeNull();
  });
});

const SUMMARY = {
  verdict: 'corroborated',
  verdict_label: 'ủng hộ dự đoán',
  sentence: 'Một phép đo so sánh được của chính phân tử này nằm cùng phía với dự đoán so với ngưỡng đã khai báo.',
  values: '15 giá trị: 15 dưới ngưỡng, 0 từ ngưỡng trở lên, 0 chưa phân định',
  observation_id: 'obs_1',
};

function renderBoth() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <AnswerSummaryCard sessionId="ses_1" answerId="ans_1" />
      <AnswerVisuals sessionId="ses_1" answerId="ans_1" />
    </QueryClientProvider>,
  );
}

describe('AnswerSummaryCard', () => {
  it('states the check in the server\'s words, from the same request as the figures', async () => {
    getAnswerVisuals.mockResolvedValue({ answer_id: 'ans_1', visuals: [visual()], summary: SUMMARY });
    renderBoth();
    const card = await screen.findByTestId('answer-summary');
    expect(card.textContent).toContain('Bằng chứng độc lập: ủng hộ dự đoán');
    expect(card.textContent).toContain('15 giá trị: 15 dưới ngưỡng');
    expect(getAnswerVisuals).toHaveBeenCalledTimes(1);
  });

  it('opens the figures and scrolls to them from "Xem hình"', async () => {
    getAnswerVisuals.mockResolvedValue({ answer_id: 'ans_1', visuals: [visual(), visual({ visual_id: 'vis_2' })], summary: SUMMARY });
    const scrollIntoView = vi.fn();
    window.HTMLElement.prototype.scrollIntoView = scrollIntoView;
    renderBoth();
    const details = (await screen.findByTestId('answer-visuals')) as HTMLDetailsElement;
    details.open = false;
    fireEvent.click(await screen.findByRole('button', { name: /Xem 2 hình/ }));
    expect(details.open).toBe(true);
    expect(scrollIntoView).toHaveBeenCalled();
  });

  it('offers no jump when there is nothing to jump to', async () => {
    getAnswerVisuals.mockResolvedValue({ answer_id: 'ans_1', visuals: [], summary: SUMMARY });
    renderBoth();
    await screen.findByTestId('answer-summary');
    expect(screen.queryByRole('button', { name: /Xem/ })).toBeNull();
  });

  it('renders nothing for an answer whose run never ran the check', async () => {
    getAnswerVisuals.mockResolvedValue({ answer_id: 'ans_1', visuals: [], summary: null });
    const { container } = renderBoth();
    await waitFor(() => expect(getAnswerVisuals).toHaveBeenCalled());
    expect(container.querySelector('[data-testid="answer-summary"]')).toBeNull();
  });
});

describe('a figure asked for by spec', () => {
  const bar = (): AnswerVisual => visual({
    visual_id: 'vis_bar', kind: 'score_bar', title: 'hERG: điểm so với ngưỡng',
    caption: 'hERG: điểm 0,731 so với ngưỡng 0,500 (blocker).',
    alt_text: 'Thanh điểm: điểm hERG là 0,731, nằm bên phải ngưỡng 0,500. Nhãn là blocker.',
    figure_id: 'afg_1', figure_revision: 1, figure_created_by: 'server',
    data: { type: 'score_bar', rows: [
      { name: 'hERG điểm', value: '0,731', ref: { observation_id: 'obs_1', field_path: 'predictions.herg.probability_blocker' } },
      { name: 'hERG ngưỡng', value: '0,500', ref: { observation_id: 'obs_1', field_path: 'predictions.herg.threshold' } },
    ] },
  });

  it('shows the picture, its alternative text and the same numbers as a table', async () => {
    getAnswerVisuals.mockResolvedValue({ answer_id: 'ans_1', visuals: [bar()] });
    renderIt();
    expect(await screen.findByAltText(/Thanh điểm: điểm hERG là 0,731/)).toBeTruthy();
    fireEvent.click(screen.getByText('Xem bảng dữ liệu của hình'));
    const table = screen.getByRole('table', { name: 'Dữ liệu của hình' });
    expect(table).toHaveTextContent('hERG điểm0,731');
    expect(table).toHaveTextContent('hERG ngưỡng0,500');
  });

  it('is not presented as the independent-evidence check, which it is not', async () => {
    getAnswerVisuals.mockResolvedValue({ answer_id: 'ans_1', visuals: [bar()] });
    renderIt();
    await screen.findByTestId('answer-requested-figures');
    expect(screen.queryByTestId('answer-visuals')).toBeNull();
    expect(screen.queryByText(/Đối chiếu với bằng chứng độc lập/)).toBeNull();
  });

  it('keeps the evidence figures in their own block beside it', async () => {
    getAnswerVisuals.mockResolvedValue({ answer_id: 'ans_1', visuals: [bar(), visual()] });
    renderIt();
    await screen.findByTestId('answer-requested-figures');
    expect(screen.getByTestId('answer-visuals')).toHaveTextContent('Đối chiếu với bằng chứng độc lập (1 hình)');
  });
});


describe('the statement above the answer', () => {
  it('offers to try without a source only when there is a check to try it on', async () => {
    const summary = (verdict: string) => ({ verdict, verdict_label: verdict, sentence: 's', values: '', observation_id: 'obs_1' });
    getAnswerVisuals.mockResolvedValue({ answer_id: 'ans_1', visuals: [], summary: summary('defer') });
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const { rerender } = render(<QueryClientProvider client={client}><AnswerSummaryCard sessionId="ses_1" answerId="ans_1" /></QueryClientProvider>);
    expect(await screen.findByTestId('what-if-toggle')).toBeTruthy();

    cleanup();
    getAnswerVisuals.mockResolvedValue({ answer_id: 'ans_2', visuals: [], summary: summary('not_checked') });
    const other = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    render(<QueryClientProvider client={other}><AnswerSummaryCard sessionId="ses_1" answerId="ans_2" /></QueryClientProvider>);
    expect(await screen.findByTestId('answer-summary')).toBeTruthy();
    expect(screen.queryByTestId('what-if-toggle')).toBeNull();
    void rerender;
  });
});

describe('a hypothesis map', () => {
  it('is shown on its own with its caption and a table of its nodes, not as the evidence check', async () => {
    const map = visual({
      visual_id: 'vis_map', kind: 'hypothesis_map', title: 'Các cách đọc kết quả này',
      caption: 'Không giả thuyết nào ở đây là phát hiện về hợp chất này.',
      alt_text: 'Sơ đồ 1 giả thuyết.',
      data: { type: 'hypothesis_map', rows: [{ name: 'Giả thuyết', value: 'Tín hiệu có thể là nhiễu của phép thử.' }] },
    });
    getAnswerVisuals.mockResolvedValue({ answer_id: 'ans_1', visuals: [map] });
    renderIt();
    expect(await screen.findByAltText('Sơ đồ 1 giả thuyết.')).toBeTruthy();
    expect(screen.getByText('Không giả thuyết nào ở đây là phát hiện về hợp chất này.')).toBeTruthy();
    fireEvent.click(screen.getByText('Xem bảng dữ liệu của hình'));
    expect(screen.getByRole('table', { name: 'Dữ liệu của hình' })).toHaveTextContent('Tín hiệu có thể là nhiễu của phép thử.');
    expect(screen.queryByTestId('answer-visuals')).toBeNull();
  });
});


describe('the figures the reader asked for by saying so', () => {
  const user = (over: Partial<AnswerVisual>): AnswerVisual => visual({
    figure_id: 'afg_1', figure_revision: 1, figure_created_by: 'user', ...over });

  it('shows the sources of the check as rows and lets the reader take the table back', async () => {
    const table = user({
      visual_id: 'vis_table', kind: 'evidence_table', title: 'Các nguồn của lần kiểm tra', svg: '',
      media_type: 'application/json', caption: 'Mỗi dòng là một nguồn.',
      data: { type: 'evidence_table', columns: ['Nguồn', 'Giá trị'], rows: [
        { ref: 'evd_1', cells: ['evd_1', '45000 nM'] }, { ref: 'evd_2', cells: ['evd_2', '3000 nM'] }] },
    });
    getAnswerVisuals.mockResolvedValue({ answer_id: 'ans_1', visuals: [table] });
    deleteAnswerFigure.mockResolvedValue(undefined);
    renderIt();
    const grid = await screen.findByRole('table', { name: 'Các nguồn của lần kiểm tra' });
    expect(grid).toHaveTextContent('45000 nM');
    expect(grid).toHaveTextContent('3000 nM');
    fireEvent.click(screen.getByRole('button', { name: 'Bỏ hình này' }));
    await waitFor(() => expect(deleteAnswerFigure).toHaveBeenCalledWith('ses_1', 'ans_1', 'afg_1'));
  });

  it('offers a figure of a paper as a caption, its licence and a link when the product may not show it', async () => {
    const card = user({
      visual_id: 'vis_src', kind: 'source_figure', title: 'Figure 4 - A Tox21 paper', svg: '',
      media_type: 'application/json', caption: 'Figure 4. AUC-ROC values of predictive models.',
      data: { type: 'source_figure', asset_ref: 'K4:PMID26811972:f4', label: 'Figure 4',
        source: { title: 'A Tox21 paper' }, pack: { approved: false }, file_url: null,
        display: { mode: 'link_only', reason: 'the rights allow it, but the product holds no copy; open the original',
          attribution: 'A Tox21 paper - CC BY 4.0', url: 'https://europepmc.org/article/MED/26811972' } },
    });
    getAnswerVisuals.mockResolvedValue({ answer_id: 'ans_1', visuals: [card] });
    renderIt();
    const rights = await screen.findByTestId('figure-rights');
    expect(rights).toHaveTextContent('Không hiển thị ảnh: the rights allow it, but the product holds no copy');
    expect(rights).toHaveTextContent('CC BY 4.0');
    expect(rights).toHaveTextContent('gói chưa được nhóm khoa học duyệt');
    expect(screen.queryByRole('img')).toBeNull();
    expect(screen.getByRole('link', { name: 'Mở bài gốc' })).toHaveAttribute('href', 'https://europepmc.org/article/MED/26811972');
  });

  it('says what is hidden and brings it back with one click', async () => {
    getAnswerVisuals.mockResolvedValue({ answer_id: 'ans_1', visuals: [visual()],
      hidden_figures: [{ figure_id: 'afg_h', target: 'neighbour_panel' }] });
    deleteAnswerFigure.mockResolvedValue(undefined);
    renderIt();
    const note = await screen.findByTestId('hidden-figures');
    expect(note).toHaveTextContent('Đang ẩn: phần chất gần giống');
    fireEvent.click(screen.getByRole('button', { name: 'Hiện lại' }));
    await waitFor(() => expect(deleteAnswerFigure).toHaveBeenCalledWith('ses_1', 'ans_1', 'afg_h'));
  });
});
