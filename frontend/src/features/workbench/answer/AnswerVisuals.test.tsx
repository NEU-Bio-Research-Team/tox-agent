import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import type { AnswerVisual } from '../../../shared/api/types';

const getAnswerVisuals = vi.fn();
vi.mock('../../../shared/api/endpoints', () => ({
  getAnswerVisuals: (...args: unknown[]) => getAnswerVisuals(...args),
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
