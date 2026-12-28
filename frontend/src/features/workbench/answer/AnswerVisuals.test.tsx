import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { cleanup, render, screen, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import type { AnswerVisual } from '../../../shared/api/types';

const getAnswerVisuals = vi.fn();
vi.mock('../../../shared/api/endpoints', () => ({
  getAnswerVisuals: (...args: unknown[]) => getAnswerVisuals(...args),
}));
import { AnswerVisuals } from './AnswerVisuals';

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
