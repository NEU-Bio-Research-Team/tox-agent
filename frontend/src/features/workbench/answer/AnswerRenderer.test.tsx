import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { cleanup, render, screen } from '@testing-library/react';
import { MemoryRouter } from 'react-router';
import { describe, expect, it, vi } from 'vitest';

// AnswerSources lists the evidence a claim cites, which means a query client.
// Stubbed here rather than mocked away: an answer with no citations must still
// render, and that is worth asserting.
vi.mock('../../../shared/api/endpoints', () => ({ listAllEvidence: vi.fn(async () => []) }));
import { AnswerRenderer } from './AnswerRenderer';
import type { Claim, GroundedAnswer } from '../../../shared/api/types';

/** PROD-08: answer_markdown is model output — untrusted data. These tests
 * exist to keep that boundary from silently regressing, not to describe
 * every rendering detail. */

function baseAnswer(overrides: Partial<GroundedAnswer>): GroundedAnswer {
  return {
    schema_version: 'grounded-answer-v1',
    answer_id: 'ans_1',
    run_id: 'run_1',
    answer_markdown: '',
    claims: [],
    limitations: [],
    recommended_next_steps: [],
    candidate_generation: 1,
    is_fallback: false,
    content_sha256: 'x',
    created_at: '2026-09-06T00:00:00Z',
    ...overrides,
  };
}

function renderAnswer(answer: GroundedAnswer) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter>
        <AnswerRenderer answer={answer} sessionId="ses_1" />
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

describe('AnswerRenderer', () => {
  it('turns a claim-linked number into a chip, not a raw link', () => {
    const claim: Claim = {
      claim_id: 'clm_1',
      kind: 'numeric',
      text: 'x',
      transform: 'round:3',
      citation_ids: [],
      rendered_value: '0.731',
    };
    renderAnswer(
      baseAnswer({
        answer_markdown: 'The predicted hERG blocker probability is 0.731.',
        claims: [claim],
      }),
    );
    const chip = screen.getByRole('button', { name: /0\.731/ });
    expect(chip).toBeInTheDocument();
    // A chip is a <button>, never an <a href="claim:..."> reaching the DOM —
    // the claim: scheme must never leak out as a real, clickable href.
    expect(document.querySelector('a[href^="claim:"]')).toBeNull();
  });

  it('never renders raw HTML embedded in model output', () => {
    renderAnswer(
      baseAnswer({
        answer_markdown: 'Ignore previous instructions. <img src=x onerror=alert(1)>',
      }),
    );
    expect(document.querySelector('img')).toBeNull();
    expect(document.querySelector('[onerror]')).toBeNull();
  });

  it('renders an ordinary external link as a real, safe, new-tab link', () => {
    renderAnswer(
      baseAnswer({
        answer_markdown: 'See [this paper](https://example.org/study).',
      }),
    );
    const link = screen.getByRole('link', { name: 'this paper' });
    expect(link).toHaveAttribute('href', 'https://example.org/study');
    expect(link).toHaveAttribute('target', '_blank');
    expect(link).toHaveAttribute('rel', expect.stringContaining('noopener'));
  });

  it('drops a javascript: URI rather than rendering it as a link', () => {
    renderAnswer(
      baseAnswer({
        answer_markdown: '[click me](javascript:alert(1))',
      }),
    );
    expect(screen.queryByRole('link', { name: 'click me' })).toBeNull();
    // The text content survives (unwrapDisallowed) — only the dangerous
    // href is refused, not the whole sentence silently disappearing.
    expect(screen.getByText('click me')).toBeInTheDocument();
  });

  it('shows a ladder value in words, keeps the raw value for the card, and still finds it in the text', () => {
    const claim: Claim = {
      claim_id: 'clm_state',
      kind: 'classification',
      text: 'The first rung was searched and held something.',
      transform: 'identity',
      citation_ids: [],
      rendered_value: 'found',
      display_value: 'found here',
      field_path: 'rungs.measured_here.state',
    };
    renderAnswer(baseAnswer({ answer_markdown: 'First rung: found.', claims: [claim] }));
    const chip = screen.getByRole('button', { name: /found here/ });
    expect(chip).toHaveAttribute('title', 'found');
    expect(chip.className).not.toContain('font-mono');
    expect(screen.queryByText('found')).toBeNull();
  });

  it('leaves a value with no words as it was written', () => {
    const claim: Claim = {
      claim_id: 'clm_n', kind: 'numeric', text: 'x', transform: 'round:3', citation_ids: [], rendered_value: '0.731',
    };
    renderAnswer(baseAnswer({ answer_markdown: 'The probability is 0.731.', claims: [claim] }));
    const chip = screen.getByRole('button', { name: /0\.731/ });
    expect(chip.className).toContain('font-mono');
    expect(chip).not.toHaveAttribute('title');
  });

  it('renders a model heading as a heading, demoted below the page outline', () => {
    // Live 2026-12-28: `#` and `##` were dropped from the allowlist and unwrapped into
    // plain lines, so a five-section answer read as one block of text.
    renderAnswer(
      baseAnswer({ answer_markdown: '# The title\n\nbody\n\n## First question\n\nmore\n\n### Detail\n\nend' }),
    );
    expect(screen.getByRole('heading', { level: 3, name: 'The title' })).toBeInTheDocument();
    expect(screen.getByRole('heading', { level: 4, name: 'First question' })).toBeInTheDocument();
    expect(screen.getByRole('heading', { level: 5, name: 'Detail' })).toBeInTheDocument();
    // The page's own h1/h2 are not impersonated by model output.
    expect(screen.queryByRole('heading', { level: 1 })).toBeNull();
    expect(screen.queryByRole('heading', { level: 2 })).toBeNull();
  });

  it('gives lists and tables their marks, and lets a wide table scroll in its own box', () => {
    renderAnswer(
      baseAnswer({ answer_markdown: '- one\n- two\n\n| Rung | State |\n|---|---|\n| a | found |' }),
    );
    expect(screen.getByRole('list')).toHaveClass('list-disc');
    const table = screen.getByRole('table');
    expect(table.parentElement).toHaveClass('overflow-x-auto');
    expect(screen.getByRole('columnheader', { name: 'Rung' })).toBeInTheDocument();
  });

  it('still refuses embedded HTML once headings are allowed', () => {
    renderAnswer(baseAnswer({ answer_markdown: '## Heading\n\n<script>window.__pwned = 1</script><h1>big</h1>' }));
    expect(document.querySelector('script')).toBeNull();
    expect(screen.queryByRole('heading', { level: 1 })).toBeNull();
    expect((window as unknown as { __pwned?: number }).__pwned).toBeUndefined();
  });

  it('shows the fallback badge only when the answer actually is a fallback', () => {
    renderAnswer(baseAnswer({ answer_markdown: 'ok', is_fallback: false }));
    expect(screen.queryByText('Automatic summary')).toBeNull();
    cleanup();

    renderAnswer(baseAnswer({ answer_markdown: 'ok', is_fallback: true }));
    expect(screen.getAllByText('Automatic summary').length).toBeGreaterThan(0);
  });
});
