import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { MemoryRouter, Route, Routes } from 'react-router';
import { afterEach, describe, expect, it } from 'vitest';
import { DocsPage } from './DocsPage';

afterEach(cleanup);

function renderAt(path: string) {
  window.scrollTo = () => undefined;
  return render(
    <MemoryRouter initialEntries={[path]}>
      <Routes>
        <Route path="/docs/:slug" element={<DocsPage />} />
      </Routes>
    </MemoryRouter>,
  );
}

describe('DocsPage', () => {
  it('shows the article, its place in the list and the headings of the page', () => {
    renderAt('/docs/reading-results');
    expect(screen.getByRole('heading', { level: 1, name: 'Reading results' })).toBeInTheDocument();
    expect(screen.getByRole('link', { name: 'Reading results' })).toHaveAttribute('aria-current', 'page');
    const toc = screen.getByRole('complementary', { name: 'On this page' });
    expect(toc).toHaveTextContent('Applicability');
  });

  it('draws a Callout for a [!NOTE] quotation and the annotated card figure', () => {
    renderAt('/docs/reading-results');
    expect(screen.getByText('No combined conclusion')).toBeInTheDocument();
    expect(screen.getByLabelText('Example of a result card')).toBeInTheDocument();
  });

  it('links to the previous and next article', () => {
    renderAt('/docs/reading-results');
    const pager = screen.getByRole('navigation', { name: 'Previous and next articles' });
    expect(pager).toHaveTextContent('Quick Predict');
    expect(pager).toHaveTextContent('Limits of the system');
  });

  it('finds an article from the search dialog', () => {
    renderAt('/docs/intro');
    fireEvent.keyDown(window, { key: 'k', ctrlKey: true });
    const box = screen.getByRole('combobox', { name: 'Search the documentation' });
    fireEvent.change(box, { target: { value: 'model ai' } });
    expect(screen.getAllByRole('option').some((option) => option.textContent?.includes('AI model and data'))).toBe(true);
  });

  it('sends an unknown article back to the introduction', () => {
    renderAt('/docs/does-not-exist');
    expect(screen.getByRole('heading', { level: 1, name: 'About' })).toBeInTheDocument();
  });
});
