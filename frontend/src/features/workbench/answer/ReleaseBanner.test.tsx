import { cleanup, render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it } from 'vitest';
import type { RunResult } from '../../../shared/api/endpoints';
import { ReleaseBanner } from './ReleaseBanner';

function result(overrides: Partial<RunResult> = {}): RunResult {
  return {
    run_id: 'run_1',
    recorded: true,
    release_policy: 'strict-reviewed-v1',
    release_policy_sha256: 'abc',
    disposition: 'publish',
    review_status: 'passed',
    execution_outcome: 'completed',
    knowledge_outcome: 'answered_from_artifacts',
    public_answer_id: 'ans_1',
    candidate_answer_id: 'ans_1',
    detail: {},
    ...overrides,
  } as RunResult;
}

describe('ReleaseBanner', () => {
  afterEach(cleanup);

  it('says the claims were checked against their sources, not that they are right', () => {
    render(<ReleaseBanner result={result()} />);
    expect(screen.getByText('The figures were cross-checked against sources')).toBeInTheDocument();
    expect(screen.getByText(/does not mean the conclusion is certainly scientifically correct/)).toBeInTheDocument();
  });

  it('distinguishes an answer that was repaired once and then passed', () => {
    render(<ReleaseBanner result={result({ review_status: 'repaired_and_passed' })} />);
    expect(screen.getByText('Revised once before it matched the sources')).toBeInTheDocument();
    expect(screen.getByText(/removed or narrowed/)).toBeInTheDocument();
  });

  it('tells the reader what was confirmed, what is open and what is needed when withheld', () => {
    render(
      <ReleaseBanner
        result={result({
          disposition: 'partial_facts',
          review_status: 'blocked',
          public_answer_id: null,
          detail: {
            confirmed_facts: [{ text: 'hERG probability', value: 0.81 }],
            unresolved_claim_ids: ['c2'],
            needed_inputs: ['free plasma Cmax at the intended dose'],
          },
        })}
      />,
    );
    expect(screen.getByText('Publish only confirmed facts')).toBeInTheDocument();
    const detail = screen.getByText(/confirmed fact is still kept/);
    expect(detail.textContent).toContain('1 claim without source support is not shown');
    expect(detail.textContent).toContain('some claims are still not supported by sources');
    expect(detail.textContent).toContain('free plasma Cmax at the intended dose');
  });

  it.each([null, 'ans_coverage'])('does not mark an empty result as published (public ref: %s)', (id) => {
    render(<ReleaseBanner result={result({
      disposition: 'partial_facts', review_status: id ? 'not_applicable' : 'blocked',
      public_answer_id: id, detail: { confirmed_facts: [] },
    })} />);
    expect(screen.getByText('No well-founded fact to publish yet')).toBeInTheDocument();
    const steps = screen.getByRole('list', { name: 'Checking steps' });
    expect(steps).toHaveTextContent('Published (not reached)');
    expect(steps).not.toHaveTextContent('Publish the confirmed part');
    expect(steps).toHaveTextContent(id ? 'Cross-check sources (skipped)' : 'Cross-check sources (not passed)');
  });

  it('does not call provider failure a negative finding', () => {
    render(<ReleaseBanner result={result({
      disposition: 'partial_facts', execution_outcome: 'provider_failed',
      review_status: 'not_applicable', detail: { confirmed_facts: [] },
    })} />);
    expect(screen.getByText(/The source to be checked could not be reached/)).toBeInTheDocument();
  });

  it('does not call a reviewer that could not judge a pass', () => {
    render(
      <ReleaseBanner result={result({ disposition: 'withhold', review_status: 'cannot_judge' })} />,
    );
    expect(screen.getByText('Result held back, not published')).toBeInTheDocument();
    expect(screen.getByText(/not enough basis to assess/)).toBeInTheDocument();
    expect(screen.queryByText(/cross-checked against sources/)).not.toBeInTheDocument();
  });

  it('calls a legacy run unknown rather than passed', () => {
    render(
      <ReleaseBanner
        result={{ run_id: 'run_0', recorded: false, release_policy: 'legacy' } as RunResult}
      />,
    );
    expect(screen.getByText('No verification information yet')).toBeInTheDocument();
    expect(screen.getByText(/it is unclear whether it was checked/)).toBeInTheDocument();
  });

  describe('a legacy run that the release gate reviewed', () => {
    function legacy(overrides: Partial<NonNullable<RunResult['legacy_release']>> = {}): RunResult {
      return {
        run_id: 'run_0',
        recorded: false,
        release_policy: 'legacy',
        legacy_release: {
          outcome: 'repaired_and_reviewed',
          semantically_passed: true,
          review_rounds: 2,
          repaired: true,
          unresolved_claim_count: 0,
          ungated_reason: null,
          released_at: '2026-11-13T03:31:10+00:00',
          ...overrides,
        },
      } as RunResult;
    }

    it('reports the review that ran instead of saying it is unknown', () => {
      render(<ReleaseBanner result={legacy()} />);
      expect(screen.getByText('Revised once before it matched the sources')).toBeInTheDocument();
      expect(screen.queryByText('No verification information yet')).not.toBeInTheDocument();
      const steps = screen.getByRole('list', { name: 'Checking steps' });
      expect(steps).toHaveTextContent('Revised (done)');
      expect(steps).toHaveTextContent('Cross-check sources (done)');
    });

    it('does not claim a review that passed when the first pass already matched the sources', () => {
      render(<ReleaseBanner result={legacy({ outcome: 'reviewed', repaired: false, review_rounds: 1 })} />);
      expect(screen.getByText('Claims cross-checked against sources')).toBeInTheDocument();
      expect(screen.getByText(/does not mean the conclusion is certainly scientifically correct/)).toBeInTheDocument();
    });

    it('never presents an answer released over an unresolved review as passed', () => {
      render(
        <ReleaseBanner
          result={legacy({ outcome: 'released_with_unresolved_review', semantically_passed: false, unresolved_claim_count: 2 })}
        />,
      );
      expect(screen.getByText('Published, but some claims are still not supported by sources')).toBeInTheDocument();
      expect(screen.getByText(/2 claims are still not supported by their sources/)).toBeInTheDocument();
      expect(screen.getByRole('list', { name: 'Checking steps' })).toHaveTextContent('Cross-check sources (not passed)');
      expect(screen.queryByText(/match/)).not.toBeInTheDocument();
    });

    it('says an ungated answer was not checked', () => {
      render(
        <ReleaseBanner
          result={legacy({ outcome: 'ungated', semantically_passed: false, repaired: false, review_rounds: 0, ungated_reason: 'review did not complete' })}
        />,
      );
      expect(screen.getByText('This answer could not be cross-checked')).toBeInTheDocument();
      expect(screen.getByRole('list', { name: 'Checking steps' })).toHaveTextContent('Cross-check sources (skipped)');
    });

    it('describes a server-built fallback as only the facts the system looked up', () => {
      render(<ReleaseBanner result={legacy({ outcome: 'fallback', semantically_passed: false, repaired: false, review_rounds: 0 })} />);
      expect(screen.getByText('Only states facts the system looked up')).toBeInTheDocument();
    });
  });

  it('renders nothing when the run has no result', () => {
    const { container } = render(<ReleaseBanner result={null} />);
    expect(container).toBeEmptyDOMElement();
  });

  it('says so when a deployment publishes without review by design', () => {
    render(
      <ReleaseBanner result={result({ review_status: 'not_reviewed_by_design' })} />,
    );
    expect(screen.getByText('The content has not been re-read')).toBeInTheDocument();
    expect(screen.getByText(/there is no step that re-reads/)).toBeInTheDocument();
  });

  it('shows where the answer stopped as a short list of steps, not as step names to learn', () => {
    const { unmount } = render(<ReleaseBanner result={result()} />);
    const done = screen.getByRole('list', { name: 'Checking steps' });
    expect(done).toHaveTextContent('Drafting');
    expect(done).toHaveTextContent('Cross-check sources (done)');
    expect(done).toHaveTextContent('Published (done)');
    unmount();

    render(<ReleaseBanner result={result({ disposition: 'withhold', review_status: 'blocked', public_answer_id: null })} />);
    const stopped = screen.getByRole('list', { name: 'Checking steps' });
    expect(stopped).toHaveTextContent('Cross-check sources (not passed)');
    expect(stopped).toHaveTextContent('Published (not reached)');
  });
});
