import { Link } from 'react-router';
import { useQuery } from '@tanstack/react-query';
import { getAnswer, getRunResult } from '../../../shared/api/endpoints';
import { AnswerRenderer } from '../answer/AnswerRenderer';
import { AnswerSummaryCard, AnswerVisuals } from '../answer/AnswerVisuals';
import { ReleaseBanner } from '../answer/ReleaseBanner';
import { ApiError } from '../../../shared/api/types';

/**
 * #47: the release status of a run, read from the run rather than inferred from text.
 * Used for both a published answer and a held-back result (no answer).
 */
export function RunResultBanner({ sessionId, runId }: { sessionId: string; runId: string }) {
  const result = useRunResult(sessionId, runId);
  return (
    <div className="space-y-1">
      <ReleaseBanner result={result.data} />
      {result.data?.recorded && result.data.disposition !== 'publish' && (
        <Link
          to={`/s/${sessionId}/runs/${runId}?tab=release`}
          className="text-xs font-medium text-link underline"
        >
          See why →
        </Link>
      )}
    </div>
  );
}

function useRunResult(sessionId: string, runId: string | null | undefined) {
  return useQuery({
    queryKey: ['run-result', sessionId, runId],
    queryFn: () => getRunResult(sessionId, runId as string),
    enabled: Boolean(runId),
    retry: (count, error) => !(error instanceof ApiError && error.status === 404) && count < 2,
  });
}

export function AnswerBlock({
  sessionId,
  answerId,
  runId,
  print = false,
}: {
  sessionId: string;
  answerId: string;
  runId?: string | null;
  /** The answer as it goes on paper: the figures as pictures, nothing to click. */
  print?: boolean;
}) {
  const query = useQuery({
    queryKey: ['answer', sessionId, answerId],
    queryFn: () => getAnswer(sessionId, answerId),
  });
  // The same answer can be a reviewed version, a version fixed and then reviewed, or
  // is only a fact about a held-back result. An old message has no
  // result_ref: ask by the answer's own run, so the server returns "unknown whether
  // reviewed" instead of showing nothing (§10.3).
  const result = useRunResult(sessionId, runId ?? query.data?.run_id);

  if (query.isLoading) {
    return (
      <p className="text-sm text-ink-secondary">
        Loading the answer…
      </p>
    );
  }
  if (query.isError || !query.data) {
    return (
      <p className="text-sm text-danger">
        Could not load this answer.
      </p>
    );
  }

  return (
    <div className="space-y-3">
      <ReleaseBanner result={result.data} />
      <AnswerRenderer
        answer={query.data}
        sessionId={sessionId}
        summary={<AnswerSummaryCard sessionId={sessionId} answerId={answerId} />}
        visuals={<AnswerVisuals sessionId={sessionId} answerId={answerId} print={print} />}
      />
    </div>
  );
}
