import { useQuery } from '@tanstack/react-query';
import { getAnswerVisuals } from '../../../shared/api/endpoints';
import type { AnswerVisual } from '../../../shared/api/types';

/** Figures the server drew from the independent-evidence check behind an answer.
 *
 * They are a projection of stored observations, not of the answer's prose, so
 * they are present on a fallback answer as well as a narrative one. The SVG is
 * sanitized on the server (allow-listed elements, nothing that fetches or runs)
 * and shown through an <img>, which cannot run script either way.
 *
 * A figure is optional: while it loads, when the run never ran the check, or when
 * the request fails, nothing is rendered and the answer beside it is untouched. */
export function AnswerVisuals({ sessionId, answerId }: { sessionId: string; answerId: string }) {
  const query = useQuery({
    queryKey: ['answer-visuals', sessionId, answerId],
    queryFn: () => getAnswerVisuals(sessionId, answerId),
    // A released answer and its observations never change.
    staleTime: Infinity,
    retry: false,
  });
  const visuals = query.data?.visuals ?? [];
  if (visuals.length === 0) return null;

  return (
    <details open className="group rounded-lg border border-line p-3" data-testid="answer-visuals">
      <summary className="cursor-pointer select-none text-xs font-semibold text-ink">
        Đối chiếu với bằng chứng độc lập ({visuals.length} hình)
      </summary>
      <p className="mt-1 text-xs text-ink-tertiary">
        Máy chủ vẽ từ kết quả kiểm tra đã lưu của lần chạy này; mô hình không viết số hay chú thích nào trong các hình.
      </p>
      <div className="mt-3 space-y-4">
        {visuals.map((visual) => (
          <VisualFigure key={visual.visual_id} visual={visual} />
        ))}
      </div>
    </details>
  );
}

function VisualFigure({ visual }: { visual: AnswerVisual }) {
  const src = `data:${visual.media_type};charset=utf-8,${encodeURIComponent(visual.svg)}`;
  return (
    <figure className="space-y-1.5">
      <img
        src={src}
        alt={visual.alt_text}
        className="w-full max-w-[640px] rounded-md border bg-white"
        style={{ borderColor: 'var(--line)' }}
      />
      <figcaption className="text-xs text-ink-secondary">{visual.caption}</figcaption>
    </figure>
  );
}
