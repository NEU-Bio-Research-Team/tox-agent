import { useQuery } from '@tanstack/react-query';
import { getAnswerVisuals } from '../../../shared/api/endpoints';
import type { AnswerVisual } from '../../../shared/api/types';
import { Callout, type Tone } from '../../../shared/ui/callout';
import { LogStripChart } from './LogStripChart';
import { parseLogStrip } from './logStrip';

/** Figures the server drew from the independent-evidence check behind an answer.
 *
 * They are a projection of stored observations, not of the answer's prose, so
 * they are present on a fallback answer as well as a narrative one. The SVG is
 * sanitized on the server (allow-listed elements, nothing that fetches or runs)
 * and shown through an <img>, which cannot run script either way.
 *
 * A figure is optional: while it loads, when the run never ran the check, or when
 * the request fails, nothing is rendered and the answer beside it is untouched. */
/** One request serves the summary above the answer and the figures below it. */
function useAnswerVisuals(sessionId: string, answerId: string) {
  return useQuery({
    queryKey: ['answer-visuals', sessionId, answerId],
    queryFn: () => getAnswerVisuals(sessionId, answerId),
    // A released answer and its observations never change.
    staleTime: Infinity,
    retry: false,
  });
}

const figuresId = (answerId: string) => `answer-visuals-${answerId}`;

const SUMMARY_TONE: Record<string, Tone> = { corroborated: 'info', defer: 'warning', undetermined: 'neutral' };

/** The independent check in one statement, above the answer.
 *
 * The answer is the model's reasoning and can run to several screens; the check is the
 * server's own finding. Setting it first puts the part a reader can rely on where they
 * start reading (live 2026-12-28: it sat three screens down, below the text). The words
 * come from the stored observation in the session's language; the model wrote none. */
export function AnswerSummaryCard({ sessionId, answerId }: { sessionId: string; answerId: string }) {
  const query = useAnswerVisuals(sessionId, answerId);
  const summary = query.data?.summary;
  if (!summary) return null;
  const figures = query.data?.visuals.length ?? 0;
  const show = () => {
    const block = document.getElementById(figuresId(answerId));
    if (block instanceof HTMLDetailsElement) block.open = true;
    block?.scrollIntoView({ behavior: 'smooth', block: 'start' });
  };
  return (
    <Callout
      tone={SUMMARY_TONE[summary.verdict] ?? 'neutral'}
      className="border-transparent"
      title={`Bằng chứng độc lập: ${summary.verdict_label}`}
      data-testid="answer-summary"
    >
      <p>{summary.sentence}</p>
      {summary.values ? <p className="text-xs text-ink-tertiary">{summary.values}</p> : null}
      {figures > 0 ? (
        <button type="button" onClick={show} className="mt-1 text-xs font-medium text-link underline print:hidden">
          Xem {figures} hình ↓
        </button>
      ) : null}
    </Callout>
  );
}

/** Figures the server drew from the independent-evidence check behind an answer.
 *
 * They are a projection of stored observations, not of the answer's prose, so
 * they are present on a fallback answer as well as a narrative one. The SVG is
 * sanitized on the server (allow-listed elements, nothing that fetches or runs)
 * and shown through an <img>, which cannot run script either way.
 *
 * A figure is optional: while it loads, when the run never ran the check, or when
 * the request fails, nothing is rendered and the answer beside it is untouched. */
export function AnswerVisuals({ sessionId, answerId, print = false }: { sessionId: string; answerId: string; print?: boolean }) {
  const query = useAnswerVisuals(sessionId, answerId);
  const visuals = query.data?.visuals ?? [];
  if (visuals.length === 0) return null;

  return (
    <details open id={figuresId(answerId)} className="group scroll-mt-20 rounded-xl bg-surface-muted p-3" data-testid="answer-visuals">
      <summary className="cursor-pointer select-none text-xs font-semibold text-ink">
        Đối chiếu với bằng chứng độc lập ({visuals.length} hình)
      </summary>
      <p className="mt-1 text-xs text-ink-tertiary">
        Máy chủ vẽ từ kết quả kiểm tra đã lưu của lần chạy này; mô hình không viết số hay chú thích nào trong các hình.
      </p>
      <div className="mt-3 space-y-4">
        {visuals.map((visual) => (
          <VisualFigure key={visual.visual_id} visual={visual} sessionId={sessionId} print={print} />
        ))}
      </div>
    </details>
  );
}

function VisualFigure({ visual, sessionId, print }: { visual: AnswerVisual; sessionId: string; print: boolean }) {
  // A figure that comes with its data is drawn here: at the page's width, in the theme's colours,
  // with a cut-off the reader can move. The picture is what a report embeds, and what is shown when
  // the data cannot be read.
  // On paper the picture is the figure: a slider and a tooltip mean nothing there.
  const chart = !print && visual.kind === 'standing_strip' ? parseLogStrip(visual.data) : null;
  if (chart) {
    return (
      <figure className="space-y-1.5">
        <div className="max-w-[720px] rounded-lg bg-card p-3" data-testid="answer-chart">
          <LogStripChart data={chart} sessionId={sessionId} altText={visual.alt_text} />
        </div>
        <figcaption className="text-xs text-ink-secondary">{visual.caption}</figcaption>
      </figure>
    );
  }
  const src = `data:${visual.media_type};charset=utf-8,${encodeURIComponent(visual.svg)}`;
  if (print) {
    return (
      <figure className="space-y-1.5 break-inside-avoid">
        <img src={src} alt={visual.alt_text} className="block h-auto w-full max-w-[640px] rounded-lg bg-white" />
        <figcaption className="text-xs text-ink-secondary">{visual.caption}</figcaption>
      </figure>
    );
  }
  return (
    <figure className="space-y-1.5">
      {/* A figure is drawn 640 units wide with 11-13 unit text. Shrunk to a phone's width the text is
          under 5 px (measured live 2026-12-28: 254 css px for 640), so below a readable width the
          figure keeps its drawn size and scrolls sideways instead. */}
      <div className="max-w-[640px] overflow-x-auto rounded-lg bg-white" data-testid="answer-figure-scroller">
        <img src={src} alt={visual.alt_text} className="block h-auto w-full min-w-[560px]" />
      </div>
      <p className="text-2xs text-ink-tertiary sm:hidden">Vuốt ngang để xem đủ hình.</p>
      <figcaption className="text-xs text-ink-secondary">{visual.caption}</figcaption>
    </figure>
  );
}
