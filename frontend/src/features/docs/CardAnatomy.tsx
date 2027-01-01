import { StatusPill } from '../../shared/ui/status-pill';

function Marker({ n }: { n: number }) {
  return (
    <span className="flex size-5 shrink-0 items-center justify-center rounded-full bg-brand-ink text-2xs font-bold text-canvas" aria-hidden="true">
      {n}
    </span>
  );
}

const PARTS = [
  { title: 'Measurement.', body: 'The name and what it measures. Each card speaks about exactly one measurement.' },
  { title: 'Label.', body: 'The class the model assigns, by the threshold in item 4. This is not a conclusion about toxicity.' },
  { title: 'Probability.', body: 'Model output, not calibrated. Use it to compare against the threshold.' },
  { title: 'Threshold and model.', body: 'The threshold that was applied and the model that produced the number.' },
] as const;

/**
 * The annotated figure of a result card in "Reading results". It is a drawing with
 * example values, not a live result, so it carries no data from the predictor.
 */
export function CardAnatomy() {
  return (
    <figure className="not-prose my-2 flex flex-wrap items-start gap-5 rounded-xl border border-line bg-canvas-subtle p-5">
      <div className="min-w-[280px] flex-[1_1_300px] space-y-3 rounded-xl border border-line bg-card p-4" aria-label="Example of a result card">
        <div className="flex items-center justify-between gap-3">
          <span className="flex items-center gap-2">
            <Marker n={1} />
            <span className="text-15 font-semibold text-ink">hERG</span>
          </span>
          <span className="flex items-center gap-1.5">
            <StatusPill tone="warning">blocker</StatusPill>
            <Marker n={2} />
          </span>
        </div>
        <div className="flex items-center gap-2">
          <span className="text-3xl font-bold leading-none tracking-tight text-ink tabular-nums">73.00%</span>
          <Marker n={3} />
        </div>
        <div className="relative h-2 rounded-full bg-line">
          <div className="h-full w-[73%] rounded-full bg-brand" />
          <div className="absolute -top-1 left-1/2 h-4 w-0.5 rounded-sm bg-ink" />
        </div>
        <p className="flex items-center gap-2 font-mono text-xs text-ink-secondary">
          threshold 0.5 · model m <Marker n={4} />
        </p>
      </div>
      <ol className="m-0 min-w-[240px] flex-[1_1_260px] list-none space-y-3 p-0 text-sm leading-relaxed text-ink">
        {PARTS.map((part, index) => (
          <li key={part.title} className="flex gap-2.5">
            <span className="mt-0.5"><Marker n={index + 1} /></span>
            <span>
              <strong className="font-semibold">{part.title}</strong> {part.body}
            </span>
          </li>
        ))}
      </ol>
    </figure>
  );
}
