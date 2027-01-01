import { CircleSlash } from 'lucide-react';

const REASON_LABEL: Record<string, string> = {
  clintox: 'ClinTox is not served — the tokenizer for the current checkpoint is missing.',
};

/** A measurement the deployment does not serve is shown as unavailable, not
 * hidden, and not drawn as a failure or as a negative result. */
export function EndpointUnavailableCard({ endpoint }: { endpoint: string }) {
  return (
    <article className="rounded-xl border border-dashed border-line-strong bg-surface-muted p-5">
      <div className="flex items-center gap-2">
        <CircleSlash className="size-4 text-ink-tertiary" aria-hidden="true" />
        <h3 className="text-sm font-semibold uppercase text-ink-secondary">{endpoint} — unavailable</h3>
      </div>
      <p className="mt-1 text-13 text-ink-secondary">
        {REASON_LABEL[endpoint] ?? 'This endpoint is not currently served for this molecule.'}
      </p>
    </article>
  );
}
