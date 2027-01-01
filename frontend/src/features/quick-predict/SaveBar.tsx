import { ChevronRight, Loader2 } from 'lucide-react';
import { Button } from '../../shared/ui/button';

/** Quick analysis keeps nothing. This is the way out of that: it opens a session
 * with the same molecule so the numbers get an audit trail and the agent can be
 * asked about them. */
export function SaveBar({
  saving,
  onSave,
}: {
  saving: 'save' | 'ask' | null;
  onSave: (askAgent: boolean) => void;
}) {
  return (
    <div className="flex flex-wrap items-center gap-x-5 gap-y-3 rounded-2xl border border-brand-soft-strong bg-brand-soft px-5 py-4">
      <div className="min-w-[240px] flex-1">
        <h3 className="text-sm font-semibold text-ink">This result has not been saved</h3>
        <p className="mt-0.5 text-13 leading-snug text-ink-secondary">
          Open a session to keep the results, ask the agent about each number, and have a verification trail.
        </p>
      </div>
      <Button variant="outline" className="border-brand-border bg-surface-solid text-brand-ink" disabled={saving !== null} onClick={() => onSave(true)}>
        {saving === 'ask' ? <Loader2 className="animate-spin" /> : null}
        Ask the agent about the results
      </Button>
      <Button className="gap-1.5" disabled={saving !== null} onClick={() => onSave(false)}>
        {saving === 'save' ? <Loader2 className="animate-spin" /> : null}
        Save to a new session
        <ChevronRight />
      </Button>
    </div>
  );
}
