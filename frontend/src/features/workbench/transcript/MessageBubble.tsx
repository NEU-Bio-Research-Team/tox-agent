import type { ReactNode } from 'react';

/** A person's message is a purple bubble on the right; ToxAgent's is plain text on the page,
 * as wide as the column, with no card, border or avatar around it. The colour and the side tell
 * the two voices apart, and the answer gets the whole column (it used to sit in a bordered card
 * behind a 32 px avatar, capped at 88% of the column: about 590 of 760 px for text). */
export function MessageBubble({ role, children }: { role: 'user' | 'assistant'; children: ReactNode }) {
  if (role === 'user') {
    return (
      <div className="flex justify-end">
        <div className="max-w-[85%] rounded-2xl bg-brand px-4 py-3 text-sm leading-relaxed text-brand-foreground">{children}</div>
      </div>
    );
  }
  return <div className="min-w-0 text-sm leading-relaxed text-ink">{children}</div>;
}
