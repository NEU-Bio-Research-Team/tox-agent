import { useQuery } from '@tanstack/react-query';
import { comparePassages } from '../../../shared/api/endpoints';
import { plural } from '../../../shared/lib/plural';

/**
 * Two excerpts of one paper, side by side (U23): "the number in the table differs from the abstract, why?".
 *
 * The first thing worth knowing is mechanical: which numbers and which units each passage states, and whether
 * two numbers are the same value written in different units or two different values. This screen only places the
 * two passages verbatim side by side and highlights a number found on one side only. It does not choose which
 * side is right and does not explain why they differ.
 */
export function PassageCompare({ sessionId, evidenceId, a, b }: { sessionId: string; evidenceId: string; a: string; b: string }) {
  const query = useQuery({
    queryKey: ['passage-compare', sessionId, evidenceId, a, b],
    queryFn: () => comparePassages(sessionId, evidenceId, a, b),
    staleTime: Infinity,
    retry: false,
  });
  if (query.isLoading) return <p className="text-xs text-ink-tertiary">Placing the two passages side by side…</p>;
  if (query.isError || !query.data) {
    return <p className="text-xs text-danger" role="alert">Could not compare these two passages (a passage is missing or the full text was not read).</p>;
  }
  const { a: left, b: right, numbers } = query.data;
  const only = (side: 'only_in_a' | 'only_in_b') => new Set(((numbers[side] ?? []) as { text: string }[]).map((q) => q.text));
  const onlyA = only('only_in_a');
  const onlyB = only('only_in_b');
  const same = (numbers.same_value_written_differently ?? []) as { a: { text: string }; b: { text: string } }[];
  const mark = (text: string, flagged: Set<string>) => {
    const parts = text.split(new RegExp(`(${[...flagged].map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|') || '$^'})`));
    return parts.map((part, index) => (flagged.has(part)
      ? <mark key={index} className="rounded bg-warning-surface px-0.5 text-ink">{part}</mark>
      : <span key={index}>{part}</span>));
  };
  return (
    <div className="space-y-2 text-xs" data-testid="passage-compare">
      <div className="grid gap-2 sm:grid-cols-2">
        {[{ passage: left, flagged: onlyA }, { passage: right, flagged: onlyB }].map(({ passage, flagged }) => (
          <blockquote key={passage.locator} className="rounded-lg bg-surface-muted p-3 leading-relaxed text-ink-secondary">
            <p className="mb-1 font-mono text-2xs text-ink-tertiary">{passage.locator} · {passage.section}</p>
            {mark(passage.text, flagged)}
          </blockquote>
        ))}
      </div>
      {same.length > 0 && (
        <p className="text-ink-secondary" data-testid="same-value">
          The same value, written with a different unit: {same.map((pair) => `${pair.a.text} = ${pair.b.text}`).join('; ')}.
        </p>
      )}
      <p className="text-ink-secondary" data-testid="compare-verdict">
        {numbers.agree
          ? 'The numbers in the two passages are the same.'
          : onlyA.size + onlyB.size > 0
            ? `${plural(onlyA.size + onlyB.size, 'number')} ${onlyA.size + onlyB.size === 1 ? 'appears' : 'appear'} in only one passage (highlighted).`
            : 'One of the two passages states no number to compare.'}
        {' '}This screen does not say which passage is right or why they differ.
      </p>
    </div>
  );
}
