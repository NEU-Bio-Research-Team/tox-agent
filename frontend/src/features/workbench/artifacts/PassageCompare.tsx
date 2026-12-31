import { useQuery } from '@tanstack/react-query';
import { comparePassages } from '../../../shared/api/endpoints';

/**
 * Hai trích đoạn của một bài, đặt cạnh nhau (U23): "con số trong bảng khác tóm tắt, vì sao?".
 *
 * Việc đầu tiên đáng biết là cơ học: mỗi đoạn nêu những con số nào, đơn vị nào, và hai con số
 * là cùng một giá trị viết khác đơn vị hay là hai giá trị khác nhau. Màn này chỉ đặt nguyên văn
 * hai đoạn cạnh nhau và tô con số chỉ có ở một bên. Nó không chọn bên nào đúng và không giải
 * thích vì sao chúng khác nhau.
 */
export function PassageCompare({ sessionId, evidenceId, a, b }: { sessionId: string; evidenceId: string; a: string; b: string }) {
  const query = useQuery({
    queryKey: ['passage-compare', sessionId, evidenceId, a, b],
    queryFn: () => comparePassages(sessionId, evidenceId, a, b),
    staleTime: Infinity,
    retry: false,
  });
  if (query.isLoading) return <p className="text-xs text-ink-tertiary">Đang đặt hai đoạn cạnh nhau…</p>;
  if (query.isError || !query.data) {
    return <p className="text-xs text-danger" role="alert">Không so sánh được hai đoạn này (thiếu đoạn hoặc chưa đọc toàn văn).</p>;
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
          Cùng một giá trị, viết khác đơn vị: {same.map((pair) => `${pair.a.text} = ${pair.b.text}`).join('; ')}.
        </p>
      )}
      <p className="text-ink-secondary" data-testid="compare-verdict">
        {numbers.agree
          ? 'Các con số trong hai đoạn trùng nhau.'
          : onlyA.size + onlyB.size > 0
            ? `Có ${onlyA.size + onlyB.size} con số chỉ xuất hiện ở một đoạn (được tô).`
            : 'Một trong hai đoạn không nêu con số nào để so.'}
        {' '}Màn này không cho biết đoạn nào đúng hay vì sao chúng khác nhau.
      </p>
    </div>
  );
}
