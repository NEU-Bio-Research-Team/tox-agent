import { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { exploreWithoutSources } from '../../../shared/api/endpoints';
import type { ScenarioSource, StandingScenario } from '../../../shared/api/types';

/**
 * "Nếu bỏ nguồn này thì sao?" — the independent-evidence check recomputed on a
 * copy (M1, U31).
 *
 * Nothing here writes. Each choice is a read of the server's scenario endpoint,
 * so the stored check, the model's score and the case are what they were, and
 * "Hoàn nguyên" is only clearing the choice: asking again with nothing set aside
 * returns the stored check. The scenario carries its own label ("hypothetical")
 * and says so on screen, so a screenshot of it cannot pass for the record.
 */

const SIDE: Record<string, string> = {
  active: 'dưới ngưỡng, ủng hộ ức chế',
  inactive: 'từ ngưỡng trở lên, không ủng hộ ức chế',
  unsettled: 'chưa phân định so với ngưỡng',
};
const RUNG: Record<string, string> = {
  measured_here: 'đo trên chính phân tử này',
  recorded_here: 'bản ghi về chính phân tử này',
  measured_nearby: 'đo trên chất gần giống',
  mechanism: 'lý thuyết truy xuất được',
};
const CHANGED: Record<string, string> = {
  verdict: 'kết luận đối chiếu', mode: 'chế độ', why_undetermined: 'lý do chưa phân định',
  independent_origins: 'số nguồn độc lập', proposal_direction: 'hướng gợi ý từ chất gần giống',
};

function describe(source: ScenarioSource): string {
  const value = source.kind === 'measurement'
    ? `${source.relation && source.relation !== '=' ? `${source.relation} ` : ''}${source.written ?? '?'} ${source.unit ?? ''}`.trim()
    : source.kind === 'statement' ? 'bản ghi, không phải phép đo' : 'tài liệu lý thuyết';
  return `${value} · ${RUNG[source.rung] ?? source.rung}${source.molecule ? ` · ${source.molecule}` : ''}`;
}

export function WhatIfPanel({ sessionId, observationId }: { sessionId: string; observationId: string }) {
  const [excluded, setExcluded] = useState<string[]>([]);
  const query = useQuery({
    queryKey: ['what-if', sessionId, observationId, [...excluded].sort()],
    queryFn: () => exploreWithoutSources(sessionId, observationId, excluded),
    staleTime: Infinity,
    retry: false,
    // Keep the table on screen while the next scenario loads.
    placeholderData: (previous) => previous,
  });
  const scenario: StandingScenario | undefined = query.data;
  if (query.isError) {
    return <p className="text-xs text-danger" role="alert">Không tính được phép thử này. Kết quả kiểm tra đã lưu không bị ảnh hưởng.</p>;
  }
  if (!scenario) return <p className="text-xs text-ink-secondary">Đang tải…</p>;

  const setAside = new Map(scenario.set_aside.map((item) => [item.ref, item.reason]));
  const toggle = (ref: string) => setExcluded((current) => (
    current.includes(ref) ? current.filter((item) => item !== ref) : [...current, ref]
  ));
  const touched = excluded.length > 0;
  // While the next scenario loads the table keeps its place, but the previous
  // result must not be shown as the answer to the new choice.
  const pending = query.isPlaceholderData;

  return (
    <div className="space-y-3 text-xs" data-testid="what-if-panel">
      <p className="text-ink-secondary">
        Chọn nguồn muốn thử bỏ để xem kết luận đối chiếu thay đổi thế nào. Đây là phép thử trên bản sao:
        hồ sơ, điểm của mô hình và kết quả đã lưu không đổi.
      </p>

      {scenario.sources.length === 0 ? (
        <p className="text-ink-tertiary">Lần kiểm tra này không dựa trên nguồn nào có thể bỏ riêng.</p>
      ) : (
        <ul className="space-y-1" aria-label="Các nguồn của kết quả kiểm tra">
          {scenario.sources.map((source) => {
            const reason = setAside.get(source.ref);
            const checked = reason !== undefined;
            const alongside = reason === 'same_document';
            return (
              <li key={source.ref} className="flex items-start gap-2">
                <input
                  id={`whatif-${source.ref}`}
                  type="checkbox"
                  checked={checked}
                  disabled={alongside}
                  onChange={() => toggle(source.ref)}
                  className="mt-0.5"
                />
                <label htmlFor={`whatif-${source.ref}`} className={checked ? 'text-ink-tertiary line-through' : 'text-ink'}>
                  {describe(source)}
                  <span className="ml-1 text-ink-tertiary">({SIDE[source.side ?? ''] ?? source.kind})</span>
                  {alongside && <span className="ml-1 text-ink-tertiary">— cùng tài liệu với nguồn đã chọn nên bị bỏ theo</span>}
                </label>
              </li>
            );
          })}
        </ul>
      )}

      <div
        className="rounded-lg border border-dashed border-line-strong bg-card p-3"
        data-testid="what-if-result"
        aria-live="polite"
        aria-busy={pending}
      >
        <p className="mb-1 inline-block rounded bg-surface-muted px-1.5 py-0.5 text-2xs font-semibold uppercase tracking-wide text-ink-secondary">
          {touched ? 'Giả định — không phải kết quả đã lưu' : 'Kết quả đã lưu'}
        </p>
        <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-0.5">
          <dt className="text-ink-tertiary">Đã lưu</dt>
          <dd data-testid="what-if-base">{scenario.base.verdict_label} · {scenario.base.independent_origins} nguồn độc lập</dd>
          {touched && (
            <>
              <dt className="text-ink-tertiary">Khi bỏ</dt>
              {pending ? (
                <dd data-testid="what-if-pending" className="text-ink-tertiary">Đang tính…</dd>
              ) : (
                <dd data-testid="what-if-scenario" className="font-medium">
                  {scenario.scenario.verdict_label} · {scenario.scenario.independent_origins} nguồn độc lập
                </dd>
              )}
            </>
          )}
          <dt className="text-ink-tertiary">Điểm mô hình</dt>
          <dd>không đổi</dd>
        </dl>
        {touched && !pending && (
          <>
            <p className="mt-2">{scenario.sentence}</p>
            {scenario.changed.length > 0 && (
              <p className="mt-1 text-ink-secondary">
                Thay đổi: {scenario.changed.map((name) => CHANGED[name] ?? name).join(', ')}.
              </p>
            )}
            {scenario.unknown_refs.length > 0 && (
              <p className="mt-1 text-ink-secondary">Có {scenario.unknown_refs.length} nguồn không thuộc lần kiểm tra này nên không có tác dụng.</p>
            )}
          </>
        )}
      </div>

      <button
        type="button"
        onClick={() => setExcluded([])}
        disabled={!touched}
        className="rounded-md border border-line px-2 py-1 font-medium text-ink disabled:cursor-not-allowed disabled:opacity-50"
      >
        Hoàn nguyên
      </button>
    </div>
  );
}
