import { useEffect, useId, useMemo, useRef, useState, type RefObject } from 'react';
import { useNavigate } from 'react-router';
import {
  countSides, decadeRange, formatNm, packRows, wrapText,
  type LogStripData, type StripLane, type StripPoint,
} from './logStrip';

const PAD_X = 14;
const LABEL_LINE = 15;
/** Characters of 12 px text per pixel, estimated: SVG text cannot wrap or measure itself. */
const CHAR_W = 6.3;

function useElementWidth(ref: RefObject<HTMLElement | null>, fallback: number): number {
  const [width, setWidth] = useState(fallback);
  useEffect(() => {
    const element = ref.current;
    if (!element) return undefined;
    const measure = () => {
      const next = Math.floor(element.getBoundingClientRect().width);
      if (next > 0) setWidth(next);
    };
    measure();
    if (typeof ResizeObserver === 'undefined') return undefined;
    const observer = new ResizeObserver(measure);
    observer.observe(element);
    return () => observer.disconnect();
  }, [ref]);
  return width;
}

function fill(template: string, values: Record<string, string | number>): string {
  return Object.entries(values).reduce((text, [key, value]) => text.split(`{${key}}`).join(String(value)), template);
}

function tooltip(lane: StripLane, point: StripPoint): string {
  if (lane.kind === 'reference') {
    const range = point.low !== undefined && point.high !== undefined ? ` (${formatNm(point.low)} – ${formatNm(point.high)})` : '';
    return `${point.name}: ${formatNm(point.nm)}${range}`;
  }
  const extra = [point.molecule, point.similarity !== undefined ? point.similarity.toFixed(2) : null].filter(Boolean);
  return [point.stated || formatNm(point.nm), ...extra].join(' · ');
}

/** The values-against-the-cut-off figure, drawn here from the data the server stored.
 *
 * Why not the picture: this draws at the width of the page (the picture is 640 units wide and
 * shrinks to under 5 px of text on a phone), takes its colours from the theme (the picture is a
 * white card in the dark one), lets a point open its record, and lets the reader move the
 * cut-off to see which side each value falls on. It places and counts; the system's verdict is the
 * server's and is stated at the declared cut-off. */
export function LogStripChart({ data, sessionId, altText }: { data: LogStripData; sessionId: string; altText: string }) {
  const wrapRef = useRef<HTMLDivElement>(null);
  const width = useElementWidth(wrapRef, 560);
  const navigate = useNavigate();
  const sliderId = useId();
  const declared = data.cutoff.nm;
  const [cut, setCut] = useState(declared);
  const moved = Math.abs(Math.log10(cut) - Math.log10(declared)) > 0.005;

  const { lo, hi } = useMemo(() => {
    const values = data.lanes.flatMap((lane) =>
      lane.points.flatMap((p) => [p.nm, ...(p.low ? [p.low] : []), ...(p.high ? [p.high] : [])]));
    return decadeRange([...values, declared]);
  }, [data, declared]);

  const plotW = Math.max(180, width - PAD_X * 2);
  const x = (nm: number) => PAD_X + ((Math.log10(nm) - lo) / (hi - lo)) * plotW;
  const cutX = x(cut);
  const labelChars = Math.floor((width - PAD_X * 2) / CHAR_W);

  // The two side labels hug the cut-off line when there is room for them and go on a second row at
  // their own edge when there is not (a phone, or a cut-off dragged near an edge).
  const belowW = data.words.side_below.length * CHAR_W;
  const aboveW = data.words.side_above.length * CHAR_W;
  const belowFits = cutX - 6 - PAD_X >= belowW;
  const aboveFits = PAD_X + plotW - (cutX + 6) >= aboveW;
  const sideRows = belowFits && aboveFits ? 1 : 2;

  // layout: each lane is a label (wrapped), then rows of marks that do not overlap
  let y = 16 + sideRows * 14;
  const laneLayouts = data.lanes.map((lane) => {
    const lines = wrapText(lane.label, labelChars);
    const labelTop = y;
    y += lines.length * LABEL_LINE + 4;
    const itemW = (p: StripPoint) => {
      if (lane.kind === 'reference') return Math.max(14, (p.name?.length ?? 0) * CHAR_W + 6);
      if (lane.kind === 'other_readout') return Math.max(14, (p.stated?.length ?? 0) * CHAR_W + 6);
      return 13;
    };
    const rows = packRows(lane.points.map((p) => ({ x: x(p.nm), w: itemW(p) })));
    const rowCount = lane.points.length ? Math.max(...rows) + 1 : 1;
    const rowH = lane.kind === 'measured' ? 18 : 36;
    const top = y;
    y += rowCount * rowH + 8;
    return { lane, lines, labelTop, rows, rowH, top };
  });
  const axisY = y + 2;
  const height = axisY + 44;

  const ticks: number[] = [];
  for (let k = lo; k <= hi; k += 1) ticks.push(k);
  const measured = data.lanes.filter((l) => l.kind === 'measured' && l.points.length > 0);
  const hasBound = data.lanes.some((l) => l.points.some((p) => p.relation !== '='));
  const reference = data.lanes.find((l) => l.kind === 'reference');
  const other = data.lanes.find((l) => l.kind === 'other_readout');
  const cutText = moved ? formatNm(cut) : data.cutoff.text;
  const open = (point: StripPoint) => {
    if (point.ref?.startsWith('evd_')) navigate(`/s/${sessionId}/evidence/${point.ref}`);
  };

  return (
    <div ref={wrapRef} className="space-y-2" data-testid="log-strip">
      <div>
        <p className="text-sm font-semibold text-ink">{data.words.title}</p>
        <p className="text-xs text-ink-tertiary">{data.words.subtitle}</p>
      </div>

      <svg width={width} height={height} viewBox={`0 0 ${width} ${height}`} role="img" aria-label={altText} className="block">
        <rect x={PAD_X} y={22} width={Math.max(0, cutX - PAD_X)} height={axisY - 22} className="fill-current text-info-ink" fillOpacity={0.07} />
        {laneLayouts.map(({ lane, lines, labelTop, rows, rowH, top }) => (
          <g key={lane.id} data-lane={lane.id}>
            <text className="fill-current text-xs font-semibold text-ink">
              {lines.map((line, i) => (
                <tspan key={i} x={PAD_X} y={labelTop + 11 + i * LABEL_LINE}>{line}</tspan>
              ))}
            </text>
            {lane.points.length === 0 && lane.kind === 'measured' && lane.empty ? (
              <text x={PAD_X + 2} y={top + 12} className="fill-current text-xs text-ink-tertiary">{lane.empty}</text>
            ) : null}
            {lane.points.map((point, index) => {
              const px = x(point.nm);
              const py = top + rows[index] * rowH + 10;
              const linkable = Boolean(point.ref?.startsWith('evd_'));
              const mine = lane.id === 'this';
              const tone = mine ? 'text-info-ink' : lane.kind === 'reference' ? 'text-ink-tertiary' : 'text-warning-ink';
              const bound = point.relation.startsWith('>') ? 1 : point.relation.startsWith('<') ? -1 : 0;
              const solid = mine || lane.kind === 'reference';
              return (
                <g
                  key={`${lane.id}-${index}`}
                  data-testid="strip-point"
                  data-lane={lane.id}
                  data-side={point.nm < cut ? 'below' : 'above'}
                  className={`${tone} ${linkable ? 'cursor-pointer' : ''}`}
                  tabIndex={linkable ? 0 : undefined}
                  role={linkable ? 'link' : undefined}
                  aria-label={tooltip(lane, point)}
                  onClick={linkable ? () => open(point) : undefined}
                  onKeyDown={linkable ? (event) => { if (event.key === 'Enter') open(point); } : undefined}
                >
                  <title>{tooltip(lane, point)}</title>
                  {lane.kind === 'reference' && point.low !== undefined && point.high !== undefined ? (
                    <line x1={x(point.low)} x2={x(point.high)} y1={py} y2={py} stroke="currentColor" strokeOpacity={0.35} strokeWidth={3} strokeLinecap="round" />
                  ) : null}
                  {bound !== 0 ? (
                    <path d={bound > 0 ? `M ${px - 4} ${py - 5} L ${px + 5} ${py} L ${px - 4} ${py + 5} Z` : `M ${px + 4} ${py - 5} L ${px - 5} ${py} L ${px + 4} ${py + 5} Z`}
                      stroke="currentColor" strokeWidth={2} fill={solid ? 'currentColor' : 'none'} />
                  ) : lane.kind === 'other_readout' ? (
                    <path d={`M ${px} ${py - 5} L ${px + 5} ${py} L ${px} ${py + 5} L ${px - 5} ${py} Z`} stroke="currentColor" strokeWidth={2} fill="none" />
                  ) : (
                    <circle cx={px} cy={py} r={lane.kind === 'reference' ? 3.5 : 5} stroke="currentColor" strokeWidth={2} fill={solid ? 'currentColor' : 'none'} />
                  )}
                  {lane.kind === 'reference' ? (
                    <text x={px} y={py + 16} textAnchor="middle" className="fill-current text-2xs text-ink-secondary">{point.name}</text>
                  ) : lane.kind === 'other_readout' ? (
                    <text x={px} y={py + 17} textAnchor="middle" className="fill-current text-2xs text-ink-secondary">{point.stated}</text>
                  ) : null}
                </g>
              );
            })}
          </g>
        ))}

        {moved ? (
          <line x1={x(declared)} x2={x(declared)} y1={22} y2={axisY} stroke="currentColor" strokeOpacity={0.45} strokeWidth={1} className="text-ink-tertiary" />
        ) : null}
        <line x1={cutX} x2={cutX} y1={20} y2={axisY} stroke="currentColor" strokeWidth={1.5} strokeDasharray="4 3" className="text-ink" />

        {/* drawn after the line so a label that has to cross it can mask it */}
        <text
          x={belowFits ? cutX - 6 : PAD_X + 2} y={belowFits ? 14 : 28} textAnchor={belowFits ? 'end' : 'start'}
          className={`fill-current text-xs ${data.prediction.active ? 'font-semibold text-ink' : 'text-ink-tertiary'}`}>
          {data.words.side_below}
        </text>
        {aboveFits ? null : (
          <rect x={PAD_X + plotW - aboveW - 6} y={18} width={aboveW + 8} height={14} className="fill-card" />
        )}
        <text
          x={aboveFits ? cutX + 6 : PAD_X + plotW - 2} y={aboveFits ? 14 : 28} textAnchor={aboveFits ? 'start' : 'end'}
          className={`fill-current text-xs ${data.prediction.active ? 'text-ink-tertiary' : 'font-semibold text-ink'}`}>
          {data.words.side_above}
        </text>

        <line x1={PAD_X} x2={PAD_X + plotW} y1={axisY} y2={axisY} stroke="currentColor" className="text-line-strong" />
        {ticks.map((k) => {
          // thin the labels on a narrow figure: a label every `step` decades, the tick on each
          const step = Math.max(1, Math.ceil((CHAR_W * 8.5) / (plotW / (hi - lo))));
          const label = (k - lo) % step === 0 ? formatNm(10 ** k) : '';
          const half = (label.length * CHAR_W * 0.9) / 2;
          const px = x(10 ** k);
          const anchor = px - half < 0 ? 'start' : px + half > width ? 'end' : 'middle';
          return (
            <g key={k}>
              <line x1={px} x2={px} y1={axisY} y2={axisY + 4} stroke="currentColor" className="text-line-strong" />
              <text x={anchor === 'start' ? Math.max(px - 2, 1) : anchor === 'end' ? Math.min(px + 2, width - 1) : px}
                y={axisY + 16} textAnchor={anchor} className="fill-current text-2xs text-ink-tertiary">{label}</text>
            </g>
          );
        })}
        <text x={PAD_X + plotW / 2} y={axisY + 34} textAnchor="middle" className="fill-current text-2xs text-ink-tertiary">{data.words.axis}</text>
      </svg>

      <div className="space-y-1.5">
        <label htmlFor={sliderId} className="block text-xs font-medium text-ink-secondary">{data.words.slider}</label>
        <div className="flex items-center gap-3">
          <input
            id={sliderId}
            type="range"
            min={lo}
            max={hi}
            step={0.01}
            value={Math.log10(cut)}
            aria-valuetext={formatNm(cut)}
            onChange={(event) => {
              const value = 10 ** Number(event.target.value);
              // a small snap so the declared cut-off can be found again by feel
              setCut(Math.abs(Math.log10(value) - Math.log10(declared)) < 0.02 ? declared : value);
            }}
            className="h-2 min-w-0 flex-1 accent-brand"
          />
          <span className="shrink-0 font-mono text-xs text-ink" data-testid="strip-cutoff">{cutText}</span>
          {moved ? (
            <button type="button" onClick={() => setCut(declared)} className="shrink-0 text-xs font-medium text-link underline">
              {data.words.reset}
            </button>
          ) : null}
        </div>
        <ul className="space-y-0.5 text-xs text-ink-secondary" aria-live="polite" data-testid="strip-counts">
          {measured.map((lane) => {
            const counts = countSides(lane.points, cut);
            return (
              <li key={lane.id}>
                <span className="font-medium text-ink">{lane.label}.</span>{' '}
                {fill(data.words.counts, { cutoff: cutText, below: counts.below, above: counts.above, unsettled: counts.unsettled })}
              </li>
            );
          })}
        </ul>
        {other?.unplaced?.length ? (
          <p className="text-xs text-ink-tertiary">{fill(data.words.unplaced, { items: other.unplaced.map((u) => u.text).join('; ') })}</p>
        ) : null}
        {reference?.note ? <p className="text-xs text-ink-tertiary">{reference.note}</p> : null}
        {hasBound ? <p className="text-xs text-ink-tertiary">{data.words.bound_note}</p> : null}
      </div>
    </div>
  );
}
