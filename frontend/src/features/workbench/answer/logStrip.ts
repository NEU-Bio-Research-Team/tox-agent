/** The data behind the "values against the cut-off" figure, as the server sends it
 * (`strip_data` in report/answer_visuals.py), and the arithmetic the page does with it.
 *
 * The page may move a cut-off to look at where each value falls. It never decides anything:
 * the system's verdict is the server's, at the cut-off the project declared. */

export interface StripPoint {
  nm: number;
  relation: string;
  stated?: string;
  ref?: string;
  similarity?: number;
  molecule?: string;
  readout?: string;
  /** A known drug: its name, the range of document medians and how many documents. */
  name?: string;
  low?: number;
  high?: number;
  documents?: number;
}

export interface StripLane {
  id: string;
  kind: 'measured' | 'other_readout' | 'reference';
  label: string;
  points: StripPoint[];
  empty?: string;
  unplaced?: { text: string; readout: string; ref: string }[];
  note?: string;
}

export interface LogStripData {
  cutoff: { nm: number; text: string };
  prediction: { active: boolean; label: string; score: number | null };
  lanes: StripLane[];
  skipped: number;
  words: Record<string, string>;
}

export type Side = 'below' | 'above' | 'unsettled';

const isNumber = (value: unknown): value is number => typeof value === 'number' && Number.isFinite(value);
const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === 'object' && value !== null && !Array.isArray(value);

function parsePoint(raw: unknown): StripPoint | null {
  if (!isRecord(raw) || !isNumber(raw.nm) || raw.nm <= 0) return null;
  const point: StripPoint = { nm: raw.nm, relation: typeof raw.relation === 'string' ? raw.relation : '=' };
  for (const key of ['stated', 'ref', 'molecule', 'readout', 'name'] as const) {
    if (typeof raw[key] === 'string') point[key] = raw[key] as string;
  }
  for (const key of ['similarity', 'low', 'high', 'documents'] as const) {
    if (isNumber(raw[key])) point[key] = raw[key] as number;
  }
  return point;
}

/** The typed data of a `log_strip` figure, or `null` for anything else or anything malformed: a
 * client that cannot read the data falls back to the server's picture instead of failing. */
export function parseLogStrip(raw: unknown): LogStripData | null {
  if (!isRecord(raw) || raw.type !== 'log_strip' || raw.version !== 1) return null;
  const cutoff = raw.cutoff;
  if (!isRecord(cutoff) || !isNumber(cutoff.nm) || cutoff.nm <= 0 || typeof cutoff.text !== 'string') return null;
  const prediction = raw.prediction;
  if (!isRecord(prediction) || typeof prediction.active !== 'boolean') return null;
  if (!Array.isArray(raw.lanes) || !isRecord(raw.words)) return null;
  const lanes: StripLane[] = [];
  for (const entry of raw.lanes) {
    if (!isRecord(entry) || typeof entry.id !== 'string' || typeof entry.label !== 'string' || !Array.isArray(entry.points)) {
      return null;
    }
    const kind = entry.kind;
    if (kind !== 'measured' && kind !== 'other_readout' && kind !== 'reference') return null;
    const lane: StripLane = {
      id: entry.id, kind, label: entry.label,
      points: entry.points.map(parsePoint).filter((p): p is StripPoint => p !== null),
    };
    if (typeof entry.empty === 'string') lane.empty = entry.empty;
    if (typeof entry.note === 'string') lane.note = entry.note;
    if (Array.isArray(entry.unplaced)) {
      lane.unplaced = entry.unplaced.filter(isRecord).map((u) => ({
        text: String(u.text ?? ''), readout: String(u.readout ?? ''), ref: String(u.ref ?? ''),
      }));
    }
    lanes.push(lane);
  }
  const words: Record<string, string> = {};
  for (const [key, value] of Object.entries(raw.words)) if (typeof value === 'string') words[key] = value;
  return {
    cutoff: { nm: cutoff.nm, text: cutoff.text },
    prediction: {
      active: prediction.active,
      label: typeof prediction.label === 'string' ? prediction.label : '',
      score: isNumber(prediction.score) ? prediction.score : null,
    },
    lanes, skipped: isNumber(raw.skipped) ? raw.skipped : 0, words,
  };
}

/** Which side of a cut-off a value falls on. Lower IC50 is stronger, so below the cut-off is the
 * blocker side. A bound settles a side only when it is on the far side of the cut-off. */
export function sideOf(point: Pick<StripPoint, 'nm' | 'relation'>, cutNm: number): Side {
  const relation = point.relation;
  if (relation.startsWith('>')) return point.nm >= cutNm ? 'above' : 'unsettled';
  if (relation.startsWith('<')) return point.nm <= cutNm ? 'below' : 'unsettled';
  return point.nm < cutNm ? 'below' : 'above';
}

export function countSides(points: readonly StripPoint[], cutNm: number): Record<Side, number> {
  const counts: Record<Side, number> = { below: 0, above: 0, unsettled: 0 };
  for (const point of points) counts[sideOf(point, cutNm)] += 1;
  return counts;
}

export function formatNm(nm: number): string {
  const [value, unit] = nm >= 1e6 ? [nm / 1e6, 'mM'] : nm >= 1e3 ? [nm / 1e3, 'µM'] : [nm, 'nM'];
  return `${Number(value.toPrecision(3))} ${unit}`;
}

/** Whole decades that cover every value and the cut-off, at least three of them. */
export function decadeRange(values: readonly number[]): { lo: number; hi: number } {
  const logs = values.filter((v) => v > 0).map(Math.log10);
  let lo = Math.floor(Math.min(...logs));
  let hi = Math.ceil(Math.max(...logs));
  while (hi - lo < 3) {
    lo -= 1;
    hi += 1;
  }
  return { lo, hi };
}

/** Rows so that nothing in one row overlaps: each item has a centre and a width, and goes in the
 * first row whose last item ends before it starts. */
export function packRows(items: readonly { x: number; w: number }[], gap = 4): number[] {
  const order = items.map((_, i) => i).sort((a, b) => items[a].x - items[b].x);
  const ends: number[] = [];
  const rows = new Array<number>(items.length).fill(0);
  for (const index of order) {
    const { x, w } = items[index];
    let row = ends.findIndex((end) => x - w / 2 >= end + gap);
    if (row === -1) {
      row = ends.length;
      ends.push(-Infinity);
    }
    ends[row] = x + w / 2;
    rows[index] = row;
  }
  return rows;
}

/** Greedy word wrap by an estimated character budget, for SVG text that cannot wrap itself. */
export function wrapText(text: string, maxChars: number): string[] {
  const lines: string[] = [];
  let line = '';
  for (const word of text.split(/\s+/).filter(Boolean)) {
    if (line && (line + ' ' + word).length > maxChars) {
      lines.push(line);
      line = word;
    } else {
      line = line ? `${line} ${word}` : word;
    }
  }
  if (line) lines.push(line);
  return lines.length ? lines : [''];
}
