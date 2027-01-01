import { describe, expect, it } from 'vitest';
import { countSides, decadeRange, formatNm, packRows, parseLogStrip, sideOf, wrapText } from './logStrip';

const valid = {
  type: 'log_strip', version: 1,
  cutoff: { nm: 10000, text: '10 µM' },
  prediction: { active: false, label: 'non-blocker', score: 0.31 },
  lanes: [{ id: 'this', kind: 'measured', label: 'This molecule itself', points: [{ nm: 200, relation: '=', ref: 'evd_a' }, { nm: -1 }] }],
  skipped: 0,
  words: { title: 'T', counts: 'x' },
};

describe('parseLogStrip', () => {
  it('reads what the server sends and drops a point that is not a positive number', () => {
    const data = parseLogStrip(valid);
    expect(data?.lanes[0].points).toHaveLength(1);
    expect(data?.lanes[0].points[0]).toMatchObject({ nm: 200, relation: '=', ref: 'evd_a' });
    expect(data?.cutoff.nm).toBe(10000);
  });

  it('refuses anything else, so the picture is shown instead of a broken chart', () => {
    expect(parseLogStrip(null)).toBeNull();
    expect(parseLogStrip({ ...valid, type: 'bar' })).toBeNull();
    expect(parseLogStrip({ ...valid, version: 2 })).toBeNull();
    expect(parseLogStrip({ ...valid, cutoff: { nm: 0, text: '0' } })).toBeNull();
    expect(parseLogStrip({ ...valid, lanes: [{ id: 'x', kind: 'mystery', label: 'l', points: [] }] })).toBeNull();
    expect(parseLogStrip({ ...valid, words: 'nope' })).toBeNull();
  });
});

describe('sideOf', () => {
  it('puts an exact value below the cut-off on the blocker side and at or above on the other', () => {
    expect(sideOf({ nm: 9999, relation: '=' }, 10000)).toBe('below');
    expect(sideOf({ nm: 10000, relation: '=' }, 10000)).toBe('above');
  });

  it('lets a bound settle a side only from the far side of the cut-off', () => {
    expect(sideOf({ nm: 30000, relation: '>' }, 10000)).toBe('above');
    expect(sideOf({ nm: 5000, relation: '>' }, 10000)).toBe('unsettled');
    expect(sideOf({ nm: 5000, relation: '<' }, 10000)).toBe('below');
    expect(sideOf({ nm: 30000, relation: '<' }, 10000)).toBe('unsettled');
  });

  it('moves with the cut-off: the same values count differently at another one', () => {
    const points = [{ nm: 52000, relation: '=' }, { nm: 343000, relation: '=' }, { nm: 8900, relation: '=' }];
    expect(countSides(points, 10000)).toEqual({ below: 1, above: 2, unsettled: 0 });
    expect(countSides(points, 100000)).toEqual({ below: 2, above: 1, unsettled: 0 });
  });
});

describe('layout helpers', () => {
  it('formats concentrations the way the figures do', () => {
    expect(formatNm(8.9)).toBe('8.9 nM');
    expect(formatNm(10000)).toBe('10 µM');
    expect(formatNm(343000)).toBe('343 µM');
    expect(formatNm(1.5e6)).toBe('1.5 mM');
  });

  it('covers every value and the cut-off in whole decades, at least three', () => {
    expect(decadeRange([8, 5e3, 1e4])).toEqual({ lo: 0, hi: 4 });
    expect(decadeRange([1e4])).toEqual({ lo: 2, hi: 6 });
  });

  it('never puts two overlapping items in one row', () => {
    const items = [{ x: 10, w: 12 }, { x: 14, w: 12 }, { x: 80, w: 12 }, { x: 12, w: 12 }];
    const rows = packRows(items);
    for (let a = 0; a < items.length; a += 1) {
      for (let b = a + 1; b < items.length; b += 1) {
        if (rows[a] === rows[b]) expect(Math.abs(items[a].x - items[b].x)).toBeGreaterThanOrEqual(12);
      }
    }
    expect(Math.max(...rows)).toBeGreaterThan(0);
    expect(rows[2]).toBe(0);
  });

  it('wraps by a character budget and never returns nothing', () => {
    expect(wrapText('Known drug (ChEMBL median; for positioning only)', 20)).toEqual(['Known drug (ChEMBL', 'median; for', 'positioning only)']);
    expect(wrapText('', 20)).toEqual(['']);
  });
});
