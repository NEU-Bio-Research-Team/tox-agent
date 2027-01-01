import { describe, expect, it } from 'vitest';
import { formatThreshold } from './EndpointCard';

describe('formatThreshold', () => {
  it('shows three decimals at most, not the float the model stored', () => {
    // Live 2026-12-28: the card printed "threshold 0.4133453071117401".
    expect(formatThreshold(0.4133453071117401)).toBe('0.413');
  });

  it('drops trailing zeros and keeps round thresholds as they are', () => {
    expect(formatThreshold(0.5)).toBe('0.5');
    expect(formatThreshold(0.35)).toBe('0.35');
    expect(formatThreshold(1)).toBe('1');
  });

  it('rounds a value under 0.0005 to 0, a limit that suits probabilities in [0, 1]', () => {
    // The card only ever shows a probability cut-off; an IC50-scale cut-off is stated by the
    // answer's figures in its own unit and never goes through this function.
    expect(formatThreshold(0.0004)).toBe('0');
  });
});
