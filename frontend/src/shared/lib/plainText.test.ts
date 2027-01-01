import { describe, expect, it } from 'vitest';
import { plainText } from './plainText';

describe('plainText', () => {
  it('drops headings, emphasis, links and list markers from a preview', () => {
    expect(plainText("# Haloperidol (this run's subject) and hERG\n\n**Model output.** The pinned model [1](claim:clm_1) says `blocker`."))
      .toBe("Haloperidol (this run's subject) and hERG. Model output. The pinned model 1 says blocker.");
    expect(plainText('## Model prediction\n- first point\n- second point')).toBe('Model prediction. first point second point');
    expect(plainText('## Does it agree?\nYes.')).toBe('Does it agree? Yes.');
  });

  it('keeps identifiers and numbers that merely contain markup characters', () => {
    expect(plainText('measured_pIC50 = 6.2, herg_tox21_v1 and 2*3')).toBe('measured_pIC50 = 6.2, herg_tox21_v1 and 2*3');
  });

  it('leaves plain text alone', () => {
    expect(plainText('  Does sotalol   block hERG?  ')).toBe('Does sotalol block hERG?');
    expect(plainText('')).toBe('');
  });
});
