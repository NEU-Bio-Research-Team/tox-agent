import { describe, expect, it } from 'vitest';
import { linkifyClaims, numberEvidenceMarkers, CLAIM_LINK_SCHEME } from './answerMarkdown';
import type { Claim } from '../../../shared/api/types';

function claim(overrides: Partial<Claim> & Pick<Claim, 'claim_id' | 'rendered_value'>): Claim {
  return {
    kind: 'numeric',
    text: '',
    transform: 'identity',
    citation_ids: [],
    ...overrides,
  };
}

describe('linkifyClaims', () => {
  it('links the exact rendered_value substring, once', () => {
    const c = claim({ claim_id: 'clm_1', rendered_value: '0.731' });
    const result = linkifyClaims('The probability is 0.731.', [c]);
    expect(result).toBe(`The probability is [0.731](${CLAIM_LINK_SCHEME}clm_1).`);
  });

  it('does not link a value that never appears in the text', () => {
    const c = claim({ claim_id: 'clm_1', rendered_value: '0.731' });
    const result = linkifyClaims('No numbers here.', [c]);
    expect(result).toBe('No numbers here.');
    expect(result).not.toContain(CLAIM_LINK_SCHEME);
  });

  it('links only the first occurrence of a repeated value', () => {
    const c = claim({ claim_id: 'clm_1', rendered_value: '0.731' });
    const result = linkifyClaims('0.731 and again 0.731.', [c]);
    expect(result).toBe(`[0.731](${CLAIM_LINK_SCHEME}clm_1) and again 0.731.`);
  });

  it('prefers the longer of two overlapping candidate values so a short one does not shadow it', () => {
    // "3.15%" must not be matched as "3.15" + a stray "%".
    const short = claim({ claim_id: 'clm_short', rendered_value: '3.15' });
    const long = claim({ claim_id: 'clm_long', rendered_value: '3.15%' });
    const result = linkifyClaims('The value is 3.15%.', [short, long]);
    expect(result).toBe(`The value is [3.15%](${CLAIM_LINK_SCHEME}clm_long).`);
  });

  it('unwraps a backtick-wrapped value and still produces a chip link, not literal brackets', () => {
    const c = claim({ claim_id: 'clm_1', rendered_value: 'non_blocker' });
    const result = linkifyClaims('The label is **`non_blocker`**.', [c]);
    expect(result).toBe(`The label is **[non_blocker](${CLAIM_LINK_SCHEME}clm_1)**.`);
  });

  it('links each distinct claim only once each, even if both values appear multiple times', () => {
    const a = claim({ claim_id: 'clm_a', rendered_value: '0.1' });
    const b = claim({ claim_id: 'clm_b', rendered_value: '0.2' });
    const result = linkifyClaims('0.1 0.2 0.1 0.2', [a, b]);
    expect(result).toBe(
      `[0.1](${CLAIM_LINK_SCHEME}clm_a) [0.2](${CLAIM_LINK_SCHEME}clm_b) 0.1 0.2`,
    );
  });

  it('ignores a claim with no rendered_value', () => {
    const c = claim({ claim_id: 'clm_1', rendered_value: undefined as unknown as string });
    const result = linkifyClaims('Some prose with no number.', [c]);
    expect(result).toBe('Some prose with no number.');
  });

  it('ignores a rendered_value shorter than 2 characters, to avoid linking every stray digit', () => {
    const c = claim({ claim_id: 'clm_1', rendered_value: '5' });
    const result = linkifyClaims('There are 5 assays.', [c]);
    expect(result).toBe('There are 5 assays.');
  });
});

describe('linkifyClaims with the spans the server recorded', () => {
  const at = (markdown: string, value: string, nth = 0) => {
    let from = -1;
    for (let k = 0; k <= nth; k += 1) from = markdown.indexOf(value, from + 1);
    return [from, from + value.length];
  };

  it('links each of two claims that render to the same text at its own place, in either order', () => {
    // The audit's case: measured_here.state and measured_nearby.state are both "unavailable".
    const markdown = 'Nearby: unavailable. Here: unavailable.';
    const here = claim({ claim_id: 'clm_here', rendered_value: 'unavailable', marks: [at(markdown, 'unavailable', 1)] });
    const near = claim({ claim_id: 'clm_near', rendered_value: 'unavailable', marks: [at(markdown, 'unavailable', 0)] });
    expect(linkifyClaims(markdown, [here, near])).toBe(
      `Nearby: [unavailable](${CLAIM_LINK_SCHEME}clm_near). Here: [unavailable](${CLAIM_LINK_SCHEME}clm_here).`,
    );
  });

  it('links a claim at every place it was put, not only the first', () => {
    const markdown = '0.731 and again 0.731.';
    const c = claim({ claim_id: 'clm_1', rendered_value: '0.731', marks: [at(markdown, '0.731', 0), at(markdown, '0.731', 1)] });
    expect(linkifyClaims(markdown, [c])).toBe(
      `[0.731](${CLAIM_LINK_SCHEME}clm_1) and again [0.731](${CLAIM_LINK_SCHEME}clm_1).`,
    );
  });

  it('links a one-character value when the server says where it is', () => {
    const markdown = 'There are 5 assays.';
    const c = claim({ claim_id: 'clm_1', rendered_value: '5', marks: [at(markdown, '5')] });
    expect(linkifyClaims(markdown, [c])).toBe(`There are [5](${CLAIM_LINK_SCHEME}clm_1) assays.`);
  });

  it('does not link a span that no longer holds the claim value', () => {
    const c = claim({ claim_id: 'clm_1', rendered_value: '0.731', marks: [[0, 5]] });
    expect(linkifyClaims('0.732 is not it', [c])).toBe('0.732 is not it');
  });

  it('slices UTF-16 units: a character outside the BMP before the value does not shift the link', () => {
    const markdown = 'Score 😀 is 0.73.';
    const start = markdown.indexOf('0.73');
    const c = claim({ claim_id: 'clm_1', rendered_value: '0.73', marks: [[start, start + 4]] });
    expect(linkifyClaims(markdown, [c])).toBe(`Score 😀 is [0.73](${CLAIM_LINK_SCHEME}clm_1).`);
  });

  it('unwraps backticks around a placed value', () => {
    const markdown = 'The label is **`non_blocker`**.';
    const start = markdown.indexOf('non_blocker');
    const c = claim({ claim_id: 'clm_1', rendered_value: 'non_blocker', marks: [[start, start + 11]] });
    expect(linkifyClaims(markdown, [c])).toBe(`The label is **[non_blocker](${CLAIM_LINK_SCHEME}clm_1)**.`);
  });
});

describe('linkifyClaims on an answer with no recorded spans', () => {
  it('does not guess between two claims that share a value', () => {
    const a = claim({ claim_id: 'clm_a', rendered_value: 'unavailable' });
    const b = claim({ claim_id: 'clm_b', rendered_value: 'unavailable' });
    const result = linkifyClaims('Here it is unavailable, nearby it is unavailable.', [a, b]);
    expect(result).toBe('Here it is unavailable, nearby it is unavailable.');
    expect(result).not.toContain(CLAIM_LINK_SCHEME);
  });

  it('still links a value that only one claim has', () => {
    const a = claim({ claim_id: 'clm_a', rendered_value: 'unavailable' });
    const b = claim({ claim_id: 'clm_b', rendered_value: 'found' });
    expect(linkifyClaims('Here it is unavailable.', [a, b])).toBe(`Here it is [unavailable](${CLAIM_LINK_SCHEME}clm_a).`);
  });

  it('searches only outside a span the server placed', () => {
    const markdown = 'First 0.731 then 0.731.';
    const placed = claim({ claim_id: 'clm_p', rendered_value: '0.731', marks: [[markdown.lastIndexOf('0.731'), markdown.lastIndexOf('0.731') + 5]] });
    const loose = claim({ claim_id: 'clm_l', rendered_value: 'then' });
    const result = linkifyClaims(markdown, [placed, loose]);
    expect(result).toBe(`First 0.731 [then](${CLAIM_LINK_SCHEME}clm_l) [0.731](${CLAIM_LINK_SCHEME}clm_p).`);
  });
});

describe('numberEvidenceMarkers', () => {
  const A = 'evd_0a2416dcd3a04411b3d4123c1e9ed482';
  const B = 'evd_febaa3eb201d407f9cb51b8e0f166bae';
  const cites = [
    claim({ claim_id: 'clm_1', rendered_value: '', kind: 'scientific', citation_ids: [A] }),
    claim({ claim_id: 'clm_2', rendered_value: '', kind: 'scientific', citation_ids: [B, A] }),
  ];

  it('turns a raw evidence id into the number the sources list shows', () => {
    // Live e2e, 2026-09-26: "[evd_…]" was printed verbatim under the answer.
    expect(numberEvidenceMarkers(`Possible mechanism. [${A}] Drug dependence [@${B}].`, cites)).toBe(
      'Possible mechanism. [1] Drug dependence [2].',
    );
  });

  it('drops an id no claim cites rather than promise a source that is not listed', () => {
    expect(numberEvidenceMarkers('Another source evd_' + 'c'.repeat(32) + '.', cites)).toBe(
      'Another source.',
    );
  });
});
