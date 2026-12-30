import type { Claim } from '../../../shared/api/types';

export const CLAIM_LINK_SCHEME = 'claim:';

/**
 * Which claim a number in the answer belongs to is a fact the server wrote
 * when it filled the placeholder (`claim.marks`: the UTF-16 spans of the
 * rendered value in `answer_markdown`, which JavaScript slices as it stands).
 * Searching the prose for a value again linked the wrong claim whenever two
 * fields rendered to the same text (28 of 482 chips on the 2026-12-29 audit's
 * replay), so a span is used only when it still holds the claim's own value,
 * and a value two claims share is never linked by searching.
 *
 * An answer written before spans were recorded has none. Those claims fall
 * back to the older search -- exact string, once per claim, longest value
 * first -- but only for a value no other claim shares, and never inside a span
 * the server already placed. A value that cannot be placed stays plain text:
 * the answer is never edited to force a chip in.
 *
 * `components.a` in AnswerRenderer turns the private `claim:` scheme into a
 * <ClaimChip>; any other href is still ordinary, safe markdown.
 */
export function linkifyClaims(markdown: string, claims: Claim[]): string {
  const link = (value: string, claim: Claim) => `[${value}](${CLAIM_LINK_SCHEME}${claim.claim_id})`;

  // 1. spans the server recorded, kept only where they still hold the value.
  const spans: { start: number; end: number; claim: Claim }[] = [];
  for (const claim of claims) {
    const value = claim.rendered_value;
    if (!value || !claim.marks) continue;
    for (const [start, end] of claim.marks) {
      if (markdown.slice(start, end) === value) spans.push({ start, end, claim });
    }
  }
  spans.sort((a, b) => a.start - b.start);
  const kept: typeof spans = [];
  for (const span of spans) {
    if (kept.length === 0 || span.start >= kept[kept.length - 1].end) kept.push(span);
  }

  // 2. claims with no recorded span: the older search, for unambiguous values.
  const sharedValues = new Set<string>();
  const seen = new Set<string>();
  for (const claim of claims) {
    const value = claim.rendered_value;
    if (!value) continue;
    if (seen.has(value)) sharedValues.add(value);
    seen.add(value);
  }
  const markedIds = new Set(kept.map((span) => span.claim.claim_id));
  const searchable = claims
    .filter((claim): claim is Claim & { rendered_value: string } =>
      Boolean(claim.rendered_value) && claim.rendered_value!.length >= 2
      && !(claim.marks && claim.marks.length > 0) && !markedIds.has(claim.claim_id)
      && !sharedValues.has(claim.rendered_value!))
    .sort((a, b) => b.rendered_value.length - a.rendered_value.length);
  const placed = new Set<string>();

  const search = (segment: string): string => {
    let result = '';
    let i = 0;
    outer: while (i < segment.length) {
      for (const claim of searchable) {
        if (placed.has(claim.claim_id)) continue;
        const value = claim.rendered_value;
        // A model frequently writes the raw value inside inline code, e.g.
        // "**`non_blocker`**" -- CommonMark never parses markdown syntax
        // *inside* a code span, so a link there would render as literal
        // bracket text. Check the backtick-wrapped form first and consume the
        // backticks with it; ClaimChip is monospace already.
        const wrapped = `\`${value}\``;
        if (segment.startsWith(wrapped, i)) {
          result += link(value, claim);
          placed.add(claim.claim_id);
          i += wrapped.length;
          continue outer;
        }
        if (segment.startsWith(value, i)) {
          result += link(value, claim);
          placed.add(claim.claim_id);
          i += value.length;
          continue outer;
        }
      }
      result += segment[i];
      i += 1;
    }
    return result;
  };

  let result = '';
  let cursor = 0;
  for (const { start, end, claim } of kept) {
    result += search(markdown.slice(cursor, start));
    let to = end;
    if (result.endsWith('`') && markdown[start - 1] === '`' && markdown[end] === '`') {
      result = result.slice(0, -1);
      to = end + 1;
    }
    result += link(claim.rendered_value!, claim);
    cursor = to;
  }
  return result + search(markdown.slice(cursor));
}

/** The order AnswerSources numbers cited evidence in: first appearance. */
export function citedEvidenceOrder(claims: Claim[]): string[] {
  const ordered: string[] = [];
  for (const claim of claims) {
    for (const id of claim.citation_ids) {
      if (!ordered.includes(id)) ordered.push(id);
    }
  }
  return ordered;
}

const EVIDENCE_TOKEN = /\[@?(evd_[0-9a-f]{32})\]|\b(evd_[0-9a-f]{32})\b/g;

/**
 * A model sometimes writes a raw evidence id into the prose — "[evd_0a24…]"
 * — which read as noise (live e2e, 2026-09-26). The id becomes the "[n]" of
 * the matching entry in "Nguồn được trích dẫn"; an id no claim cites is
 * dropped, since pointing at it would promise a source the list does not show.
 */
export function numberEvidenceMarkers(markdown: string, claims: Claim[]): string {
  const order = citedEvidenceOrder(claims);
  return markdown
    .replace(EVIDENCE_TOKEN, (_match, bracketed?: string, bare?: string) => {
      const index = order.indexOf((bracketed ?? bare)!);
      return index >= 0 ? `[${index + 1}]` : '';
    })
    .replace(/[ \t]+([.,;:])/g, '$1');
}
