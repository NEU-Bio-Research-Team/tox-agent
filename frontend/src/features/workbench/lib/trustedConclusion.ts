import type { DecisionDossier, ScientificCase } from '../../../shared/api/types';

/**
 * The one place a conclusion's standing is worded.
 *
 * The server decides which conclusion a reader may be told is the case's
 * (`trusted_conclusion`); a view never reads `conclusion` directly to answer
 * "what can this case say?". A proposal that no published answer carries is
 * not that, wherever it is shown.
 */
export type TrustedConclusion = DecisionDossier['trusted_conclusion'];
export type ConclusionBasis = TrustedConclusion['basis'];

export function trustedConclusionOf(source: Pick<DecisionDossier | ScientificCase, 'trusted_conclusion'>): TrustedConclusion {
  return source.trusted_conclusion;
}

/** One sentence on where the shown conclusion comes from; null when it needs none. */
export function basisNote(trusted: TrustedConclusion): string | null {
  if (trusted.basis === 'earlier_release') {
    return trusted.unpublished_proposal_present
      ? 'Đây là kết luận đã được duyệt trước đó. Lượt gần nhất có đề xuất mới nhưng chưa được duyệt nên chưa hiển thị ở đây.'
      : 'Đây là kết luận đã được duyệt trước đó.';
  }
  if (trusted.basis === 'none') {
    return trusted.unpublished_proposal_present
      ? 'Chưa có kết luận được duyệt. Lượt gần nhất có một đề xuất chưa được duyệt nên không hiển thị như kết luận.'
      : 'Chưa có kết luận được duyệt.';
  }
  return null;
}
