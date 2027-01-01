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
      ? 'This is the conclusion approved earlier. The latest turn has a new proposal that has not been approved, so it is not shown here.'
      : 'This is the conclusion approved earlier.';
  }
  if (trusted.basis === 'none') {
    return trusted.unpublished_proposal_present
      ? 'No approved conclusion yet. The latest turn has a proposal that has not been approved, so it is not shown as a conclusion.'
      : 'No approved conclusion yet.';
  }
  return null;
}
