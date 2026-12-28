import { useMemo, type ReactNode } from 'react';
import { Link } from 'react-router';
import ReactMarkdown, { defaultUrlTransform } from 'react-markdown';
import remarkGfm from 'remark-gfm';
import type { Components } from 'react-markdown';
import type { GroundedAnswer } from '../../../shared/api/types';
import { linkifyClaims, numberEvidenceMarkers, CLAIM_LINK_SCHEME } from '../lib/answerMarkdown';
import { ClaimChip } from './ClaimChip';
import { AnswerSources } from './AnswerSources';
import { LimitationBlock } from './LimitationBlock';
import { Bot } from 'lucide-react';
import { Callout } from '../../../shared/ui/callout';
import { FallbackBadge } from './FallbackBadge';

/** PROD-08: `answer_markdown` is model output — untrusted data, never an
 * instruction. react-markdown (without rehype-raw) already refuses to render
 * embedded HTML; this allowlist further restricts which block/inline
 * elements can appear at all, and `a`/`img` get their own guards below. */
const ALLOWED_TAGS: string[] = [
  'p', 'strong', 'em', 'ul', 'ol', 'li', 'code', 'pre', 'h3', 'h4', 'blockquote', 'table', 'thead', 'tbody', 'tr', 'th', 'td', 'a',
];

function buildComponents(sessionId: string, answer: GroundedAnswer): Components {
  const claimById = new Map(answer.claims.map((claim) => [claim.claim_id, claim]));
  const orderById = new Map(answer.claims.map((claim, index) => [claim.claim_id, index]));

  const components: Components = {
    a: ({ href, children }) => {
      if (href?.startsWith(CLAIM_LINK_SCHEME)) {
        const claimId = href.slice(CLAIM_LINK_SCHEME.length);
        const claim = claimById.get(claimId);
        if (claim) {
          return <ClaimChip claim={claim} sessionId={sessionId} index={orderById.get(claimId) ?? 0} />;
        }
      }
      // Any other link in model output is untrusted; only allow it to be an
      // ordinary external link, never same-tab navigation inside the app.
      if (href && /^https?:\/\//i.test(href)) {
        return (
          <a href={href} target="_blank" rel="noopener noreferrer nofollow" style={{ color: 'var(--link)' }}>
            {children}
          </a>
        );
      }
      return <>{children}</>;
    },
    img: () => null, // PROD-08 — no auto-loaded remote content from model output
  };
  return components;
}

export function AnswerRenderer({
  answer,
  sessionId,
  visuals,
}: {
  answer: GroundedAnswer;
  sessionId: string;
  /** Figures drawn by the server from the run's observations; shown after the narrative. */
  visuals?: ReactNode;
}) {
  const linkedMarkdown = useMemo(
    () => linkifyClaims(numberEvidenceMarkers(answer.answer_markdown, answer.claims), answer.claims),
    [answer],
  );
  const components = useMemo(() => buildComponents(sessionId, answer), [sessionId, answer]);

  return (
    <div className="space-y-4">
      {answer.is_fallback && (
        <Callout tone="warning" icon={<Bot />} title="Bản tóm tắt tự động" className="text-13">
          Mô hình chưa viết được câu trả lời đạt yêu cầu, nên hệ thống dựng bản này từ những số liệu đã được xác nhận.
        </Callout>
      )}

      <div className="prose-sm max-w-none text-sm leading-relaxed text-ink">
        <ReactMarkdown
          remarkPlugins={[remarkGfm]}
          allowedElements={ALLOWED_TAGS}
          unwrapDisallowed
          components={components}
          // react-markdown's default urlTransform strips any scheme it
          // doesn't allowlist (http/https/mailto/relative) *before* the `a`
          // component ever runs — silently turning every `claim:<id>` link
          // linkifyClaims produced into `href=""`. Pass claim: links through
          // untouched; every other URL still gets the default sanitizer.
          urlTransform={(url) => (url.startsWith(CLAIM_LINK_SCHEME) ? url : defaultUrlTransform(url))}
        >
          {linkedMarkdown}
        </ReactMarkdown>
      </div>

      {visuals}

      <AnswerSources claims={answer.claims} sessionId={sessionId} />

      <LimitationBlock limitations={answer.limitations} />

      {answer.recommended_next_steps.length > 0 && (
        <div className="rounded-lg p-3 bg-brand-soft-strong">
          <p className="mb-1.5 text-xs font-semibold text-ink">
            Gợi ý bước tiếp theo
          </p>
          <ul className="space-y-1">
            {answer.recommended_next_steps.map((step, index) => {
              const indices = step.basis_claim_ids
                .map((id) => answer.claims.findIndex((c) => c.claim_id === id))
                .filter((idx) => idx >= 0);
              return (
                <li key={index} className="text-xs text-ink-secondary">
                  • {step.text}
                  {indices.length > 0 ? (
                    <span style={{ color: 'var(--link)' }}>
                      {' '}
                      ({indices.map((idx) => `#${idx + 1}`).join(', ')})
                    </span>
                  ) : (
                    <span className="ml-1 italic text-ink-tertiary">
                      (chưa gắn với ý nào)
                    </span>
                  )}
                </li>
              );
            })}
          </ul>
        </div>
      )}

      <div className="space-y-1.5 border-t pt-3 text-xs">
        {/* candidate_generation/content_sha256/full IDs belong in the audit
            artifact (AnswerAuditViewer), not this footer — plan section 8.4:
            "không chiếm phần chân mọi message". */}
        <div className="flex flex-wrap items-center gap-2 text-ink-tertiary">
          <span>
            {answer.claims.length} ý được đối chiếu · {answer.limitations.length} lưu ý
          </span>
          <Link to={`/s/${sessionId}/answers/${answer.answer_id}`} className="font-medium underline text-link">
            Nguồn và kiểm chứng →
          </Link>
        </div>
        {answer.is_fallback && (
          <div className="flex flex-wrap items-center gap-2">
            <FallbackBadge />
            <Link to={`/s/${sessionId}/answers/${answer.answer_id}`} className="font-medium underline text-link">
              Xem vì sao →
            </Link>
          </div>
        )}
      </div>
    </div>
  );
}
