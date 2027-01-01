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
import { plural } from '../../../shared/lib/plural';

/** PROD-08: `answer_markdown` is model output — untrusted data, never an
 * instruction. react-markdown (without rehype-raw) already refuses to render
 * embedded HTML; this allowlist further restricts which block/inline
 * elements can appear at all, and `a`/`img` get their own guards below. */
const ALLOWED_TAGS: string[] = [
  'p', 'strong', 'em', 'ul', 'ol', 'li', 'code', 'pre', 'h1', 'h2', 'h3', 'h4', 'blockquote', 'hr', 'table', 'thead', 'tbody', 'tr',
  'th', 'td', 'a',
];

/** Headings in model output are demoted two levels. The page around an answer
 * already owns h1 and h2, and a model's `#` is a title for its own answer, not
 * for the page. They used to be dropped from the allowlist, which unwrapped them
 * into plain lines (live 2026-12-28: a 4,000-character answer with five headings
 * read as one block of text); `prose-sm` here was never styled, so lists and
 * tables had no marks either. */
const HEADING_CLASS = {
  h1: 'mt-1 mb-2 text-base font-semibold leading-snug text-ink',
  h2: 'mt-5 mb-1.5 border-b border-line pb-1 text-15 font-semibold leading-snug text-ink first:mt-0',
  h3: 'mt-4 mb-1 text-sm font-semibold text-ink',
  h4: 'mt-3 mb-1 text-sm font-medium text-ink-secondary',
} as const;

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
    // Typography. Elements are demoted (h1 -> h3, h2 -> h4, ...) so the page's own
    // heading outline is not disturbed by a model's title.
    h1: ({ children }) => <h3 className={HEADING_CLASS.h1}>{children}</h3>,
    h2: ({ children }) => <h4 className={HEADING_CLASS.h2}>{children}</h4>,
    h3: ({ children }) => <h5 className={HEADING_CLASS.h3}>{children}</h5>,
    h4: ({ children }) => <h6 className={HEADING_CLASS.h4}>{children}</h6>,
    p: ({ children }) => <p className="my-2 first:mt-0 last:mb-0">{children}</p>,
    ul: ({ children }) => <ul className="my-2 list-disc space-y-1 pl-5 marker:text-ink-tertiary">{children}</ul>,
    ol: ({ children }) => <ol className="my-2 list-decimal space-y-1 pl-5 marker:text-ink-tertiary">{children}</ol>,
    strong: ({ children }) => <strong className="font-semibold">{children}</strong>,
    hr: () => <hr className="my-4 border-line" />,
    blockquote: ({ children }) => (
      <blockquote className="my-3 border-l-2 border-line pl-3 text-ink-secondary">{children}</blockquote>
    ),
    // A wide table scrolls sideways rather than widening the message. No box: a line under the
    // header and a hairline between rows, as in the rest of the page's prose.
    table: ({ children }) => (
      <div className="my-3 overflow-x-auto">
        <table className="w-full border-collapse text-13">{children}</table>
      </div>
    ),
    th: ({ children }) => (
      <th className="border-b border-line-strong px-3 py-2 text-left align-bottom text-xs font-semibold text-ink-secondary first:pl-0">{children}</th>
    ),
    td: ({ children }) => <td className="border-b border-line px-3 py-2 align-top text-ink first:pl-0">{children}</td>,
  };
  return components;
}

export function AnswerRenderer({
  answer,
  sessionId,
  visuals,
  summary,
}: {
  answer: GroundedAnswer;
  sessionId: string;
  /** Figures drawn by the server from the run's observations; shown after the narrative. */
  visuals?: ReactNode;
  /** The server's one-statement account of the independent check; shown before it. */
  summary?: ReactNode;
}) {
  const linkedMarkdown = useMemo(
    // Link first: the server's spans index the markdown as it was stored, and
    // numbering evidence ids moves text.
    () => numberEvidenceMarkers(linkifyClaims(answer.answer_markdown, answer.claims), answer.claims),
    [answer],
  );
  const components = useMemo(() => buildComponents(sessionId, answer), [sessionId, answer]);

  return (
    <div className="space-y-4">
      {answer.is_fallback && (
        <Callout tone="warning" icon={<Bot />} title="Automatic summary" className="border-transparent text-13">
          The model could not write an acceptable answer, so the system built this version from the figures that were confirmed.
        </Callout>
      )}

      {summary}

      <div className="max-w-none text-sm leading-relaxed text-ink">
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

      <AnswerSources claims={answer.claims} sessionId={sessionId} answerId={answer.answer_id} />

      <LimitationBlock limitations={answer.limitations} />

      {answer.recommended_next_steps.length > 0 && (
        <div className="rounded-lg p-3 bg-brand-soft-strong">
          <p className="mb-1.5 text-xs font-semibold text-ink">
            Suggested next steps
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
                      (not linked to any claim yet)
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
            "must not take up the foot of every message". */}
        <div className="flex flex-wrap items-center gap-2 text-ink-tertiary">
          <span>
            {plural(answer.claims.length, 'claim')} checked · {plural(answer.limitations.length, 'note')}
          </span>
          <Link to={`/s/${sessionId}/answers/${answer.answer_id}`} className="font-medium underline text-link print:hidden">
            Sources and verification →
          </Link>
        </div>
        {answer.is_fallback && (
          <div className="flex flex-wrap items-center gap-2">
            <FallbackBadge />
            <Link to={`/s/${sessionId}/answers/${answer.answer_id}`} className="font-medium underline text-link print:hidden">
              See why →
            </Link>
          </div>
        )}
      </div>
    </div>
  );
}
