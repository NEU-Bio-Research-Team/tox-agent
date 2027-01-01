import { Check, CircleAlert, CircleCheck, CircleHelp, Minus, Wrench } from 'lucide-react';
import type { RunResult } from '../../../shared/api/endpoints';
import { Callout, type Tone } from '../../../shared/ui/callout';
import { cn } from '../../../shared/ui/utils';

export const NO_CONFIRMED_FACTS = 'No well-founded fact to publish yet';

/**
 * How an answer was checked, said in plain words (#47, §10.3).
 *
 * "Matches the source" is never presented as "scientifically correct": the words
 * say exactly what the system did. An old run with no check record is shown as
 * *no verification information yet*, never assumed to have passed.
 *
 * When a result is held back, the card says three things: which facts could be
 * confirmed, which claims have no source support, and what is needed to go on.
 * The three steps below show where the answer stopped, so the reader need not
 * know the names of the technical steps.
 */
export function ReleaseBanner({ result }: { result: RunResult | null | undefined }) {
  if (!result) return null;
  const view = releaseView(result);
  return (
    <Callout tone={view.tone} icon={<view.Icon />} title={view.title} role="status" aria-label="Release status" className="border-transparent text-13">
      <p className="text-ink-secondary">{view.detail}</p>
      {view.steps.length > 0 ? <Steps steps={view.steps} /> : null}
    </Callout>
  );
}

type StepState = 'done' | 'issue' | 'todo' | 'skipped';
interface Step {
  label: string;
  state: StepState;
}

const STEP_STATE_TEXT: Record<StepState, string> = {
  done: 'done',
  issue: 'not passed',
  todo: 'not reached',
  skipped: 'skipped',
};

/** Where the answer got to: written, checked against sources, published. */
function Steps({ steps }: { steps: Step[] }) {
  return (
    <ol aria-label="Checking steps" className="mt-2.5 flex flex-wrap items-center gap-x-1 gap-y-1.5">
      {steps.map((step, index) => (
        <li key={step.label} className="flex items-center gap-1">
          {index > 0 ? <span className="mx-1 h-px w-4 bg-line-strong" aria-hidden="true" /> : null}
          <span
            className={cn(
              'flex size-[18px] items-center justify-center rounded-full border text-ink',
              step.state === 'done' && 'border-success bg-success text-canvas',
              step.state === 'issue' && 'border-warning bg-warning text-canvas',
              step.state === 'todo' && 'border-line-strong bg-transparent text-ink-tertiary',
              step.state === 'skipped' && 'border-dashed border-line-strong bg-transparent text-ink-tertiary',
            )}
            aria-hidden="true"
          >
            {step.state === 'done' ? <Check className="size-3" strokeWidth={3} /> : null}
            {step.state === 'issue' ? <span className="text-2xs font-bold leading-none">!</span> : null}
            {step.state === 'skipped' ? <Minus className="size-3" /> : null}
          </span>
          <span className={cn('text-xs', step.state === 'todo' || step.state === 'skipped' ? 'text-ink-tertiary' : 'font-medium text-ink')}>
            {step.label}
            <span className="sr-only"> ({STEP_STATE_TEXT[step.state]})</span>
          </span>
        </li>
      ))}
    </ol>
  );
}

interface ReleaseView {
  title: string;
  detail: string;
  tone: Tone;
  Icon: typeof CircleCheck;
  steps: Step[];
}

type LegacyRelease = NonNullable<RunResult['legacy_release']>;

/**
 * A run under the `legacy` release policy records no run result, but the
 * release gate still reviewed it and wrote what happened. Say that, in the
 * gate's own terms: under `legacy` a review that still blocked a claim is
 * released anyway, so "published" is never read as "passed".
 */
function legacyReleaseView(release: LegacyRelease): ReleaseView {
  const written: Step = { label: 'Drafting', state: 'done' };
  const published: Step = { label: 'Published', state: 'done' };
  switch (release.outcome) {
    case 'reviewed':
      return {
        title: 'Claims cross-checked against sources',
        detail: 'Each claim in the answer was reviewed by an independent checker and matches its sources. Matching sources does not mean the conclusion is certainly scientifically correct.',
        tone: 'success',
        Icon: CircleCheck,
        steps: [written, { label: 'Cross-check sources', state: 'done' }, published],
      };
    case 'repaired_and_reviewed':
      return {
        title: 'Revised once before it matched the sources',
        detail:
          'On the first cross-check some claims were not fully supported by their sources, so the answer was revised once; the revised version matches its sources. Matching sources does not mean the conclusion is certainly scientifically correct.',
        tone: 'info',
        Icon: Wrench,
        steps: [written, { label: 'Revised', state: 'done' }, { label: 'Cross-check sources', state: 'done' }, published],
      };
    case 'released_with_unresolved_review': {
      const open = release.unresolved_claim_count;
      return {
        title: 'Published, but some claims are still not supported by sources',
        detail: `${open === 1 ? '1 claim is' : open > 1 ? `${open} claims are` : 'Some claims are'} still not supported by their sources after the revision. The answer is still shown, so read those claims with caution.`,
        tone: 'warning',
        Icon: CircleAlert,
        steps: [written, { label: 'Cross-check sources', state: 'issue' }, published],
      };
    }
    case 'fallback':
      return {
        title: 'Only states facts the system looked up',
        detail: 'The model could not produce a valid answer, so the answer contains only facts the system looked up itself; no claim needed cross-checking.',
        tone: 'neutral',
        Icon: CircleHelp,
        steps: [],
      };
    default:
      return {
        title: 'This answer could not be cross-checked',
        detail: 'The source cross-check could not run or there was no claim to check, so the answer is shown without being cross-checked.',
        tone: 'neutral',
        Icon: CircleHelp,
        steps: [written, { label: 'Cross-check sources', state: 'skipped' }, published],
      };
  }
}

export function releaseView(result: RunResult): ReleaseView {
  if (!result.recorded) {
    if (result.legacy_release) return legacyReleaseView(result.legacy_release);
    return {
      title: 'No verification information yet',
      detail: 'This answer was created before the system recorded the check, so it is unclear whether it was checked.',
      tone: 'neutral',
      Icon: CircleHelp,
      steps: [],
    };
  }
  const reviewed = result.review_status;
  if (result.disposition === 'publish' && reviewed === 'repaired_and_passed') {
    return {
      title: 'Revised once before it matched the sources',
      detail:
        'One claim was not supported by its source and was removed or narrowed. The rest matches its sources; that does not mean the conclusion is certainly scientifically correct.',
      tone: 'info',
      Icon: Wrench,
      steps: [
        { label: 'Drafting', state: 'done' },
        { label: 'Revised', state: 'done' },
        { label: 'Cross-check sources', state: 'done' },
        { label: 'Published', state: 'done' },
      ],
    };
  }
  if (result.disposition === 'publish') {
    const skipped = reviewed === 'not_reviewed_by_design';
    return {
      title: skipped ? 'The content has not been re-read' : 'The figures were cross-checked against sources',
      detail: skipped
        ? 'This deployment checks only numbers and format; there is no step that re-reads the meaning of the answer.'
        : 'Every number in the answer matches the model result or the paper it cites. Matching sources does not mean the conclusion is certainly scientifically correct.',
      tone: skipped ? 'neutral' : 'success',
      Icon: skipped ? CircleHelp : CircleCheck,
      steps: [
        { label: 'Drafting', state: 'done' },
        { label: 'Cross-check sources', state: skipped ? 'skipped' : 'done' },
        { label: 'Published', state: 'done' },
      ],
    };
  }
  const needed = neededInputs(result);
  const facts = listOf(result, 'confirmed_facts').length;
  const unresolved = listOf(result, 'unresolved_claim_ids').length;
  // partial_facts can also be a server coverage note or a withheld draft.
  // Neither a non-null answer reference nor this disposition proves a fact.
  if (result.disposition === 'partial_facts' && facts === 0) {
    const skipped = reviewed === 'not_applicable';
    const reason = result.execution_outcome === 'provider_failed'
      ? 'The source to be checked could not be reached. You can try again or provide a specific document.'
      : skipped
        ? 'No claim had enough basis to cross-check. Information about the lookup is not a scientific conclusion.'
        : reviewed === 'blocked'
          ? 'The cited sources do not fully support a claim in the draft. The system kept the draft.'
          : 'Verification did not finish, so no conclusion can be published yet.';
    return {
      title: NO_CONFIRMED_FACTS,
      detail: reason + (needed.length ? ` Still needed: ${needed.join('; ')}.` : ''),
      tone: 'warning',
      Icon: CircleAlert,
      steps: [
        { label: 'Drafting', state: skipped ? 'skipped' : 'done' },
        { label: 'Cross-check sources', state: skipped ? 'skipped' : 'issue' },
        { label: 'Published', state: 'todo' },
      ],
    };
  }
  return {
    title: result.disposition === 'partial_facts' ? 'Publish only confirmed facts' : 'Result held back, not published',
    detail:
      `${facts > 0 ? `${facts} confirmed ${facts === 1 ? 'fact is' : 'facts are'} still kept; ` : ''}` +
      `${unresolved > 0 ? `${unresolved} ${unresolved === 1 ? 'claim' : 'claims'} without source support ${unresolved === 1 ? 'is' : 'are'} not shown; ` : ''}` +
      `${reviewOutcome(reviewed)}.` +
      (needed.length > 0 ? ` Still needed: ${needed.join('; ')}.` : ' The draft can be viewed only on the verification screen.'),
    tone: 'warning',
    Icon: CircleAlert,
    steps: [
      { label: 'Drafting', state: 'done' },
      { label: 'Cross-check sources', state: 'issue' },
      { label: result.disposition === 'partial_facts' ? 'Publish the confirmed part' : 'Published', state: result.disposition === 'partial_facts' ? 'done' : 'todo' },
    ],
  };
}

function neededInputs(result: RunResult): string[] {
  return listOf(result, 'needed_inputs').map(String);
}

function listOf(result: RunResult, key: string): unknown[] {
  const value = ((result.detail ?? {}) as Record<string, unknown>)[key];
  return Array.isArray(value) ? value : [];
}

function reviewOutcome(status: string | null | undefined): string {
  switch (status) {
    case 'blocked':
      return 'some claims are still not supported by sources';
    case 'cannot_judge':
      return 'not enough basis to assess';
    case 'incomplete':
      return 'the cross-check did not finish';
    case 'timed_out':
      return 'the cross-check timed out';
    case 'not_applicable':
      return 'no claim needed cross-checking';
    default:
      return 'cross-check result unclear';
  }
}
