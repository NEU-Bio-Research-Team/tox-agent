import { useQuery } from '@tanstack/react-query';
import { listScreenings, type ScreeningSummary, type SubjectRef } from '../../../shared/api/endpoints';
import { ApiError } from '../../../shared/api/types';
import { cn } from '../../../shared/ui/utils';

export interface SubjectOption {
  /** `analysis:<id>` or `screening:<id>` — a stable key for comparing choices. */
  key: string;
  ref: SubjectRef;
  label: string;
  detail: string;
}

/**
 * Choose the subject for the next question (AG-UI, §10.2).
 *
 * Ligand, target and context are told apart clearly: the same molecule on two targets
 * is two different subjects, so the label always says all three. The choice is explicit;
 * when the session has several subjects and none is chosen, the system asks again rather
 * than taking the first, so this component never chooses for the user.
 *
 * Changing the selection while a run is waiting does not change that run's subject: it was
 * bound when the message was received. The note below says so to the user, because
 * otherwise changing the selection would look like it had changed the running run too.
 */
export function SubjectSelector({
  sessionId,
  activeAnalysis,
  selected,
  onSelect,
  runPending = false,
}: {
  sessionId: string;
  activeAnalysis?: { analysis_id: string; canonical_smiles?: string | null } | null;
  selected?: string;
  onSelect: (option: SubjectOption) => void;
  runPending?: boolean;
}) {
  const screenings = useQuery({
    queryKey: ['screenings', sessionId],
    queryFn: () => listScreenings(sessionId),
    // 404 = the deployment has no activity replay: there is no screening, so this is not
    // an error to show the user.
    retry: (count, error) => !(error instanceof ApiError && error.status === 404) && count < 2,
  });

  const options = subjectOptions(activeAnalysis, screenings.data?.screenings ?? []);
  if (options.length === 0) return null;

  return (
    <div className="space-y-1" aria-label="Choose a subject">
      <div className="flex flex-wrap gap-1.5">
        {options.map((option) => {
          const isSelected = option.key === selected;
          return (
            <button
              key={option.key}
              type="button"
              aria-pressed={isSelected}
              onClick={() => onSelect(option)}
              className={cn(
                'rounded-full border px-2.5 py-1 text-left text-xs transition-colors',
                isSelected ? 'border-brand bg-brand-soft text-brand-ink' : 'border-line text-ink-secondary hover:bg-surface-muted',
              )}
            >
              <span className="font-semibold">{option.label}</span>
              <span className="ml-1">{option.detail}</span>
            </button>
          );
        })}
      </div>
      {options.length > 1 && !selected && (
        <p className="text-xs text-ink-secondary">
          This session has several subjects. Choose one before asking — the system will not choose for you.
        </p>
      )}
      {runPending && (
        <p className="text-xs text-ink-secondary">
          A question in progress still answers about the subject selected when it was sent; changing the selection only applies to later questions.
        </p>
      )}
    </div>
  );
}

export function subjectOptions(
  activeAnalysis: { analysis_id: string; canonical_smiles?: string | null } | null | undefined,
  screenings: ScreeningSummary[],
): SubjectOption[] {
  const options: SubjectOption[] = [];
  if (activeAnalysis?.analysis_id) {
    options.push({
      key: `analysis:${activeAnalysis.analysis_id}`,
      ref: { kind: 'analysis', analysis_id: activeAnalysis.analysis_id },
      label: 'Toxicity analysis',
      detail: activeAnalysis.canonical_smiles ?? activeAnalysis.analysis_id,
    });
  }
  for (const screening of screenings) {
    const target = (screening.target ?? {}) as Record<string, unknown>;
    const targetId = String(target.target_id ?? 'target unknown');
    const variant = target.variant ? ` (${String(target.variant)})` : '';
    options.push({
      key: `screening:${screening.screening_id}`,
      ref: { kind: 'activity_screening', screening_id: screening.screening_id },
      label: `${targetId}${variant}`,
      detail: `${describeAssayContext(screening.assay_context)} · ${
        screening.toxicity_run ? 'toxicity run' : 'toxicity not run'
      }`,
    });
  }
  return options;
}

/**
 * `IC50|wild_type` said the way a reader would: "IC50 · wild type". An unknown
 * variant is shown as written; nothing is guessed.
 */
export function describeAssayContext(context: string | null | undefined): string {
  if (!context) return 'context unclear';
  return context
    .split('|')
    .map((part) => (part === 'wild_type' ? 'wild type' : part))
    .join(' · ');
}
