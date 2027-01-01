import type { ScreeningDetail } from '../../../shared/api/endpoints';

/**
 * Artifact card of an activity screening (AG-UI, §10.2).
 *
 * Three areas are kept apart because they are three different kinds of fact: the value
 * the model predicted, the policy's decision, and the workflow state. They are not merged,
 * so the reader does not mistake a policy decision for a measurement.
 *
 * `not_run` and `failed` always carry a text label with a sentence saying "not a
 * negative result" — colour alone is not enough, and a stage that has not run is never
 * presented as checked and safe.
 *
 * The nested fields of a screening are open JSON in the OpenAPI, so they are read through
 * the narrow accessors below: a missing field is said to be "unknown", not guessed.
 */
export function ScreeningCard({ screening }: { screening: ScreeningDetail }) {
  const subject = dict(screening.subject);
  const target = dict(subject.target);
  const estimate = screening.activity_estimate == null ? null : dict(screening.activity_estimate);
  const value = dict(estimate?.estimate);
  const interval = numbers(value.prediction_interval);
  const model = dict(estimate?.model);
  const applicability = dict(estimate?.applicability);
  const decision = screening.prioritisation_decision == null
    ? null
    : dict(screening.prioritisation_decision);
  const policy = dict(decision?.policy);
  const stages = dict(screening.stages);
  const activity = dict(stages.activity);
  const prioritisation = dict(stages.prioritisation);
  const toxicity = dict(stages.toxicity);

  return (
    <section className="space-y-3 text-sm text-ink" aria-label="Screening card">
      <header className="space-y-1">
        <h3 className="text-sm font-semibold">
          {text(target.target_id) ?? 'Target unknown'}
          {text(target.variant) ? ` (${text(target.variant)})` : ''} ·{' '}
          {text(subject.assay_context) ?? 'assay context unknown'}
        </h3>
        <p className="font-mono text-xs text-ink-secondary">
          {text(subject.canonical_smiles)}
        </p>
        <p className="text-xs text-ink-secondary">
          {screening.mode === 'replay'
            ? 'Read back from the frozen record (no model was run).'
            : 'Served live.'}
        </p>
      </header>

      <div className="space-y-1">
        <h4 className="text-xs font-semibold uppercase text-ink-secondary">
          Activity estimate
        </h4>
        {estimate == null ? (
          <p>
            No estimate:{' '}
            {text(activity.status) === 'failed'
              ? `the activity stage failed (${text(activity.failure_code) ?? 'code unknown'}).`
              : 'the activity stage produced no estimate.'}{' '}
            <strong>This is not a negative result or evidence of inactivity.</strong>
          </p>
        ) : (
          <>
            <p>
              Predicted pIC50 <strong>{text(value.predicted_pic50) ?? String(value.predicted_pic50)}</strong>
              {interval.length === 2
                ? ` · about ${Math.round((number(value.interval_level) ?? 0) * 100)}%: ${interval[0]}–${interval[1]}`
                : ''}
            </p>
            <p style={{ color: 'var(--ink-secondary)' }}>
              Model {text(model.model_id) ?? 'unknown'}{' '}
              {screening.model_admitted
                ? '(admitted)'
                : '(not admitted — not vetted enough to base a decision on)'}
              {'. '}
              Applicability: ligand {text(applicability.ligand) ?? 'unknown'}, target{' '}
              {text(applicability.target) ?? 'unknown'}, joint {text(applicability.joint) ?? 'unknown'}.
            </p>
            <p style={{ color: 'var(--ink-secondary)' }}>
              pIC50 is in-vitro potency on this target and context, not therapeutic efficacy. The predicted interval is mean coverage over the validation residuals, not a guarantee for this compound specifically.
            </p>
          </>
        )}
      </div>

      <div className="space-y-1">
        <h4 className="text-xs font-semibold uppercase text-ink-secondary">
          Priority decision (policy)
        </h4>
        {decision == null ? (
          <p>No policy decision for this screening yet.</p>
        ) : (
          <>
            <p>
              <strong>{(text(decision.status) ?? 'unknown').toUpperCase()}</strong>
              {' · '}
              {strings(decision.reason_codes).join(', ') || 'no reason code'}
            </p>
            <p style={{ color: 'var(--ink-secondary)' }}>
              pIC50 threshold {number(policy.threshold_pic50) ?? 'unknown'} (
              {text(policy.threshold_source) ?? 'source unknown'}). This is the output of a fixed rule, not a measurement and not a conclusion of the investigator.
            </p>
          </>
        )}
      </div>

      <div className="space-y-1">
        <h4 className="text-xs font-semibold uppercase text-ink-secondary">
          Stage status
        </h4>
        <ul className="space-y-1">
          <li>
            Activity: <strong>{stageLabel(text(activity.status))}</strong>
            {text(activity.failure_code) ? ` (${text(activity.failure_code)})` : ''}
          </li>
          <li>
            Priority: <strong>{stageLabel(text(prioritisation.status))}</strong>
            {text(prioritisation.decision) ? ` → ${text(prioritisation.decision)}` : ''}
          </li>
          <li>
            Toxicity: <strong>{stageLabel(text(toxicity.status))}</strong>
            {text(toxicity.not_run_reason) ? ` (${text(toxicity.not_run_reason)})` : ''}
            {text(toxicity.failure_code) ? ` (${text(toxicity.failure_code)})` : ''}
            {text(toxicity.status) !== 'completed' && (
              <>
                {' '}
                <strong>Not run, or failed, is not a negative result.</strong>
              </>
            )}
            {toxicity.frozen_analysis_available === true
              ? ' A frozen toxicity analysis is attached.'
              : ''}
          </li>
        </ul>
      </div>
    </section>
  );
}

type Dict = Record<string, unknown>;

function dict(value: unknown): Dict {
  return value !== null && typeof value === 'object' ? (value as Dict) : {};
}

function text(value: unknown): string | undefined {
  if (typeof value === 'string') return value;
  return typeof value === 'number' ? String(value) : undefined;
}

function number(value: unknown): number | undefined {
  return typeof value === 'number' ? value : undefined;
}

function numbers(value: unknown): number[] {
  return Array.isArray(value) ? value.filter((item): item is number => typeof item === 'number') : [];
}

function strings(value: unknown): string[] {
  return Array.isArray(value) ? value.map(String) : [];
}

function stageLabel(status: string | undefined): string {
  switch (status) {
    case 'completed':
      return 'finished';
    case 'failed':
      return 'failed';
    case 'not_run':
      return 'not run';
    default:
      return 'unknown';
  }
}
