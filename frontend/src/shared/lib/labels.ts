import type { LimitationCode, RunStatus } from '../api/types';

export const RUN_STATUS_LABEL: Record<RunStatus, string> = {
  queued: 'waiting',
  running: 'running',
  validating: 'validating',
  completed: 'completed',
  failed: 'failed',
  cancelled: 'cancelled',
};

export const INTENT_LABEL: Record<string, string> = {
  analysis: 'analysis',
  analysis_batch: 'batch analysis',
  // ADR 0010: report_qa/evidence_research/attribution no longer route as
  // distinct destinations — new runs land on decision_support. The three
  // legacy labels stay so a historical run still renders.
  decision_support: 'decision support',
  report_qa: 'ask about the report',
  evidence_research: 'evidence search',
  attribution: 'attribution',
  structure_recognition: 'structure recognition',
  clarification_required: 'needs clarification',
  out_of_scope: 'out of scope',
};

/** Plan section 9.4 — each code a fixed, non-optional sentence. A
 * limitation is content, not a disclaimer to summarize or shorten. Five of
 * them belong to the activity workflow's artifacts, and the last to a value
 * the researcher supplied (#61). */
export const LIMITATION_LABEL: Record<LimitationCode, string> = {
  uncalibrated_probability:
    'The model probability is uncalibrated — not a calibrated clinical risk.',
  applicability_is_rule_based:
    'Applicability is assessed by a fixed rule (element_rules_v1), not a learned out-of-distribution detector.',
  attribution_not_causality:
    'Attribution only shows the model\'s contribution weights for exactly one endpoint/task; it does not prove causation.',
  endpoint_unavailable: 'One or more of the requested endpoints are currently unavailable for this molecule.',
  evidence_scope_limited:
    'The cited evidence has a limited scope — it is not a comprehensive review of the literature.',
  screening_not_safety_assessment:
    'This is a computational screening result, not a safety assessment or a clinical recommendation.',
  background_not_measurement:
    'This section relies on background documents from a reviewed knowledge pack: it explains what a test or method can and cannot show, it is not a measurement of this compound, and it does not change the model score or the cross-check conclusion.',
  knowledge_pack_not_approved:
    'This section cites a knowledge pack that the owner has not approved: it is a preview to read and check, not reviewed evidence, and it does not change the model score or the cross-check conclusion.',
  evidence_full_text_not_read:
    'At least one cited paper was read only as an abstract; results that appear only in the body text or tables were not checked.',
  activity_interval_is_marginal_coverage:
    'The activity interval covers the stated proportion across many candidates, not a guarantee for this candidate specifically.',
  pic50_not_therapeutic_efficacy:
    'pIC50 is an in-vitro potency estimate for one target in one assay context; it says nothing about therapeutic efficacy.',
  activity_model_not_admitted:
    'The activity model that produced this estimate has not passed admission, so it has not been validated for use in decisions.',
  policy_decision_not_a_measurement:
    'Priority is the output of a fixed rule applied to the estimate, not a second measurement.',
  toxicity_not_run_not_negative:
    'The toxicity assessment step has not run for this candidate — that means no result, not a negative result.',
  user_supplied_value_not_verified:
    'This number was supplied by the researcher — it is an input to the calculation, not a measurement made or verified by this product.',
};

export const ERROR_CODE_LABEL: Record<string, string> = {
  invalid_request: 'Invalid request.',
  invalid_smiles: 'Invalid SMILES.',
  not_found: 'Not found.',
  session_not_found: 'Session not found.',
  analysis_not_found: 'Analysis not found.',
  screening_not_found: 'This screening was not found in the session or in the replay data.',
  api_route_not_found: 'The API has no such route. The frontend and control plane may be out of version sync.',
  unauthenticated: 'The authentication token is invalid or has expired.',
  forbidden: 'You do not have permission to do this.',
  conflict: 'The state has changed; please reload.',
  endpoint_unavailable: 'This endpoint is currently unavailable.',
  explanation_not_supported:
    'This model has no per-token explanation (random forest, graph memory and SMILESGNN networks cannot produce one). Choose a ChemBERTa model to see an explanation.',
  capability_unavailable: 'This deployment has not enabled that feature.',
  structure_recognition_unavailable: 'The structure recognition service is not responding.',
  smiles_not_detected: 'No structure was recognised in the image. Try a clearer image or enter a SMILES.',
  predictor_not_ready: 'The predictor is not ready.',
  predictor_protocol_error: 'The predictor returned an invalid response.',
  runtime_unavailable: 'The agent runtime is currently unavailable.',
  runtime_protocol_error: 'The agent runtime returned an invalid response.',
  model_not_supported:
    'The provider could not run the selected model. Choose another model in the model box of the chat.',
  ai_credential_rejected:
    'The model provider rejected the system key. The operator needs to check the key or the balance.',
  run_budget_exhausted:
    'The agent used up the steps or tokens allowed for a turn without an answer that passed validation. Ask a narrower question.',
  spend_cap_reached:
    'The daily limit for asking the agent has been reached. The limit reopens on the new day (UTC); predictions are still available.',
  tool_denied: 'The tool was refused by the capability profile.',
  tool_timeout: 'The tool call exceeded the allowed time.',
  provider_rate_limited: 'The model provider is rate-limiting requests.',
  evidence_unavailable: 'Evidence is currently unavailable.',
  answer_validation_failed: 'The answer did not pass validation.',
  deadline_exceeded: 'The run exceeded its allowed time.',
  internal_error: 'Internal system error.',
};

export function errorMessage(code: string, fallback: string): string {
  return ERROR_CODE_LABEL[code] ?? fallback;
}
