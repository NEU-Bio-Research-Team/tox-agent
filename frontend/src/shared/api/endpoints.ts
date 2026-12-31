import { apiBlob, apiRequest } from './client';
import type { components } from './openapi';
import { collectSequencedPages } from './pagination';
import type {
  AcceptedResponse,
  AddCaseContextInput,
  AnalysisProjection,
  AnswerVisualsResponse,
  AtomAttribution,
  AttributionListResponse,
  CancelResponse,
  DecisionDossier,
  EventListResponse,
  EvidenceListResponse,
  EvidenceRecordView,
  ExplainRequest,
  GroundedAnswer,
  Message,
  MessageListResponse,
  ObservationResponse,
  PredictCapabilities,
  PreferredLanguage,
  QuickPredictBatchRequest,
  QuickPredictBatchResult,
  QuickPredictCompareRequest,
  QuickPredictCompareResult,
  QuickPredictRequest,
  QuickPredictResult,
  CompoundNameResult,
  RecognizedStructure,
  ReportArtifact,
  FigureCreated,
  KnowledgeAssetList,
  PassageComparison,
  SourceStatusResult,
  StandingScenario,
  RunDetail,
  ScientificCase,
  ScientificCaseEventsResponse,
  ScientificCaseListResponse,
  SetCaseScopeInput,
  SessionListResponse,
  SessionProjection,
  SessionResponse,
  ToxAgentEvent,
} from './types';

type Schemas = components['schemas'];

export interface CreateSessionInput {
  preferred_language?: PreferredLanguage;
  title?: string;
  client_session_id?: string;
}

export function createSession(input: CreateSessionInput = {}): Promise<SessionResponse> {
  return apiRequest('/v1/sessions', { method: 'POST', body: input });
}

export type SessionSettings = Schemas['SessionSettings'];

export function getSessionSettings(sessionId: string): Promise<SessionSettings> {
  return apiRequest(`/v1/sessions/${sessionId}/settings`);
}

export function updateSessionSettings(sessionId: string, input: SessionSettings): Promise<SessionSettings> {
  return apiRequest(`/v1/sessions/${sessionId}/settings`, { method: 'PATCH', body: input });
}

export function renameSession(sessionId: string, input: { title: string; expected_version: number }): Promise<SessionResponse> {
  return apiRequest(`/v1/sessions/${sessionId}`, { method: 'PATCH', body: input });
}

export function listSessions(params: { limit?: number; offset?: number } = {}): Promise<SessionListResponse> {
  return apiRequest('/v1/sessions', { query: params });
}

export function getSession(sessionId: string): Promise<SessionProjection> {
  return apiRequest(`/v1/sessions/${sessionId}`);
}

export function listMessages(
  sessionId: string,
  params: { after_sequence?: number; limit?: number } = {},
): Promise<MessageListResponse> {
  return apiRequest(`/v1/sessions/${sessionId}/messages`, { query: params });
}

/** Fetches the complete durable transcript, not merely the first REST page.
 * The server orders message sequences monotonically; a short page is the
 * endpoint's explicit end-of-history signal. */
export async function listAllMessages(sessionId: string): Promise<MessageListResponse> {
  const messages = await collectSequencedPages<Message>(
    async (after_sequence, limit) => (await listMessages(sessionId, { after_sequence, limit })).messages,
    { pageSize: 500 },
  );
  return { messages, count: messages.length };
}

export interface SendMessageInput {
  client_message_id?: string;
  content?: Array<{ type: 'text'; text: string }>;
  intent_hint?: 'auto' | 'analyze' | 'ask_report' | 'research_evidence' | 'request_attribution' | 'build_report';
  molecule?: { smiles?: string; batch_smiles?: string[] };
  /** Recognised through the toxocr/ service (ADR 0006) into a SMILES, then the
   * same deterministic analysis pipeline a typed SMILES goes through. A
   * deployment with no OCR service configured answers `capability_unavailable`
   * instead (submit_message.py). */
  image?: { mime_type: 'image/png' | 'image/jpeg' | 'image/webp'; data_base64: string };
  analysis_options?: {
    endpoints?: Array<'clintox' | 'herg' | 'tox21'>;
    model_selection?: Partial<Record<'clintox' | 'herg' | 'tox21', string>>;
    threshold_overrides?: Record<string, number> | null;
    include_attribution?: boolean;
    explanation_mode?: 'required' | 'on_demand' | 'none';
    explanation_targets?: Array<{ endpoint: 'herg' | 'tox21'; task?: string }>;
  };
  analysis_id?: string;
  /** #44: which of the session's subjects this message is about. The server
   * reads what that subject is; the client only names one it already holds,
   * and a run keeps the subject it was bound to even if the selection
   * changes while it is queued. */
  subject_ref?: SubjectRef;
}

export function sendMessage(sessionId: string, input: SendMessageInput): Promise<AcceptedResponse> {
  return apiRequest(`/v1/sessions/${sessionId}/messages`, { method: 'POST', body: input });
}

export type SubjectRef = Schemas['SubjectRefInput'];
export type ScreeningSummary = Schemas['ScreeningSummary'];
export type ScreeningDetail = Schemas['ScreeningDetail'];
export type ScreeningListResponse = Schemas['ScreeningList'];
export type RunResult = Schemas['RunResult'];

/** The frozen activity screenings attached to this session (#44). 404 on a
 * deployment where activity replay is off, which is not an error: that
 * deployment simply has no screenings. */
export function listScreenings(sessionId: string): Promise<ScreeningListResponse> {
  return apiRequest(`/v1/sessions/${sessionId}/screenings`);
}

export function getScreening(sessionId: string, screeningId: string): Promise<ScreeningDetail> {
  return apiRequest(`/v1/sessions/${sessionId}/screenings/${screeningId}`);
}

/** What a run ended with (#47): its publication disposition, review status and
 * outcomes. Never a candidate's text. */
export function getRunResult(sessionId: string, runId: string): Promise<RunResult> {
  return apiRequest(`/v1/sessions/${sessionId}/runs/${runId}/result`);
}

export type RunStageLineage = Schemas['RunStageLineage'];
export type LineageStage = Schemas['LineageStage'];
export type LineageReview = Schemas['LineageReview'];
export type LineageClaim = Schemas['LineageClaim'];

/** How the run's answer came to be what the researcher saw: drafts, review
 * rounds, the repair claim by claim, and what went missing. Audit material --
 * a candidate's prose appears here, never as the answer. */
export function getRunLineage(sessionId: string, runId: string): Promise<RunStageLineage> {
  return apiRequest(`/v1/sessions/${sessionId}/runs/${runId}/lineage`);
}

export type EvidencePassagesView = Schemas['EvidencePassagesView'];
export type PassageTable = Schemas['PassageTable'];

/** What a quote can be checked against: the access state, the passage at
 * `locator` with its table, or (without a locator) an outline of the text. */
export function getEvidencePassages(
  sessionId: string, evidenceId: string, locator?: string | null,
): Promise<EvidencePassagesView> {
  const query = locator ? `?${new URLSearchParams({ locator }).toString()}` : '';
  return apiRequest(`/v1/sessions/${sessionId}/evidence/${evidenceId}/passages${query}`);
}

export function getReport(sessionId: string, reportId: string): Promise<ReportArtifact> {
  return apiRequest(`/v1/sessions/${sessionId}/reports/${reportId}`);
}

/** REP-02: one figure's bytes, scoped to the report that shows it. Returns a
 * blob rather than a URL because the request needs the bearer token — an
 * `<img src>` cannot carry one, which is why figure ids had no delivery path at
 * all before this. The caller owns the object URL and must revoke it. */
export async function getReportFigure(
  sessionId: string,
  reportId: string,
  figureId: string,
): Promise<Blob> {
  return apiBlob(
    `/v1/sessions/${sessionId}/reports/${reportId}/figures/${figureId}`,
  );
}

/** One rendering's bytes, for download. */
export async function getReportRendering(
  sessionId: string,
  reportId: string,
  format: string,
): Promise<Blob> {
  return apiBlob(
    `/v1/sessions/${sessionId}/reports/${reportId}/renderings/${format}`,
  );
}

// -- quick predict (stateless, no session) --------------------------------

/** SMILES in, numbers out. Bypasses the session lifecycle: nothing is
 * persisted, so there is no history entry and no audit trail server-side. */
export function quickPredict(input: QuickPredictRequest): Promise<QuickPredictResult> {
  return apiRequest('/v1/predict', { method: 'POST', body: input });
}

export function quickPredictBatch(
  input: QuickPredictBatchRequest,
): Promise<QuickPredictBatchResult> {
  return apiRequest('/v1/predict:batch', { method: 'POST', body: input });
}

/** Explicit multi-model comparison; results stay separate, never ensembled. */
export function quickPredictCompare(input: QuickPredictCompareRequest): Promise<QuickPredictCompareResult> {
  return apiRequest('/v1/predict:compare', { method: 'POST', body: input });
}

export function quickPredictCapabilities(): Promise<PredictCapabilities> {
  return apiRequest('/v1/predict/capabilities');
}

/** The models a session can be set to run on; the workspace's, not the user's. */
export type WorkspaceModels = Schemas['WorkspaceModels'];

export function listWorkspaceModels(): Promise<WorkspaceModels> {
  return apiRequest('/v1/models');
}

/** Image → SMILES through the stateless toxocr proxy. Two-step by design:
 * the caller confirms (and may edit) the SMILES before calling quickPredict. */
export function recognizeStructure(input: {
  mime_type: 'image/png' | 'image/jpeg' | 'image/webp';
  data_base64: string;
}): Promise<RecognizedStructure> {
  return apiRequest('/v1/predict/recognize', { method: 'POST', body: input });
}

/** A substance name → every structure PubChem holds under it. Two-step by design, like
 * `recognizeStructure`: the person reads the candidates and chooses one into the SMILES
 * field. Only the name leaves the server; a structure is refused with a 400. */
export function resolveCompoundName(name: string): Promise<CompoundNameResult> {
  return apiRequest('/v1/compounds/resolve-name', { method: 'POST', body: { name } });
}

/** Atom-level attribution for one served endpoint (one tox21 assay at a time).
 * `atom_index` is into `canonical_smiles`; depict that exact string. */
export function explainPrediction(input: ExplainRequest): Promise<AtomAttribution> {
  return apiRequest('/v1/predict/explain', { method: 'POST', body: input });
}

export function getRun(sessionId: string, runId: string): Promise<RunDetail> {
  return apiRequest(`/v1/sessions/${sessionId}/runs/${runId}`);
}

export function cancelRun(sessionId: string, runId: string): Promise<CancelResponse> {
  return apiRequest(`/v1/sessions/${sessionId}/runs/${runId}:cancel`, { method: 'POST' });
}

export function getAnalysis(
  sessionId: string,
  analysisId: string,
  params: { include_raw?: boolean } = {},
): Promise<AnalysisProjection> {
  return apiRequest(`/v1/sessions/${sessionId}/analyses/${analysisId}`, { query: params });
}

export function listAttributions(sessionId: string, analysisId: string): Promise<AttributionListResponse> {
  return apiRequest(`/v1/sessions/${sessionId}/analyses/${analysisId}/attributions`);
}

export function getAnswer(sessionId: string, answerId: string): Promise<GroundedAnswer> {
  return apiRequest(`/v1/sessions/${sessionId}/answers/${answerId}`);
}

/** Figures the server drew from the observations behind an answer (an empty list
 * when its run never ran the independent-evidence check). */
export function getAnswerVisuals(sessionId: string, answerId: string): Promise<AnswerVisualsResponse> {
  return apiRequest(`/v1/sessions/${sessionId}/answers/${answerId}/visuals`);
}

/** What a stored independent-evidence check would say without some sources. A read:
 * nothing is written, and an empty list is the stored check as it stands. */
export function exploreWithoutSources(
  sessionId: string, observationId: string, exclude: string[],
): Promise<StandingScenario> {
  return apiRequest(`/v1/sessions/${sessionId}/observations/${observationId}/what-if`, {
    method: 'POST', body: { exclude },
  });
}

/** Ask for a figure beside an answer. The spec names what to show; the server draws it from what
 * the answer rests on, or refuses with a reason. */
export function createAnswerFigure(
  sessionId: string, answerId: string, input: { kind: string; spec: Record<string, string>; replace_figure_id?: string },
): Promise<FigureCreated> {
  return apiRequest(`/v1/sessions/${sessionId}/answers/${answerId}/figures`, { method: 'POST', body: input });
}

/** Take a figure back (or a request to hide one). Marked removed on the server, never deleted. */
export function deleteAnswerFigure(sessionId: string, answerId: string, figureId: string): Promise<void> {
  return apiRequest(`/v1/sessions/${sessionId}/answers/${answerId}/figures/${figureId}`, { method: 'DELETE' });
}

/** Ask which notices (retraction, correction, concern) name a cited record's DOI. A retraction takes the
 * record out of use for new answers; the claims that cite it are listed, never rewritten. */
export function checkSourceStatus(sessionId: string, evidenceId: string): Promise<SourceStatusResult> {
  return apiRequest(`/v1/sessions/${sessionId}/evidence/${evidenceId}/status-check`, { method: 'POST' });
}

/** Two passages of one record side by side with the numbers each states ("abstract" or a locator).
 * It marks which numbers are only in one and decides nothing about which is right. */
export function comparePassages(sessionId: string, evidenceId: string, a: string, b: string): Promise<PassageComparison> {
  return apiRequest(`/v1/sessions/${sessionId}/evidence/${evidenceId}/compare`, { query: { a, b } });
}

/** The figures the packs hold for a source (found by pmid or doi), each with how it may be shown. */
export function listKnowledgeAssets(query: { pmid?: string; doi?: string; source_ref?: string }): Promise<KnowledgeAssetList> {
  return apiRequest('/v1/knowledge/assets', { query });
}

/** A figure's own bytes: only for an asset the rights let the product show. */
export function getKnowledgeAssetFile(assetRef: string): Promise<Blob> {
  return apiBlob(`/v1/knowledge/assets/${assetRef}/file`);
}

export function getObservation(sessionId: string, observationId: string): Promise<ObservationResponse> {
  return apiRequest(`/v1/sessions/${sessionId}/observations/${observationId}`);
}

export function listEvidence(
  sessionId: string,
  params: { status?: string; limit?: number; offset?: number } = {},
): Promise<EvidenceListResponse> {
  return apiRequest(`/v1/sessions/${sessionId}/evidence`, { query: params });
}

export async function listAllEvidence(
  sessionId: string,
  params: { status?: string } = {},
): Promise<EvidenceRecordView[]> {
  const evidence: EvidenceRecordView[] = [];
  const limit = 200;
  let offset = 0;
  while (true) {
    const page = await listEvidence(sessionId, { ...params, limit, offset });
    evidence.push(...page.evidence);
    if (page.evidence.length < limit) return evidence;
    offset += page.evidence.length;
  }
}

export function getEvidence(sessionId: string, evidenceId: string): Promise<EvidenceRecordView> {
  return apiRequest(`/v1/sessions/${sessionId}/evidence/${evidenceId}`);
}

export function listEventsOnce(
  sessionId: string,
  params: { after_sequence?: number; limit?: number; run_id?: string } = {},
): Promise<EventListResponse> {
  return apiRequest(`/v1/sessions/${sessionId}/events:list`, { query: params });
}

/** Replays outbox rows through the immutable cursor returned by GET session.
 * Events committed after that snapshot are intentionally not included: the
 * event bus was opened from the same cursor and owns those live updates. */
export function listEventsThroughSnapshot(
  sessionId: string,
  latestSequence: number,
): Promise<ToxAgentEvent[]> {
  return collectSequencedPages<ToxAgentEvent>(
    async (after_sequence, limit) => (await listEventsOnce(sessionId, { after_sequence, limit })).events,
    { pageSize: 500, throughSequence: latestSequence },
  );
}

/** Validation history is a durable outbox projection too. Keep following its
 * per-run cursor instead of silently dropping candidate rejections after the
 * endpoint's 500-row cap. */
export function listAllEventsForRun(sessionId: string, runId: string): Promise<ToxAgentEvent[]> {
  return collectSequencedPages<ToxAgentEvent>(
    async (after_sequence, limit) => (
      await listEventsOnce(sessionId, { after_sequence, limit, run_id: runId })
    ).events,
    { pageSize: 500 },
  );
}

/** One capability's state, as `application/capabilities.py` reports it.
 *
 * `configured` is what the deployment's wiring declared; `available` is what
 * a request would actually meet. They are separate because they disagreed
 * (I01/I05): a stack advertised a runtime kind it never constructed. Read
 * `available` for anything that gates UI, and show `reason` when it is false
 * — it is written for the reader and carries no secrets.
 */
export type Capability = Schemas['Capability'];

export type HealthReady = Schemas['HealthReady'];

export function getHealthReady(): Promise<HealthReady> {
  return apiRequest('/health/ready');
}

// --- scientific cases (ADR 0012) ---------------------------------------------

export function listScientificCases(sessionId: string): Promise<ScientificCaseListResponse> {
  return apiRequest(`/v1/sessions/${sessionId}/cases`);
}

export function getScientificCase(sessionId: string, caseId: string): Promise<ScientificCase> {
  return apiRequest(`/v1/sessions/${sessionId}/cases/${caseId}`);
}

export type CaseRunChanges = Schemas['CaseRunChanges'];
export type CaseSectionChanges = Schemas['CaseSectionChanges'];

/** What one turn changed in the case and what it kept, from the case's own log. */
export function getCaseRunChanges(
  sessionId: string, caseId: string, runId: string,
): Promise<CaseRunChanges> {
  return apiRequest(`/v1/sessions/${sessionId}/cases/${caseId}/runs/${runId}/changes`);
}

/** The dossier one decision-support run compiled over its case. */
export function getRunDossier(sessionId: string, runId: string): Promise<DecisionDossier> {
  return apiRequest(`/v1/sessions/${sessionId}/runs/${runId}/dossier`);
}

/** The case's history: who changed what, in which run (oldest first). */
export function getScientificCaseEvents(
  sessionId: string, caseId: string,
): Promise<ScientificCaseEventsResponse> {
  return apiRequest(`/v1/sessions/${sessionId}/cases/${caseId}/events`);
}

/** What the case may reach. With external search off, the agent's literature
 * search is refused for every later turn of the case. */
export function setScientificCaseScope(
  sessionId: string, caseId: string, input: SetCaseScopeInput,
): Promise<ScientificCase> {
  return apiRequest(`/v1/sessions/${sessionId}/cases/${caseId}/scope`, { method: 'POST', body: input });
}

/** Researcher-supplied context (an in-house result, an exposure). The next
 * turn sees it in the case; it is never presented as a model fact. */
export function addScientificCaseContext(
  sessionId: string, caseId: string, input: AddCaseContextInput,
): Promise<ScientificCase> {
  return apiRequest(`/v1/sessions/${sessionId}/cases/${caseId}/context`, { method: 'POST', body: input });
}
