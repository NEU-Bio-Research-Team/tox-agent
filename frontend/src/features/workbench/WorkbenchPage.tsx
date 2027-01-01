import { lazy, Suspense, useEffect, useState } from 'react';
import { useNavigate, useParams } from 'react-router';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { toast } from 'sonner';
import { ArrowDown, FileDown, PanelRight } from 'lucide-react';
import { WorkspaceLayout } from '../../app/shell/WorkspaceLayout';
import { WorkspaceHeader } from '../../app/shell/WorkspaceHeader';
import { Button } from '../../shared/ui/button';
import { Sheet, SheetContent, SheetHeader, SheetTitle, SheetDescription } from '../../shared/ui/sheet';
import { ResizableHandle, ResizablePanel, ResizablePanelGroup } from '../../shared/ui/resizable';
import { MessageComposer, type AnalysisContext, type SmilesPrefill, type TextPrefill } from '../composer/MessageComposer';
import { EmptyStateHero } from '../composer/EmptyStateHero';
import { Transcript } from './transcript/Transcript';
import { SubjectPanel } from './subject/SubjectPanel';
import type { SubjectOption } from './subject/SubjectSelector';
import {
  getHealthReady,
  getSession,
  listAllMessages,
  listEventsThroughSnapshot,
  renameSession,
  sendMessage,
} from '../../shared/api/endpoints';
import { errorMessage } from '../../shared/lib/labels';
import { ApiError } from '../../shared/api/types';
import { useSessionEvents } from './hooks/useSessionEvents';
import { useArtifactSelectionFromUrl, artifactPath } from './hooks/useArtifactSelection';
import { useBreakpoint } from '../../shared/hooks/useBreakpoint';
import { useStickToBottom } from './hooks/useStickToBottom';
import { useSessionModel } from './hooks/useSessionModel';
import { ModelPicker } from '../composer/ModelPicker';
import { getLayoutPreferences, setLayoutPreferences, clampArtifactsWidth } from '../../shared/lib/preferences';
import {
  addPendingSend,
  confirmPendingSends,
  pendingSendFromInput,
  type PendingUserSend,
} from './store/pendingSends';
import type { SessionProjection } from '../../shared/api/types';
import type { SendMessageInput } from '../../shared/api/endpoints';

// Artifact viewers pull charts, inspectors, and analysis renderers. Keeping
// them behind the user-opened right panel preserves the transcript's first
// paint and keeps their route state in the same Workbench component.
const ArtifactsPanel = lazy(async () => {
  const module = await import('./artifacts/ArtifactsPanel');
  return { default: module.ArtifactsPanel };
});

export function WorkbenchPage() {
  // The route is always "/s/:sessionId" or one of its artifact sub-routes
  // (see router.tsx) — all five map to this same component reference, so
  // switching between them never remounts anything below WorkspaceLayout.
  const { sessionId = '' } = useParams<{ sessionId: string }>();

  const bootstrap = useQuery({
    queryKey: ['session', sessionId],
    queryFn: () => getSession(sessionId),
  });

  return (
    <WorkspaceLayout>
      {bootstrap.isLoading && (
        <div className="flex h-full items-center justify-center text-sm text-ink-secondary">
          Loading the session…
        </div>
      )}
      {bootstrap.isError && (
        <div className="flex h-full items-center justify-center text-sm text-danger">
          {bootstrap.error instanceof ApiError
            ? errorMessage(bootstrap.error.code, bootstrap.error.message)
            : 'Could not load the session.'}
        </div>
      )}
      {bootstrap.data && <WorkbenchView key={sessionId} sessionId={sessionId} initial={bootstrap.data} />}
    </WorkspaceLayout>
  );
}

function WorkbenchView({ sessionId, initial }: { sessionId: string; initial: SessionProjection }) {
  const queryClient = useQueryClient();
  const navigate = useNavigate();
  const breakpoint = useBreakpoint();
  const selection = useArtifactSelectionFromUrl();

  // Undefined until first bumped — MessageComposer's effects fire on
  // "!== undefined", so starting these at a real number (e.g. 0) would fire
  // every one of them on the very first mount.
  const [focusSmilesSignal, setFocusSmilesSignal] = useState<number>();
  const [smilesPrefill, setSmilesPrefill] = useState<SmilesPrefill>();
  const [textPrefill, setTextPrefill] = useState<TextPrefill>();
  const [analysisContext, setAnalysisContext] = useState<AnalysisContext | null>(null);
  // Which of the session's subjects the next message is about. Never set
  // automatically: with two subjects the server asks rather than guesses.
  const [subject, setSubject] = useState<SubjectOption>();
  // Section 8.2.1's UI state: none of this is a durable preference (7.6) —
  // it resets whenever the session itself changes (WorkbenchView remounts
  // via `key={sessionId}` above), which is exactly right: an artifact from
  // session A must never bleed into session B's panel.
  const [manuallyClosed, setManuallyClosed] = useState(false);
  const [emptyPanelOpen, setEmptyPanelOpen] = useState(false);
  const [seenArtifactSequence, setSeenArtifactSequence] = useState(0);
  const [artifactsWidthPct, setArtifactsWidthPct] = useState(() => getLayoutPreferences().artifactsWidthPct);

  const sessionQuery = useQuery({
    queryKey: ['session', sessionId],
    queryFn: () => getSession(sessionId),
    initialData: initial,
  });
  const session = sessionQuery.data ?? initial;
  const ai = useSessionModel(sessionId);

  const messagesQuery = useQuery({
    queryKey: ['messages', sessionId],
    queryFn: () => listAllMessages(sessionId),
  });
  const historyEventsQuery = useQuery({
    // `initial` is the GET session snapshot used to seed SSE. Keeping this
    // key fixed for the mount gives the history a finite boundary even when a
    // busy session receives more events while its older pages are loading.
    queryKey: ['session-event-history', sessionId, initial.latest_event_sequence],
    queryFn: () => listEventsThroughSnapshot(sessionId, initial.latest_event_sequence),
    staleTime: Infinity,
  });

  // A deployment fact (is TOXAGENT_OCR_URL configured?), not a per-session
  // one — long staleTime so this doesn't re-poll on every session switch.
  const capabilitiesQuery = useQuery({
    queryKey: ['health-ready'],
    queryFn: () => getHealthReady(),
    staleTime: 5 * 60_000,
  });
  // `.available`, not the capability object: routes.py now reports
  // configured/available/reason per capability, and reading the object as a
  // boolean would make every capability look present.
  const structureRecognitionAvailable =
    capabilitiesQuery.data?.capabilities?.structure_recognition?.available ?? false;

  const { status, liveToolCalls, liveActivities, recoveryBanners, analysisIdByRun, latestArtifact, liveReportProgress, liveTrace } = useSessionEvents(
    sessionId,
    initial.latest_event_sequence,
    historyEventsQuery.data,
  );
  const [pendingSends, setPendingSends] = useState<PendingUserSend[]>([]);

  // A successful POST only means the client received a response. The pending
  // bubble disappears when the durable transcript itself contains the same
  // idempotency key, including the response-lost/retry case.
  useEffect(() => {
    if (!messagesQuery.data) return;
    setPendingSends((current) => confirmPendingSends(current, messagesQuery.data!.messages));
  }, [messagesQuery.data]);

  const hasUnseenArtifact = latestArtifact !== null && latestArtifact.sequence > seenArtifactSequence;

  // Section 8.2.1: the first artifact created in the current interaction may
  // auto-open once on desktop — but only while the user hasn't already
  // looked at something (selection === null) and hasn't explicitly closed
  // the panel. Anything after that just raises the badge above instead of
  // yanking the view away from whatever they're reading.
  useEffect(() => {
    if (!latestArtifact || latestArtifact.sequence <= seenArtifactSequence) return;
    if (breakpoint === 'desktop' && !manuallyClosed && selection === null) {
      navigate(artifactPath(sessionId, latestArtifact), { replace: true });
      setSeenArtifactSequence(latestArtifact.sequence);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps -- fires only on latestArtifact identity change
  }, [latestArtifact]);

  // Navigating to any artifact (via a chat link, the picker, or the effect
  // above) counts as "seen" — clears the badge and un-sticks manualClose
  // so a fresh badge can auto-open again next time.
  useEffect(() => {
    if (selection) {
      setManuallyClosed(false);
      setEmptyPanelOpen(false);
      if (latestArtifact) setSeenArtifactSequence((prev) => Math.max(prev, latestArtifact.sequence));
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selection?.kind, selection?.entityId]);

  const sendMutation = useMutation({
    mutationFn: (input: SendMessageInput) => sendMessage(sessionId, input),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ['session', sessionId] });
      void queryClient.invalidateQueries({ queryKey: ['messages', sessionId] });
    },
    onError: (error) => {
      const message = error instanceof ApiError ? errorMessage(error.code, error.message) : 'Send failed.';
      toast.error(message);
    },
  });

  const renameMutation = useMutation({
    mutationFn: (title: string) => renameSession(sessionId, { title, expected_version: session.version }),
    onSuccess: (updated) => {
      queryClient.setQueryData(['session', sessionId], (current: SessionProjection | undefined) => current ? { ...current, title: updated.title, version: updated.version } : current);
      void queryClient.invalidateQueries({ queryKey: ['sessions'] });
    },
  });

  const runs = [...session.recent_runs];
  if (session.active_run && !runs.some((r) => r.run_id === session.active_run!.run_id)) {
    runs.push(session.active_run);
  }
  // A partially reconstructed session projection may omit active_run while
  // the event stream reconnects. Only an actual run object may lock the
  // composer; treating undefined as busy left an otherwise healthy session
  // unable to send its first message.
  const activeRunBusy = Boolean(session.active_run);

  const handleClarificationAction = (action: string) => {
    if (action === 'submit_smiles') setFocusSmilesSignal((n) => (n ?? 0) + 1);
  };

  const handleUseRecognizedSmiles = (smiles: string) => {
    setSmilesPrefill((current) => ({ smiles, signal: (current?.signal ?? 0) + 1 }));
  };

  const panelVisible = selection !== null || emptyPanelOpen;

  const closeArtifacts = () => {
    setManuallyClosed(true);
    setEmptyPanelOpen(false);
    if (selection) navigate(`/s/${sessionId}`);
  };

  const toggleArtifacts = () => {
    if (panelVisible) {
      closeArtifacts();
    } else {
      setManuallyClosed(false);
      setEmptyPanelOpen(true);
      if (latestArtifact) setSeenArtifactSequence(latestArtifact.sequence);
    }
  };

  const handleAskAboutAnalysis = (analysisId: string) => {
    const label =
      session.active_analysis?.analysis_id === analysisId
        ? session.active_analysis.canonical_smiles
        : `${analysisId.slice(0, 12)}…`;
    setAnalysisContext({ analysisId, label });
  };

  const { containerRef: transcriptRef, showJump, jumpToBottom } = useStickToBottom(
    (messagesQuery.data?.messages.length ?? 0) + pendingSends.length,
  );

  const artifactsButton = (
    <Button variant="outline" size="sm" className="relative gap-1.5" onClick={toggleArtifacts} aria-expanded={panelVisible} aria-controls="artifacts-panel">
      <PanelRight className="h-4 w-4" />
      Results
      {hasUnseenArtifact && (
        <span
          className="absolute -right-0.5 -top-0.5 h-2 w-2 rounded-full"
          style={{ backgroundColor: 'var(--brand)' }}
          aria-label="New results"
        />
      )}
    </Button>
  );

  // The whole session as a printable document in its own tab; that page opens the print dialog.
  const exportButton = (
    <Button
      variant="outline"
      size="sm"
      className="gap-1.5"
      aria-label="Export the whole session to PDF"
      title="Export the whole session to PDF"
      onClick={() => window.open(`/s/${session.session_id}/print?autoprint=1`, '_blank', 'noopener')}
    >
      <FileDown className="h-4 w-4" />
      <span className="hidden sm:inline">Export PDF</span>
    </Button>
  );

  const chatColumn = (
    <div className="flex h-full min-w-0 flex-col">
      <WorkspaceHeader
        title={session.title ?? 'New session'}
        sessionId={session.session_id}
        status={status}
        actions={<>{exportButton}{artifactsButton}</>}
        onRename={async (title) => { await renameMutation.mutateAsync(title); }}
      />
      {/* UI-01: `min-h-0` is what lets `flex-1` actually shrink inside a
          `flex-col` — without it the scroller grows to fit its content and
          pushes the composer off-screen. The old `pb-48` was a guess at the
          composer's height, and the composer's height depends on the viewport,
          the draft's line count, attachments and the context chip, so the guess
          was wrong in exactly the cases that mattered. */}
      <div ref={transcriptRef} className="min-h-0 flex-1 overflow-y-auto px-4 pb-4 pt-4 md:px-6">
        <div className="mx-auto max-w-[760px]">
          {messagesQuery.isLoading && (
            <p className="text-sm text-ink-secondary">
              Loading the conversation…
            </p>
          )}
          {messagesQuery.isError && (
            <p className="text-sm text-danger">
              Could not load the conversation history.
            </p>
          )}
          {messagesQuery.data && messagesQuery.data.messages.length === 0 && pendingSends.length === 0 && (
            <EmptyStateHero
              onPickExample={(text) => setTextPrefill((current) => ({ text, signal: (current?.signal ?? 0) + 1 }))}
            />
          )}
          {messagesQuery.data && (messagesQuery.data.messages.length > 0 || pendingSends.length > 0) && (
            <Transcript
              sessionId={sessionId}
              messages={messagesQuery.data.messages}
              pendingSends={pendingSends}
              runs={runs}
              liveToolCalls={liveToolCalls}
              liveActivities={liveActivities}
              recoveryBanners={recoveryBanners}
              analysisIdByRun={analysisIdByRun}
              activeAnalysisId={session.active_analysis?.analysis_id ?? null}
              liveReportProgress={liveReportProgress}
              liveTrace={liveTrace}
              onClarificationAction={handleClarificationAction}
              onUseRecognizedSmiles={handleUseRecognizedSmiles}
            />
          )}
        </div>
      </div>
      {/* The composer region now occupies real layout height, so "just above
          the composer" is the bottom of this wrapper rather than a hardcoded
          offset from the column's bottom edge. */}
      <div className="relative shrink-0">
        {showJump && (
          <div className="pointer-events-none absolute inset-x-0 -top-11 flex justify-center">
            <Button size="sm" className="pointer-events-auto gap-1.5 shadow-md" onClick={jumpToBottom}>
              <ArrowDown className="h-3.5 w-3.5" />
              New message
            </Button>
          </div>
        )}
        <div
          className="border-t px-4 pb-3 pt-3 md:px-6"
          style={{
            backgroundColor: 'var(--canvas)',
            borderColor: 'var(--line)',
            // Mobile browsers reserve space below the viewport for the home
            // indicator; without this the send button sits under it.
            paddingBottom: 'calc(0.75rem + env(safe-area-inset-bottom, 0px))',
          }}
        >
          <div className="mx-auto max-w-[820px] space-y-2">
            {/* #44/AG-UI: choose the subject before asking, and read its facts
                straight away. The choice travels with the message; a run already in progress keeps its old subject. */}
            <SubjectPanel
              sessionId={sessionId}
              activeAnalysis={session.active_analysis ?? null}
              selected={subject}
              onSelect={setSubject}
              runPending={activeRunBusy}
            />
            <MessageComposer
              sessionId={sessionId}
              hasActiveAnalysis={Boolean(session.active_analysis)}
              disabled={sendMutation.isPending || activeRunBusy}
              focusSmilesSignal={focusSmilesSignal}
              smilesPrefill={smilesPrefill}
              textPrefill={textPrefill}
              structureRecognitionAvailable={structureRecognitionAvailable}
              analysisContext={analysisContext}
              onClearAnalysisContext={() => setAnalysisContext(null)}
              modelPicker={
                <ModelPicker
                  models={ai.models}
                  value={ai.value}
                  providerName={ai.providerName}
                  loading={ai.loading}
                  disabled={activeRunBusy}
                  onChoose={(modelId) => void ai.choose(modelId)}
                />
              }
              onSend={async (input) => {
                // The subject is named on the message, never read from the
                // selection when the run starts (#44).
                const withSubject = subject ? { ...input, subject_ref: subject.ref } : input;
                setPendingSends((current) => addPendingSend(current, pendingSendFromInput(input)));
                try {
                  await ai.settled();
                  await sendMutation.mutateAsync(withSubject);
                  setAnalysisContext(null);
                  return true;
                } catch {
                  // The mutation's own onError already surfaced a toast; the
                  // composer just needs to know not to clear the draft.
                  return false;
                }
              }}
            />
          </div>
        </div>
      </div>
    </div>
  );

  const artifactsContent = panelVisible ? (
    <Suspense
      fallback={
        <div className="flex h-full items-center justify-center text-sm text-ink-secondary">
          Loading artifacts…
        </div>
      }
    >
      <ArtifactsPanel
        sessionId={sessionId}
        session={session}
        selection={selection}
        onClose={closeArtifacts}
        onAskAboutAnalysis={handleAskAboutAnalysis}
      />
    </Suspense>
  ) : null;

  if (breakpoint === 'desktop') {
    return (
      <ResizablePanelGroup direction="horizontal" className="h-full">
        <ResizablePanel id="chat-panel" order={1} minSize={35} defaultSize={panelVisible ? 100 - artifactsWidthPct : 100}>
          {chatColumn}
        </ResizablePanel>
        {panelVisible && (
          <>
            <ResizableHandle withHandle />
            <ResizablePanel
              id="artifacts-panel"
              order={2}
              minSize={18}
              maxSize={40}
              defaultSize={artifactsWidthPct}
              onResize={(size) => {
                const clamped = clampArtifactsWidth(size);
                setArtifactsWidthPct(clamped);
                setLayoutPreferences({ artifactsWidthPct: clamped });
              }}
            >
              {artifactsContent}
            </ResizablePanel>
          </>
        )}
      </ResizablePanelGroup>
    );
  }

  return (
    <>
      {chatColumn}
      <Sheet open={panelVisible} onOpenChange={(open) => !open && closeArtifacts()}>
        <SheetContent
          side="right"
          className={
            breakpoint === 'tablet'
              ? 'w-full gap-0 p-0 [&>button]:hidden sm:max-w-[480px]'
              : 'w-full gap-0 p-0 [&>button]:hidden'
          }
        >
          <SheetHeader className="sr-only">
            <SheetTitle>Results panel</SheetTitle>
            <SheetDescription>Analysis results, reference sources and how the answer was checked.</SheetDescription>
          </SheetHeader>
          {artifactsContent}
        </SheetContent>
      </Sheet>
    </>
  );
}
