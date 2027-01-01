import { useSearchParams } from 'react-router';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { toast } from 'sonner';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '../../../shared/ui/tabs';
import { Button } from '../../../shared/ui/button';
import { cancelRun, getRun } from '../../../shared/api/endpoints';
import { RUN_STATUS_LABEL } from '../../../shared/lib/labels';
import { scrollToRun } from '../lib/scrollToRun';
import { RunTimelineTab } from './RunTimelineTab';
import { RuntimeManifestTab } from './RuntimeManifestTab';
import { ValidationTab } from './ValidationTab';
import { RawJsonTab } from './RawJsonTab';
import { StageLineage } from '../artifacts/StageLineage';

const TAB_VALUES = ['timeline', 'release', 'runtime', 'validation', 'raw'] as const;
type TabValue = (typeof TAB_VALUES)[number];

function isTabValue(value: string | null): value is TabValue {
  return value !== null && (TAB_VALUES as readonly string[]).includes(value);
}

/**
 * Run viewer content, extracted from the former `RunInspectorDrawer` Sheet.
 * Plan section 8.5: on desktop this now lives inline in `ArtifactsPanel`
 * (no drawer covering chat); on tablet/mobile the panel itself becomes a
 * Sheet, so this component never wraps its own overlay.
 */
export function RunInspectorContent({ sessionId, runId }: { sessionId: string; runId: string }) {
  const queryClient = useQueryClient();
  const [searchParams, setSearchParams] = useSearchParams();
  const requestedTab = searchParams.get('tab');
  const activeTab: TabValue = isTabValue(requestedTab) ? requestedTab : 'timeline';

  const query = useQuery({
    queryKey: ['run', sessionId, runId],
    queryFn: () => getRun(sessionId, runId),
  });

  const cancelMutation = useMutation({
    mutationFn: () => cancelRun(sessionId, runId),
    onSuccess: (result) => {
      void queryClient.invalidateQueries({ queryKey: ['run', sessionId, runId] });
      void queryClient.invalidateQueries({ queryKey: ['session', sessionId] });
      toast.info(
        result.runtime_cancel_supported
          ? 'A run cancel was requested.'
          : 'A stop was requested; the runtime does not support cancelling mid-turn, so the process will be terminated.',
      );
    },
  });

  const run = query.data;
  const cancelRequested = cancelMutation.data?.requested === true;
  const canCancel = !cancelRequested && run && (run.status === 'queued' || run.status === 'running' || run.status === 'validating');

  return (
    <div className="space-y-4">
      <div>
        <p className="break-all font-mono text-sm text-ink">
          {runId}
        </p>
        <p className="text-xs text-ink-tertiary" role="status" aria-live="polite" aria-atomic="true">
          {run ? `${RUN_STATUS_LABEL[run.status]} · ${run.lane} · ${run.intent}` : 'Loading…'}
        </p>
        <button
          type="button"
          onClick={() => scrollToRun(runId)}
          className="mt-1 text-xs font-medium underline"
          style={{ color: 'var(--link)' }}
        >
          about the chat turn that produced the result
        </button>
      </div>

      {canCancel && (
        <Button variant="outline" size="sm" disabled={cancelMutation.isPending} onClick={() => cancelMutation.mutate()}>
          Cancel run
        </Button>
      )}
      {cancelRequested && run && run.status !== 'cancelled' && (
        <p className="rounded-lg border p-2 text-xs border-warning text-ink-secondary">
          The cancel request was sent; the status will change to "cancelled" once the control plane confirms. Do not treat the run as cancelled yet.
        </p>
      )}

      {query.isLoading && <p className="text-sm text-ink-secondary">Loading…</p>}
      {query.isError && <p className="text-sm text-danger">Could not load this run.</p>}

      {run && (
        <Tabs
          value={activeTab}
          onValueChange={(value) => {
            const next = new URLSearchParams(searchParams);
            next.set('tab', value);
            setSearchParams(next, { replace: true });
          }}
        >
          {/* The artifacts panel is often narrower than the five tab labels
              combined, so the list wraps onto a second row instead of
              clipping "Raw JSON" off the edge. */}
          <TabsList className="h-auto flex-wrap justify-start">
            <TabsTrigger value="timeline" className="h-8">Timeline</TabsTrigger>
            <TabsTrigger value="release" className="h-8">Release</TabsTrigger>
            <TabsTrigger value="runtime" className="h-8">Runtime</TabsTrigger>
            <TabsTrigger value="validation" className="h-8">Validation</TabsTrigger>
            <TabsTrigger value="raw" className="h-8">Raw JSON</TabsTrigger>
          </TabsList>
          <TabsContent value="timeline" className="pt-4">
            <RunTimelineTab run={run} />
          </TabsContent>
          <TabsContent value="release" className="pt-4">
            {/* A withheld run has no answer to audit; its stages are here. */}
            <StageLineage sessionId={sessionId} runId={run.run_id} />
          </TabsContent>
          <TabsContent value="runtime" className="pt-4">
            <RuntimeManifestTab run={run} />
          </TabsContent>
          <TabsContent value="validation" className="pt-4">
            <ValidationTab sessionId={sessionId} runId={run.run_id} />
          </TabsContent>
          <TabsContent value="raw" className="pt-4">
            <RawJsonTab run={run} />
          </TabsContent>
        </Tabs>
      )}
    </div>
  );
}
