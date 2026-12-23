import { useCallback, useEffect, useRef, useState } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import {
  getSessionSettings,
  listWorkspaceModels,
  updateSessionSettings,
} from '../../../shared/api/endpoints';
import { choiceForSession, providerDisplayName } from '../../../shared/lib/modelChoice';
import { getLastModelChoice, setLastModelChoice } from '../../../shared/lib/preferences';

export interface SessionModel {
  /** What the next run uses; `null` when this deployment has no agent. */
  value: string | null;
  models: string[];
  providerName: string | null;
  loading: boolean;
  choose: (modelId: string) => Promise<void>;
  /** Awaited by the send path, so a pick is saved before the run reads it. */
  settled: () => Promise<void>;
}

/**
 * The session's model, one of the workspace's.
 *
 * The server reads the pick from session settings when a run is created, so a
 * pick is written before the next send; `settled` lets the send path wait for
 * that. A failed write never blocks a send: the run then uses the default.
 */
export function useSessionModel(sessionId: string): SessionModel {
  const queryClient = useQueryClient();
  const pending = useRef<Promise<void>>(Promise.resolve());
  const [picked, setPicked] = useState<string | null>(null);

  const modelsQuery = useQuery({
    queryKey: ['workspace-models'],
    queryFn: () => listWorkspaceModels(),
    staleTime: 5 * 60_000,
  });
  const settingsQuery = useQuery({
    queryKey: ['session-settings', sessionId],
    queryFn: () => getSessionSettings(sessionId),
  });

  const save = useCallback(
    (modelId: string | null) => {
      const saved = settingsQuery.data;
      pending.current = (async () => {
        try {
          const updated = await updateSessionSettings(sessionId, {
            predictor_bindings: saved?.predictor_bindings ?? {},
            ai_model_id: modelId,
          });
          queryClient.setQueryData(['session-settings', sessionId], updated);
        } catch {
          // best effort — see above
        }
      })();
      return pending.current;
    },
    [queryClient, sessionId, settingsQuery.data],
  );

  const initialised = useRef<string | null>(null);
  useEffect(() => {
    if (initialised.current === sessionId || !settingsQuery.data || !modelsQuery.data?.available) return;
    initialised.current = sessionId;
    const saved = settingsQuery.data.ai_model_id ?? null;
    const wanted = choiceForSession({
      saved,
      lastChoice: getLastModelChoice(),
      models: modelsQuery.data.models,
    });
    setPicked(wanted);
    if (wanted !== saved) void save(wanted);
  }, [sessionId, settingsQuery.data, modelsQuery.data, save]);

  const choose = useCallback(
    (modelId: string) => {
      setPicked(modelId);
      setLastModelChoice(modelId);
      return save(modelId);
    },
    [save],
  );

  const workspace = modelsQuery.data;
  return {
    value: workspace?.available ? (picked ?? workspace.default_model_id) : null,
    models: workspace?.models ?? [],
    providerName: providerDisplayName(workspace?.provider_id ?? null),
    loading: modelsQuery.isLoading || settingsQuery.isLoading,
    choose,
    settled: useCallback(() => pending.current, []),
  };
}
