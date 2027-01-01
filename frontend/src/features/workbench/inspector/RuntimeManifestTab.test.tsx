import { render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import type { RunDetail } from '../../../shared/api/types';
import { RuntimeManifestTab } from './RuntimeManifestTab';

function run(overrides: Partial<RunDetail> = {}): RunDetail {
  return {
    run_id: 'run_1',
    status: 'completed',
    lane: 'agentic',
    intent: 'report_qa',
    trigger_message_id: 'msg_1',
    runtime_binding_id: 'bind_1',
    recovery_of_run_id: null,
    failure_code: null,
    potentially_billed: false,
    deadline_at: '2026-09-06T00:00:00Z',
    created_at: '2026-09-06T00:00:00Z',
    started_at: '2026-09-06T00:00:00Z',
    ended_at: '2026-09-06T00:00:01Z',
    runtime: {
      runtime_binding_id: 'bind_1',
      runtime_kind: 'in_process',
      runtime_version: 'pydantic-ai-2.83.0',
      provider_id: 'provider_1',
      model_id: 'model_1',
      auth_mode: 'api_key',
      profile_hash: 'profile',
      tool_schema_hash: 'tools',
      system_prompt_hash: 'prompt',
    },
    usage: { status: 'unknown', events: [] },
    tool_calls: [],
    ...overrides,
  };
}

describe('RuntimeManifestTab', () => {
  it('shows unknown usage as unknown rather than a zero cost', () => {
    render(<RuntimeManifestTab run={run()} />);

    expect(screen.getByText(/unknown.*not zero cost/i)).toBeInTheDocument();
    expect(screen.queryByText(/always false/i)).toBeNull();
  });

  it('keeps reported zero distinct from missing usage and warns about uncertain billing', () => {
    render(<RuntimeManifestTab run={run({
      potentially_billed: true,
      usage: {
        status: 'reported',
        events: [{
          usage_event_id: 'usage_1',
          runtime_binding_id: 'bind_1',
          provider_id: 'provider_1',
          model_id: 'model_1',
          reported_at: '2026-09-06T00:00:00Z',
          tokens: { input: 0, output: 0, reasoning: null, cache_read: null, cache_write: null, total: 0 },
          cost: { amount: '0', currency: 'USD' },
        }],
      },
    })} />);

    expect(screen.getByText(/may have received this turn/i)).toBeInTheDocument();
    expect(screen.getByText('0 USD')).toBeInTheDocument();
    expect(screen.getAllByText('0').length).toBeGreaterThanOrEqual(3);
  });

  it('shows the immutable predictor and AI configuration snapshot', () => {
    render(<RuntimeManifestTab run={run({
      configuration_snapshot: {
        ai_model_id: 'vendor/model-1',
        predictor_bindings: { herg: 'herg-tox21-chemberta-v1' },
        created_at: '2026-09-06T00:00:00Z',
      },
    })} />);

    expect(screen.getByText('Configuration pinned at run time')).toBeInTheDocument();
    expect(screen.getByText('herg-tox21-chemberta-v1')).toBeInTheDocument();
    expect(screen.getByText('vendor/model-1')).toBeInTheDocument();
    expect(screen.getByText(/later changes to the session configuration do not affect/i)).toBeInTheDocument();
  });
});
