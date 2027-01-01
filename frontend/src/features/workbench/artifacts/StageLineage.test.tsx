import { cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import { afterEach, describe, expect, it } from 'vitest';
import type { RunStageLineage } from '../../../shared/api/endpoints';
import { LineageBody } from './StageLineage';

const BASE: RunStageLineage = {
  schema_version: 'stage-lineage-v1', run_id: 'run_1', recorded: true, release_policy: 'strict-reviewed-v1',
  disposition: 'publish', review_status: 'repaired_and_passed', execution_outcome: 'completed',
  public_answer_id: 'ans_2', candidate_answer_id: 'ans_2',
  stages: [
    { index: 0, phase: 'initial', generation: 1, outcome: 'rejected', answer_id: null, hard_valid: false, is_public: false,
      violation_codes: ['claim_citation_missing'], claim_count: 2, limitation_codes: [], answer_markdown: 'raw draft text', created_at: null },
    { index: 1, phase: 'hard_correction', generation: 2, outcome: 'accepted', answer_id: 'ans_1', hard_valid: true, is_public: false,
      violation_codes: [], claim_count: 2, limitation_codes: ['evidence_scope_limited'], answer_markdown: 'This exact compound blocks hERG.', created_at: null },
    { index: 2, phase: 'semantic_repair', generation: 3, outcome: 'accepted', answer_id: 'ans_2', hard_valid: true, is_public: true,
      violation_codes: [], claim_count: 1, limitation_codes: [], answer_markdown: 'A study reports blockade in a series.', created_at: null },
  ],
  reviews: [
    { round: 1, phase: 'review_initial', status: 'completed', reason: null, answer_id: 'ans_1',
      counts: { supported: 1, not_supported: 1 }, blocking_claim_ids: ['clm_x'],
      verdicts: [{ claim_id: 'clm_x', key: 'overreach', text: 'This exact compound blocks hERG.', verdict: 'not_supported', reason: 'the source tested a series' }] },
    { round: 2, phase: 'review_final', status: 'completed', reason: null, answer_id: 'ans_2', counts: { supported: 1 },
      blocking_claim_ids: [], verdicts: [] },
  ],
  claims: [
    { key: 'lit', kind: 'scientific', candidate_text: 'A study reports blockade in a series.', final_text: 'A study reports blockade in a series.', change: 'kept', verdicts: [] },
    { key: 'overreach', kind: 'scientific', candidate_text: 'This exact compound blocks hERG.', final_text: null, change: 'removed',
      verdicts: [{ round: 1, verdict: 'not_supported', reason: 'the source tested a series' }] },
  ],
  repair: { removal_only: true, lost_limitation_codes: ['evidence_scope_limited'] },
  missing: { needed_inputs: [], unresolved_claim_ids: [], lost_limitation_codes: ['evidence_scope_limited'],
    confirmed_fact_count: 0, reason: null, failure_code: null },
};

describe('StageLineage', () => {
  afterEach(cleanup);

  it('lists the stages in order and marks the one actually released', () => {
    render(<LineageBody lineage={BASE} />);
    const stages = within(screen.getByRole('list', { name: 'Drafts in order' })).getAllByRole('listitem');
    expect(stages).toHaveLength(3);
    expect(stages[0]).toHaveTextContent('First draft · invalid format');
    // Internal violation codes are for the developer view, not the reader.
    expect(stages[0]).not.toHaveTextContent('claim_citation_missing');
    expect(stages[1]).toHaveTextContent('for reference only');
    expect(stages[2]).toHaveTextContent('is the answer you are seeing');
  });

  it('labels a candidate draft as audit material when its text is opened', () => {
    render(<LineageBody lineage={BASE} />);
    const stages = within(screen.getByRole('list', { name: 'Drafts in order' })).getAllByRole('listitem');
    fireEvent.click(within(stages[1]).getByRole('button', { name: 'View the content of this version' }));
    expect(within(stages[1]).getByText(/Draft, for reference only/)).toBeInTheDocument();
    expect(within(stages[1]).getByText('This exact compound blocks hERG.')).toBeInTheDocument();
  });

  it('reads verdicts against their claims and shows what the repair removed', () => {
    render(<LineageBody lineage={BASE} />);
    expect(screen.getByText(/Source cross-check, pass 1 \(first pass\)/)).toHaveTextContent('1 matches the source, 1 without supporting source');
    const claims = within(screen.getByRole('list', { name: 'Journey of each claim' })).getAllByRole('listitem');
    expect(claims[1]).toHaveTextContent('Dropped');
    expect(claims[1]).toHaveTextContent('pass 1: without supporting source');
    expect(screen.getByText(/The revision only dropped claims/)).toBeInTheDocument();
    expect(screen.getByText(/The revision lost a caveat: .*limited scope/)).toBeInTheDocument();
  });

  it('says what a withheld run did not give the reader', () => {
    render(<LineageBody lineage={{
      ...BASE, disposition: 'withhold', review_status: 'not_completed', execution_outcome: 'cancelled', public_answer_id: null,
      stages: BASE.stages.slice(0, 2).map((stage) => ({ ...stage, is_public: false })), reviews: [], claims: [], repair: null,
      missing: { needed_inputs: ['an exposure (free Cmax)'], unresolved_claim_ids: [], lost_limitation_codes: [],
        confirmed_fact_count: 1, reason: 'the run ended before an answer could be published', failure_code: 'cancelled' },
    }} />);
    expect(screen.queryByText('is the answer you are seeing')).toBeNull();
    expect(screen.getByText(/Still needed: an exposure \(free Cmax\)/)).toBeInTheDocument();
    expect(screen.getByText(/Stopped because/)).toBeInTheDocument();
  });

  it('never reports a run before any release policy as reviewed', () => {
    render(<LineageBody lineage={{ ...BASE, recorded: false, release_policy: 'legacy', stages: [], reviews: [], claims: [] }} />);
    expect(screen.getByText(/it is unclear whether it was cross-checked against sources/)).toBeInTheDocument();
  });
});
