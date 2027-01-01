import { expect, test, type Page } from '@playwright/test';
import { installStoryApi, messages, type Routes } from './fixtures/api';
import {
  ANSWER_1, ANSWER_2, ANSWER_LEGACY, CASE_ABL1, CASE_EGFR, EVIDENCE_REFUSED, EVIDENCE_TABLE, RUN_1, RUN_2, RUN_3,
  RUN_4, SCREENING_ABL1, SCREENING_EGFR, SESSION_ID, TABLE_CELL, answerLegacy, answerRepaired, answerTable, caseAbl1,
  caseEgfr, cases, changesAbl1, changesFirstTurn, changesSecondTurn, evidenceRefused, evidenceTable, legacyReply,
  legacyResult, lineagePassed, lineageRepaired, lineageWithheld, passagesCell, passagesOutline, passagesRefused,
  publishedReply, queuedRun, result, runWithheld, screeningAbl1, screeningEgfr, screenings, session, userMessage,
  withheldReply,
} from './fixtures/stories';

/**
 * The four user stories of master plan §12, through the browser (§10.5): from
 * choosing a subject to the audit. The API is the control plane's, served from
 * typed fixtures; what is asserted is what a researcher sees and what the
 * browser sends -- never a policy the client computed.
 */

const S = `/v1/sessions/${SESSION_ID}`;
// The page asks for an answer's figures; these stories have none to draw.
const noVisuals = (answerId: string) => ({ answer_id: answerId, visuals: [] });

const OVERREACH = 'The retrieved study shows that this exact compound blocks hERG.';

async function open(page: Page, routes: Routes, path = `/s/${SESSION_ID}`) {
  const api = await installStoryApi(page, SESSION_ID, routes);
  await page.goto(path);
  await expect(page.getByRole('heading', { name: 'Story workspace' })).toBeVisible();
  return api;
}

const screeningRoutes: Routes = {
  [`GET ${S}/screenings`]: screenings,
  [`GET ${S}/screenings/${SCREENING_EGFR}`]: screeningEgfr,
  [`GET ${S}/screenings/${SCREENING_ABL1}`]: screeningAbl1,
};

test('US1: one ligand on two targets is two subjects, the card states the screening, and a run keeps its subject', async ({ page }) => {
  let sent = false;
  const api = await open(page, {
    ...screeningRoutes,
    [`GET ${S}`]: () => session(sent ? { active_run: queuedRun(RUN_1) } : {}),
    [`GET ${S}/messages`]: messages([]),
    [`POST ${S}/messages`]: () => {
      sent = true;
      return [202, { message_id: 'msg_1', run_id: RUN_1, run_status: 'queued', selected_intent: 'decision_support',
        lane: 'agentic', events_url: `${S}/events` }];
    },
  });

  const egfr = page.getByRole('button', { name: /^EGFR/ });
  const abl1 = page.getByRole('button', { name: /^ABL1/ });
  await expect(egfr).toHaveAttribute('aria-pressed', 'false');
  await expect(abl1).toHaveAttribute('aria-pressed', 'false');
  await expect(page.getByText(/the system will not choose for you/)).toBeVisible();

  await egfr.click();
  await expect(egfr).toHaveAttribute('aria-pressed', 'true');
  // The numbers are on screen before any model turn, in three separate zones.
  await expect(page.getByText('Activity estimate')).toBeVisible();
  await expect(page.getByText('7.1', { exact: true })).toBeVisible();
  await expect(page.getByText(/6\.8–7\.4/)).toBeVisible();
  await expect(page.getByText('REVIEW', { exact: true })).toBeVisible();
  await expect(page.getByText(/Not run, or failed, is not a negative result/)).toBeVisible();

  await page.getByPlaceholder(/Enter a SMILES or describe your request/i).fill('Why is this screening flagged for review?');
  await page.getByRole('button', { name: 'Send' }).click();
  await expect.poll(() => api.posts.length).toBe(1);
  expect(api.posts[0].body.subject_ref).toEqual({ kind: 'activity_screening', screening_id: SCREENING_EGFR });

  // Switching while the run waits changes the next question, not the run.
  await expect(page.getByText(/A question in progress still answers about the subject selected when it was sent/)).toBeVisible();
  await abl1.click();
  await expect(abl1).toHaveAttribute('aria-pressed', 'true');
  await expect(page.getByText(/Activity:\s*failed/)).toBeVisible();
  await expect(page.getByText(/Activity:\s*failed \(descriptor_generation_failed\)/)).toBeVisible();
  expect(api.posts).toHaveLength(1);
  expect(api.posts[0].body.subject_ref).toEqual({ kind: 'activity_screening', screening_id: SCREENING_EGFR });
  expect(api.unmocked).toEqual([]);
});

const us2Routes: Routes = {
  ...screeningRoutes,
  [`GET ${S}`]: session(),
  [`GET ${S}/messages`]: messages([
    userMessage(1, 'Is there a measured EGFR IC50 that settles the REVIEW?'),
    publishedReply(2, answerTable.answer_markdown, ANSWER_1, RUN_1, 'passed'),
  ]),
  [`GET ${S}/answers/${ANSWER_1}`]: answerTable,
  [`GET ${S}/answers/${ANSWER_1}/visuals`]: noVisuals(ANSWER_1),
  [`GET ${S}/runs/${RUN_1}/result`]: result(RUN_1, { public_answer_id: ANSWER_1, candidate_answer_id: ANSWER_1 }),
  [`GET ${S}/runs/${RUN_1}/lineage`]: lineagePassed,
  [`GET ${S}/evidence`]: { evidence: [evidenceTable, evidenceRefused], count: 2 },
  [`GET ${S}/evidence/${EVIDENCE_TABLE}`]: evidenceTable,
  [`GET ${S}/evidence/${EVIDENCE_TABLE}/passages`]: (_r: unknown, url: URL) =>
    (url.searchParams.get('locator') === TABLE_CELL ? passagesCell : passagesOutline),
  [`GET ${S}/evidence/${EVIDENCE_REFUSED}`]: evidenceRefused,
  [`GET ${S}/evidence/${EVIDENCE_REFUSED}/passages`]: passagesRefused,
};

test('US2: a claim opens on the table row it quotes, the deep link survives a reload, and a refused text says why', async ({ page }) => {
  const api = await open(page, us2Routes);

  await expect(page.getByRole('status', { name: 'Release status' })).toContainText('The figures were cross-checked against sources');
  // It says the claims were checked against their sources -- and, in words, that this is not scientific correctness.
  await expect(page.getByRole('status', { name: 'Release status' })).toContainText('does not mean the conclusion is certainly scientifically correct');
  await page.getByRole('link', { name: 'Sources and verification →' }).click();
  await expect(page).toHaveURL(new RegExp(`/answers/${ANSWER_1}$`));
  await expect(page.getByText('Source cross-check, pass 1 (first pass)')).toBeVisible();

  await page.getByRole('link', { name: 'View excerpt · Table 1, row 3, cell 2' }).click();
  await expect(page).toHaveURL(/locator=table-wrap%3A1%2Frow%3A3%2Fcell%3A2/);
  const table = page.getByRole('table', { name: 'Table 1' });
  await expect(table.getByRole('columnheader', { name: 'EGFR IC50 (nM)' })).toBeVisible();
  await expect(table.locator('td[aria-current="true"]')).toHaveText(/^85/);
  // A comparator stays part of the value, as written.
  await expect(table.getByText('> 10000')).toBeVisible();
  await expect(page.getByText(/Replayed from the frozen snapshot of europepmc/)).toBeVisible();
  await expect(page.getByText(/directly about the subject/)).toBeVisible();

  await page.reload();
  await expect(page.getByRole('table', { name: 'Table 1' }).locator('td[aria-current="true"]')).toHaveText(/^85/);

  await page.getByRole('button', { name: /TX-301 kinase panel abstract/ }).click();
  await expect(page.getByText('Could not read the full text')).toBeVisible();
  await expect(page.getByText(/the provider holds no full text for PMC0000002/)).toBeVisible();
  await expect(page.getByText(/context \(same ligand, different target\)/)).toBeVisible();
  expect(api.unmocked).toEqual([]);
});

const us3Routes: Routes = {
  [`GET ${S}`]: session(),
  // A toxicity-only deployment: activity replay off, so no screenings (404 is
  // that deployment's answer, and the selector shows nothing).
  [`GET ${S}/screenings`]: [404, { error: { code: 'not_found', message: 'activity replay is off', retryable: false, details: {} } }],
  [`GET ${S}/messages`]: messages([
    userMessage(1, 'Does the literature support the hERG flag?'),
    publishedReply(2, answerRepaired.answer_markdown, ANSWER_2, RUN_2, 'repaired_and_passed'),
    userMessage(3, 'Is the exposure margin safe?'),
    withheldReply(4, 'The answer could not be released. The server-confirmed facts are listed; the rest is in the audit view.', RUN_3),
    userMessage(5, 'And the older answer?'),
    legacyReply(6, ANSWER_LEGACY),
  ]),
  [`GET ${S}/answers/${ANSWER_2}`]: answerRepaired,
  [`GET ${S}/answers/${ANSWER_2}/visuals`]: noVisuals(ANSWER_2),
  [`GET ${S}/answers/${ANSWER_LEGACY}`]: answerLegacy,
  [`GET ${S}/answers/${ANSWER_LEGACY}/visuals`]: noVisuals(ANSWER_LEGACY),
  [`GET ${S}/runs/${RUN_2}/result`]: result(RUN_2, { review_status: 'repaired_and_passed', public_answer_id: ANSWER_2,
    candidate_answer_id: ANSWER_2 }),
  [`GET ${S}/runs/${RUN_3}/result`]: result(RUN_3, { disposition: 'partial_facts', review_status: 'blocked',
    knowledge_outcome: 'evidence_insufficient', detail: { confirmed_facts: [{}, {}], unresolved_claim_ids: ['clm_x'],
      needed_inputs: ['a free Cmax at the intended dose'] } }),
  [`GET ${S}/runs/${RUN_4}/result`]: legacyResult,
  [`GET ${S}/runs/${RUN_2}/lineage`]: lineageRepaired,
  [`GET ${S}/runs/${RUN_3}/lineage`]: lineageWithheld,
  [`GET ${S}/runs/${RUN_3}`]: runWithheld,
};

for (const reply of ['2', 'all three']) {
  test(`a research scope selection reaches the API as text: ${reply}`, async ({ page }) => {
    const question = 'What kind of confusion do you want to explore? Answer 1, 2, 3 or “all three”.';
    const clarification: ReturnType<typeof userMessage> = {
      sequence: 2, message_id: 'msg_scope', role: 'assistant', created_at: '2026-12-30T05:45:00Z',
      client_message_id: null, parts: [{ index: 0, part_id: 'prt_scope', type: 'text',
        content: { code: 'research_scope_missing', reason: 'scope', question } }],
    };
    const api = await open(page, {
      ...us3Routes,
      [`GET ${S}/messages`]: messages([userMessage(1, 'Is there a substance that is easily confused with X?'), clarification]),
      [`POST ${S}/messages`]: [202, { message_id: 'msg_selection', run_id: RUN_1, run_status: 'queued',
        selected_intent: 'decision_support', lane: 'agentic', events_url: `${S}/events` }],
    });
    await expect(page.getByText(question)).toBeVisible();
    await page.getByPlaceholder(/Enter a SMILES or describe your request/i).fill(reply);
    await page.getByRole('button', { name: 'Send' }).click();
    await expect.poll(() => api.posts.length).toBe(1);
    expect(api.posts[0].body.content).toEqual([{ type: 'text', text: reply }]);
    expect(api.posts[0].body.molecule).toBeUndefined();
  });
}

for (const width of [1280, 375]) {
  test(`no confirmed facts: chat and the release tab agree at ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 844 });
    const errors: string[] = [];
    page.on('pageerror', (error) => errors.push(error.message));
    page.on('console', (msg) => {
      if (msg.type() === 'error' && !msg.text().includes('404')) errors.push(msg.text());
    });
    const api = await open(page, {
      ...us3Routes,
      [`GET ${S}/messages`]: messages([
        userMessage(1, 'Is there corroborating evidence?'),
        withheldReply(2, 'No claim could be verified.', RUN_3),
      ]),
      [`GET ${S}/runs/${RUN_3}/result`]: result(RUN_3, {
        disposition: 'partial_facts', review_status: 'blocked', knowledge_outcome: 'evidence_insufficient',
        detail: { confirmed_facts: [], unresolved_claim_ids: ['clm_x'] },
      }),
      [`GET ${S}/runs/${RUN_3}/lineage`]: {
        ...lineageWithheld,
        missing: { ...lineageWithheld.missing, confirmed_fact_count: 0, needed_inputs: [] },
      },
    });
    const label = 'No well-founded fact to publish yet';
    const banner = page.getByRole('status', { name: 'Release status' });
    await expect(banner).toContainText(label);
    await expect(banner).toContainText('Published (not reached)');
    await expect(page.getByText(OVERREACH)).toHaveCount(0);
    await page.getByRole('link', { name: 'See why →' }).click();
    await expect(page.getByRole('tabpanel', { name: 'Release' })).toContainText(label);
    await expect(page.getByText('Publish the confirmed part')).toHaveCount(0);
    expect(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth)).toBeLessThanOrEqual(0);
    expect(api.unmocked).toEqual([]);
    expect(errors).toEqual([]);
  });
}

test('US3: a repaired answer, a withheld result and a legacy answer each say what was checked, and the audit shows why', async ({ page }) => {
  const api = await open(page, us3Routes);

  const banners = page.getByRole('status', { name: 'Release status' });
  await expect(banners).toHaveCount(3);
  await expect(banners.nth(0)).toContainText('Revised once before it matched the sources');
  await expect(banners.nth(1)).toContainText('Publish only confirmed facts');
  await expect(banners.nth(1)).toContainText('Still needed: a free Cmax at the intended dose');
  await expect(banners.nth(2)).toContainText('No verification information yet');
  // The candidate the review blocked is never in the transcript.
  await expect(page.getByText(OVERREACH)).toHaveCount(0);

  await page.getByRole('link', { name: 'See why →' }).click();
  await expect(page).toHaveURL(new RegExp(`/runs/${RUN_3}\\?tab=release$`));
  await expect(page.getByRole('tab', { name: 'Release' })).toHaveAttribute('aria-selected', 'true');
  await expect(page.getByText('What you do not get, and why')).toBeVisible();
  // The same need is stated in the chat banner and in the journey; either proves it is shown.
  await expect(page.getByText('Still needed: a free Cmax at the intended dose').first()).toBeVisible();
  await expect(page.getByText('is the answer you are seeing')).toHaveCount(0);

  await page.goto(`/s/${SESSION_ID}/answers/${ANSWER_2}`);
  const lineage = page.getByRole('list', { name: 'Journey of each claim' });
  await expect(lineage).toContainText('Dropped');
  await expect(lineage).toContainText('pass 1: without supporting source');
  await expect(page.getByText(/The revision only dropped claims/)).toBeVisible();
  const stages = page.getByRole('list', { name: 'Drafts in order' }).getByRole('listitem');
  await stages.first().getByRole('button', { name: 'View the content of this version' }).click();
  await expect(stages.first()).toContainText('Draft, for reference only — not a published answer.');
  await expect(stages.first()).toContainText(OVERREACH);

  // Reload keeps every release state; the candidate still never reaches the chat.
  await page.goto(`/s/${SESSION_ID}`);
  await expect(page.getByRole('status', { name: 'Release status' })).toHaveCount(3);
  await expect(page.getByText(OVERREACH)).toHaveCount(0);
  expect(api.unmocked).toEqual([]);
});

const us4Routes: Routes = {
  ...screeningRoutes,
  [`GET ${S}`]: session(),
  [`GET ${S}/messages`]: messages([]),
  [`GET ${S}/evidence`]: { evidence: [evidenceTable], count: 1 },
  [`GET ${S}/evidence/${EVIDENCE_TABLE}`]: evidenceTable,
  [`GET ${S}/evidence/${EVIDENCE_TABLE}/passages`]: passagesOutline,
  [`GET ${S}/cases`]: cases,
  [`GET ${S}/cases/${CASE_EGFR}`]: caseEgfr,
  [`GET ${S}/cases/${CASE_ABL1}`]: caseAbl1,
  [`GET ${S}/cases/${CASE_EGFR}/runs/${RUN_2}/changes`]: changesSecondTurn,
  [`GET ${S}/cases/${CASE_EGFR}/runs/${RUN_1}/changes`]: changesFirstTurn,
  [`GET ${S}/cases/${CASE_ABL1}/runs/${RUN_3}/changes`]: changesAbl1,
  [`POST ${S}/cases/${CASE_EGFR}/context`]: caseEgfr,
};

test('US4: the case board says what a turn changed and kept, and another target is another case', async ({ page }) => {
  const api = await open(page, us4Routes, `/s/${SESSION_ID}/evidence/${EVIDENCE_TABLE}`);

  await page.getByText(/Scientific investigation \(2\)/).click();
  await expect(page.getByLabel('Subject of the case file')).toContainText('target EGFR');
  const changed = page.getByRole('list', { name: 'Changed' });
  await expect(changed).toContainText('researcher added context: measured_pIC50 = 6.2 pIC50 (source: researcher)');
  await expect(changed).toContainText('h1: open → weakened');
  const kept = page.getByRole('list', { name: 'Keep as is' });
  await expect(kept).toContainText(`screening ${SCREENING_EGFR}: same hash cccccccccccc`);
  await expect(kept).toContainText('policy decision and stage state unchanged');
  await expect(kept).toContainText('Changing the target or ligand is a different case file');

  await page.getByLabel('Choose a turn').selectOption({ label: 'Turn 1' });
  await expect(page.getByText(/First turn of the case file/)).toBeVisible();

  // Context the next turn will see, typed by the researcher.
  await page.getByLabel('Data type').fill('free_cmax');
  await page.getByLabel('Value', { exact: true }).fill('0.05 µM');
  await page.getByRole('button', { name: 'Add to the case file' }).click();
  await expect.poll(() => api.posts.length).toBe(1);
  expect(api.posts[0]).toEqual({ path: `${S}/cases/${CASE_EGFR}/context`, body: { key: 'free_cmax', value: '0.05 µM' } });

  await page.getByLabel('Choose a case file').selectOption(CASE_ABL1);
  await expect(page.getByLabel('Subject of the case file')).toContainText('target ABL1');
  await expect(page.getByText(/First turn of the case file/)).toBeVisible();
  expect(api.unmocked).toEqual([]);
});

test('a phone-width layout and the keyboard reach the subject and the release state', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await open(page, us2Routes);

  await expect(page.getByRole('status', { name: 'Release status' })).toBeVisible();
  const egfr = page.getByRole('button', { name: /^EGFR/ });
  await egfr.focus();
  await page.keyboard.press('Space');
  await expect(egfr).toHaveAttribute('aria-pressed', 'true');
  await expect(page.getByText('Activity estimate')).toBeVisible();
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
  expect(overflow).toBeLessThanOrEqual(0);
});
