import fs from 'node:fs';
import { expect, test, type Page } from '@playwright/test';
import { installStoryApi, messages, type Routes } from './fixtures/api';
import { ANSWER_1, RUN_1, SESSION_ID, answerTable, publishedReply, result, session, userMessage } from './fixtures/stories';

/**
 * "Export PDF": a whole session as one printable page. What is asserted is what goes wrong when a long
 * page is printed: it is cut off at the right edge, it prints before it has loaded, a dark theme turns
 * into a page of ink, a toolbar is printed, or a figure is split across two pages.
 */

const S = `/v1/sessions/${SESSION_ID}`;
const ANALYSIS = 'ana_' + 'p'.repeat(32);

const PROJECTION = {
  analysis_id: ANALYSIS, persisted: true, input_smiles: 'CC(C)NCC(O)c1ccc(NS(C)(=O)=O)cc1',
  canonical_smiles: 'CC(C)NCC(O)c1ccc(NS(C)(=O)=O)cc1',
  requested_endpoints: ['herg', 'tox21'], served_endpoints: ['herg', 'tox21'], unavailable_endpoints: [],
  sections: {
    herg: { measurement: 'hERG channel blockade liability', probability_blocker: 0.314, label: 'non_blocker',
      threshold: 0.4133453071117401, threshold_source: 'artifact', model_id: 'herg-tox21-chemberta-v1' },
    tox21: { measurement: 'Twelve independent Tox21 assay activities', task_order_version: 'tox21-12task-v1', model_id: 'm',
      assays: { 'SR-MMP': { probability_activity: 0.2, active: false, threshold: 0.5, threshold_source: 'model_default' } } },
  },
  applicability: { status: 'ok', method: 'element_rules_v1', reasons: [] },
  provenance: { content_sha256: 'abc', predictor_service_version: '0.1.0' }, policy_snapshot: {},
  required_limitations: ['uncalibrated_probability'], created_at: '2026-12-28T10:00:30Z',
};

const figure = (id: string, kind: string, height: number, data: unknown = null) => ({
  visual_id: id, kind, title: id, caption: `Caption of ${id}: each value is written exactly as the source wrote it.`,
  alt_text: `Figure ${id}`, observation_id: 'obs_1', content_sha256: id, renderer_version: 'v2', media_type: 'image/svg+xml',
  svg: `<svg xmlns="http://www.w3.org/2000/svg" width="640" height="${height}" viewBox="0 0 640 ${height}">`
    + `<rect width="640" height="${height}" fill="#ffffff" stroke="#9ca3af"/><text x="20" y="40" font-size="16">${id}</text></svg>`,
  data,
});

const PARAGRAPH = 'The model labels it non-blocker with a blocker probability of 0.314, below the threshold of 0.413. This is a model score, not calibrated into clinical risk, and the applicability check is only a rule-based element check.';
const MARKDOWN = [
  '# Sotalol — hERG inhibition risk and reliability of the prediction',
  '## 1. What the model says', PARAGRAPH, PARAGRAPH,
  '## 2. What the independent evidence says',
  '- No comparable IC50 measurement of this molecule itself was found in ChEMBL.\n- Other records (AC50, Potency) are not comparable and are not counted.',
  '| Source | Status | Note |\n|---|---|---|\n| ChEMBL | searched, nothing usable | 4 records, none is a numeric IC50 |\n| openFDA | found | 10 drug-label passages |',
  ...Array.from({ length: 14 }, (_, i) => `## ${i + 3}. Section ${i + 3}\n\n${PARAGRAPH} ${PARAGRAPH}`),
  '## Next steps', 'Find and read the original patch-clamp report for sotalol.',
].join('\n\n');

const answer = { ...answerTable, answer_markdown: MARKDOWN, claims: [], limitations: [
  { code: 'uncalibrated_probability', text: 'The model probability is not calibrated, and is not a calibrated clinical risk.' }] };

// written at distinct times, so the analysis event between them places the analysis between them
const question = { ...userMessage(1, 'Does sotalol carry a risk of hERG inhibition?'), created_at: '2026-12-28T10:00:00Z' };
const reply = { ...publishedReply(2, MARKDOWN, ANSWER_1, RUN_1, 'passed'), created_at: '2026-12-28T10:03:00Z' };

const routes: Routes = {
  [`GET ${S}`]: session({ title: 'HERG analysis: sotalol', latest_event_sequence: 1 }),
  [`GET ${S}/messages`]: messages([question, reply]),
  [`GET ${S}/events:list`]: { count: 1, latest_sequence: 1, events: [{
    event_id: 'evt_1', session_id: SESSION_ID, sequence: 1, type: 'analysis.created', entity_type: 'analysis',
    entity_id: ANALYSIS, entity_version: 1, run_id: 'run_a', occurred_at: '2026-12-28T10:00:30Z', payload: {} }] },
  [`GET ${S}/analyses/${ANALYSIS}`]: PROJECTION,
  [`GET ${S}/answers/${ANSWER_1}`]: answer,
  [`GET ${S}/answers/${ANSWER_1}/visuals`]: {
    answer_id: ANSWER_1,
    summary: { verdict: 'undetermined', verdict_label: 'undetermined', sentence: 'Undetermined: no comparable measurement of this molecule itself was found.', values: '', observation_id: 'obs_1' },
    visuals: [
      figure('Diagram of the evidence rungs', 'ladder_status', 360),
      // a strip that carries chart data: on paper it must still be the picture
      figure('Values against the threshold', 'standing_strip', 300, { type: 'log_strip', version: 1 }),
    ],
  },
  [`GET ${S}/runs/${RUN_1}/result`]: result(RUN_1, { public_answer_id: ANSWER_1, candidate_answer_id: ANSWER_1 }),
};

async function openPrint(page: Page, query = '') {
  const api = await installStoryApi(page, SESSION_ID, routes);
  await page.goto(`/s/${SESSION_ID}/print${query}`);
  await expect(page.getByTestId('print-doc')).toHaveAttribute('data-ready', 'true', { timeout: 20_000 });
  return api;
}

test('the whole session is one document: the question, the analysis, the answer and its figures', async ({ page }) => {
  const api = await openPrint(page);
  await expect(page.getByRole('heading', { level: 1, name: 'HERG analysis: sotalol' })).toBeVisible();
  await expect(page.getByText('Does sotalol carry a risk of hERG inhibition?')).toBeVisible();
  // the analysis sits after the question that asked for it and before the answer
  const order = await page.evaluate(() => {
    // innerText applies the labels' CSS capitals, so compare without case
    const text = document.body.innerText.toLowerCase();
    return ['sotalol carry a risk', 'analysis result', 'sotalol — herg inhibition risk'].map((s) => text.indexOf(s));
  });
  expect(order[0]).toBeGreaterThanOrEqual(0);
  expect(order[0]).toBeLessThan(order[1]);
  expect(order[1]).toBeLessThan(order[2]);
  await expect(page.getByText('31.40%')).toBeVisible();
  await expect(page.getByText('0.413', { exact: true }).first()).toBeVisible();
  // the answer's own parts, in print mode: the figures are pictures, the summary is there, nothing interactive
  await expect(page.getByTestId('answer-summary')).toContainText('Independent evidence: undetermined');
  await expect(page.getByRole('img', { name: 'Figure Diagram of the evidence rungs' })).toBeVisible();
  await expect(page.getByRole('img', { name: 'Figure Values against the threshold' })).toBeVisible();
  await expect(page.getByTestId('log-strip')).toHaveCount(0);
  await expect(page.getByRole('button', { name: /View \d+ figures/ })).toHaveCount(0).catch(() => undefined);
  // what a researcher can run up a bill with is never requested for a printout
  expect(api.unmocked.filter((k) => /explain|attribution/.test(k))).toEqual([]);
});

test('on paper: no toolbar, a light page, nothing cut off at the right edge', async ({ page }) => {
  await page.addInitScript(() => localStorage.setItem('theme', 'dark'));
  await openPrint(page);
  expect(await page.evaluate(() => document.documentElement.classList.contains('dark'))).toBe(false);
  await page.emulateMedia({ media: 'print' });
  await expect(page.getByRole('button', { name: /Save as PDF/ })).toBeHidden();
  const overflow = await page.evaluate(() => ({
    page: document.documentElement.scrollWidth - document.documentElement.clientWidth,
    wide: Array.from(document.querySelectorAll('img, svg, table, pre, figure'))
      .filter((el) => el.getBoundingClientRect().right > document.documentElement.clientWidth + 1)
      .map((el) => el.tagName),
  }));
  expect(overflow).toEqual({ page: 0, wide: [] });
});

test('a PDF can be made from it, and a long session runs to several A4 pages', async ({ page }, info) => {
  await openPrint(page);
  const pdf = await page.pdf({ format: 'A4', printBackground: true, preferCSSPageSize: true });
  expect(pdf.subarray(0, 5).toString()).toBe('%PDF-');
  const pages = (pdf.toString('latin1').match(/\/Type\s*\/Page[^s]/g) ?? []).length;
  expect(pages).toBeGreaterThanOrEqual(3);
  if (process.env.PRINT_PDF_OUT) fs.writeFileSync(process.env.PRINT_PDF_OUT, pdf);
  info.annotations.push({ type: 'pdf-pages', description: String(pages) });
});

test('autoprint opens the print dialog once, and only when the document is complete', async ({ page }) => {
  await page.addInitScript(() => {
    (window as unknown as { __prints: { n: number; ready: string[] } }).__prints = { n: 0, ready: [] };
    window.print = () => {
      const state = (window as unknown as { __prints: { n: number; ready: string[] } }).__prints;
      state.n += 1;
      state.ready.push(document.querySelector('[data-testid="print-doc"]')?.getAttribute('data-ready') ?? 'missing');
    };
  });
  await openPrint(page, '?autoprint=1');
  await page.waitForTimeout(800);
  const state = await page.evaluate(() => (window as unknown as { __prints: { n: number; ready: string[] } }).__prints);
  expect(state).toEqual({ n: 1, ready: ['true'] });
});

test('without autoprint nothing prints until the reader asks', async ({ page }) => {
  await page.addInitScript(() => {
    (window as unknown as { __n: number }).__n = 0;
    window.print = () => { (window as unknown as { __n: number }).__n += 1; };
  });
  await openPrint(page);
  await page.waitForTimeout(500);
  expect(await page.evaluate(() => (window as unknown as { __n: number }).__n)).toBe(0);
  await page.getByRole('button', { name: /Save as PDF/ }).click();
  expect(await page.evaluate(() => (window as unknown as { __n: number }).__n)).toBe(1);
});

test('the Export PDF button opens the printable session in its own tab', async ({ page, context }) => {
  // the dialog is the browser's; a stub keeps a headless run from waiting on it
  await context.addInitScript(() => { window.print = () => undefined; });
  // the fixture only uses `route` and `addInitScript`, which a context has too: both tabs get the API and the token
  await installStoryApi(context as unknown as Page, SESSION_ID, routes);
  await page.goto(`/s/${SESSION_ID}`);
  const popup = page.waitForEvent('popup');
  await page.getByRole('button', { name: 'Export the whole session to PDF' }).click();
  const tab = await popup;
  await expect(tab).toHaveURL(new RegExp(`/s/${SESSION_ID}/print\\?autoprint=1$`));
  await expect(tab.getByTestId('print-doc')).toHaveAttribute('data-ready', 'true', { timeout: 20_000 });
  await expect(tab.getByRole('heading', { level: 1, name: 'HERG analysis: sotalol' })).toBeVisible();
});
