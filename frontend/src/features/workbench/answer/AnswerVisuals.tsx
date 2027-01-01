import { useEffect, useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { deleteAnswerFigure, getAnswerVisuals, getKnowledgeAssetFile } from '../../../shared/api/endpoints';
import type { AnswerVisual } from '../../../shared/api/types';
import { Callout, type Tone } from '../../../shared/ui/callout';
import { LogStripChart } from './LogStripChart';
import { parseLogStrip } from './logStrip';
import { WhatIfPanel } from './WhatIfPanel';
import { plural } from '../../../shared/lib/plural';

/** Figures the server drew from the independent-evidence check behind an answer.
 *
 * They are a projection of stored observations, not of the answer's prose, so
 * they are present on a fallback answer as well as a narrative one. The SVG is
 * sanitized on the server (allow-listed elements, nothing that fetches or runs)
 * and shown through an <img>, which cannot run script either way.
 *
 * A figure is optional: while it loads, when the run never ran the check, or when
 * the request fails, nothing is rendered and the answer beside it is untouched. */
/** One request serves the summary above the answer and the figures below it. */
function useAnswerVisuals(sessionId: string, answerId: string) {
  return useQuery({
    queryKey: ['answer-visuals', sessionId, answerId],
    queryFn: () => getAnswerVisuals(sessionId, answerId),
    // A released answer and its observations never change.
    staleTime: Infinity,
    retry: false,
  });
}

/** The kinds the independent-evidence check draws; every other figure is shown on its own. */
const EVIDENCE_KINDS = new Set(['ladder_status', 'standing_strip', 'neighbour_panel']);

const figuresId = (answerId: string) => `answer-visuals-${answerId}`;

const SUMMARY_TONE: Record<string, Tone> = { corroborated: 'info', defer: 'warning', undetermined: 'neutral' };

/** The independent check in one statement, above the answer.
 *
 * The answer is the model's reasoning and can run to several screens; the check is the
 * server's own finding. Setting it first puts the part a reader can rely on where they
 * start reading (live 2026-12-28: it sat three screens down, below the text). The words
 * come from the stored observation in the session's language; the model wrote none. */
export function AnswerSummaryCard({ sessionId, answerId }: { sessionId: string; answerId: string }) {
  const query = useAnswerVisuals(sessionId, answerId);
  const summary = query.data?.summary;
  const figures = query.data?.visuals.length ?? 0;
  const [exploring, setExploring] = useState(false);
  if (!summary) return null;
  const show = () => {
    const block = document.getElementById(figuresId(answerId));
    if (block instanceof HTMLDetailsElement) block.open = true;
    block?.scrollIntoView({ behavior: 'smooth', block: 'start' });
  };
  return (
    <Callout
      tone={SUMMARY_TONE[summary.verdict] ?? 'neutral'}
      className="border-transparent"
      title={`Independent evidence: ${summary.verdict_label}`}
      data-testid="answer-summary"
    >
      <p>{summary.sentence}</p>
      {summary.values ? <p className="text-xs text-ink-tertiary">{summary.values}</p> : null}
      {figures > 0 ? (
        <button type="button" onClick={show} className="mt-1 text-xs font-medium text-link underline print:hidden">
          View {plural(figures, 'figure')} ↓
        </button>
      ) : null}
      {/* Try-without-a-source: a read on a copy, opened only when asked for. A prediction no
          check backs has no sources to set aside. */}
      {summary.verdict !== 'not_checked' && <details
        className="mt-2 print:hidden"
        data-testid="what-if-toggle"
        onToggle={(event) => setExploring((event.currentTarget as HTMLDetailsElement).open)}
      >
        <summary className="cursor-pointer select-none text-xs font-medium text-link underline">
          What if one source is dropped?
        </summary>
        {exploring ? <div className="mt-2"><WhatIfPanel sessionId={sessionId} observationId={summary.observation_id} /></div> : null}
      </details>}
    </Callout>
  );
}

/** Figures the server drew from the independent-evidence check behind an answer.
 *
 * They are a projection of stored observations, not of the answer's prose, so
 * they are present on a fallback answer as well as a narrative one. The SVG is
 * sanitized on the server (allow-listed elements, nothing that fetches or runs)
 * and shown through an <img>, which cannot run script either way.
 *
 * A figure is optional: while it loads, when the run never ran the check, or when
 * the request fails, nothing is rendered and the answer beside it is untouched. */
export function AnswerVisuals({ sessionId, answerId, print = false }: { sessionId: string; answerId: string; print?: boolean }) {
  const query = useAnswerVisuals(sessionId, answerId);
  const all = query.data?.visuals ?? [];
  const hidden = query.data?.hidden_figures ?? [];
  // A figure asked for by spec (a score bar) or drawn from a theory brief (a hypothesis map)
  // answers a different question from the independent-evidence check's figures, so they sit apart.
  const isRequested = (visual: AnswerVisual) => Boolean(visual.figure_id) || !EVIDENCE_KINDS.has(visual.kind);
  const visuals = all.filter((visual) => !isRequested(visual));
  const requested = all.filter(isRequested);
  if (all.length === 0 && hidden.length === 0) return null;

  return (
    <>
      {requested.length > 0 && (
        <div className="space-y-3 rounded-xl bg-surface-muted p-3" data-testid="answer-requested-figures">
          {requested.map((visual) => (
            <RequestedFigure key={visual.visual_id} visual={visual} print={print} sessionId={sessionId} answerId={answerId} />
          ))}
        </div>
      )}
      {hidden.length > 0 && !print && <HiddenFigures sessionId={sessionId} answerId={answerId} hidden={hidden} />}
      {visuals.length > 0 && <EvidenceFigures sessionId={sessionId} answerId={answerId} print={print} visuals={visuals} />}
    </>
  );
}

type FigureRow = { name: string; value: string; ref?: { observation_id?: string; field_path?: string } };

const HIDE_LABEL: Record<string, string> = {
  neighbour_panel: 'nearby-compounds panel', standing_strip: 'log-scale chart', ladder_status: 'evidence-ladder diagram',
};

/** What the reader asked to leave out, with the way back. Taking the request away shows the figure again. */
function HiddenFigures({ sessionId, answerId, hidden }: {
  sessionId: string; answerId: string; hidden: { figure_id: string; target: string }[];
}) {
  const client = useQueryClient();
  const restore = useMutation({
    mutationFn: (figureId: string) => deleteAnswerFigure(sessionId, answerId, figureId),
    onSuccess: () => client.invalidateQueries({ queryKey: ['answer-visuals', sessionId, answerId] }),
  });
  return (
    <p className="text-xs text-ink-secondary print:hidden" data-testid="hidden-figures">
      Hidden: {hidden.map((item, index) => (
        <span key={item.figure_id}>
          {index > 0 ? ', ' : ''}{HIDE_LABEL[item.target] ?? item.target}{' '}
          <button type="button" className="font-medium text-link underline" onClick={() => restore.mutate(item.figure_id)}>
            Show again
          </button>
        </span>
      ))}
    </p>
  );
}

/** A figure asked for by spec, or drawn from a theory brief: the picture or the card, the same data
 * as a table, and -- for one the reader asked for -- the way to take it back. */
function RequestedFigure({ visual, print, sessionId, answerId }: {
  visual: AnswerVisual; print: boolean; sessionId: string; answerId: string;
}) {
  const client = useQueryClient();
  const remove = useMutation({
    mutationFn: () => deleteAnswerFigure(sessionId, answerId, visual.figure_id as string),
    onSuccess: () => client.invalidateQueries({ queryKey: ['answer-visuals', sessionId, answerId] }),
  });
  const removable = visual.figure_created_by === 'user' && Boolean(visual.figure_id) && !print;
  return (
    <figure className="space-y-1.5 break-inside-avoid">
      {visual.kind === 'evidence_table' ? <EvidenceTable visual={visual} />
        : visual.kind === 'source_figure' ? <SourceFigure visual={visual} />
        : <FigurePicture visual={visual} print={print} />}
      {visual.kind !== 'source_figure' && <figcaption className="text-xs text-ink-secondary">{visual.caption}</figcaption>}
      {removable && (
        <button type="button" onClick={() => remove.mutate()} className="text-xs font-medium text-link underline print:hidden">
          Remove this figure
        </button>
      )}
    </figure>
  );
}

function FigurePicture({ visual, print }: { visual: AnswerVisual; print: boolean }) {
  const src = `data:${visual.media_type};charset=utf-8,${encodeURIComponent(visual.svg)}`;
  const rows = ((visual.data as { rows?: FigureRow[] } | null)?.rows ?? []);
  return (
    <>
      <div className="max-w-[640px] overflow-x-auto rounded-lg bg-white">
        <img src={src} alt={visual.alt_text} className="block h-auto w-full min-w-[520px]" />
      </div>
      {rows.length > 0 && (
        <details open={print} className="text-xs">
          <summary className="cursor-pointer select-none font-medium text-ink print:hidden">View the figure's data table</summary>
          <table className="mt-1 w-full max-w-[480px] border-collapse" aria-label="Data of the figure">
            <tbody>
              {rows.map((row) => (
                <tr key={row.ref?.field_path ?? row.name} className="border-b border-line">
                  <th scope="row" className="py-1 pr-3 text-left font-normal text-ink-secondary">{row.name}</th>
                  <td className="py-1 font-medium text-ink">{row.value}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </details>
      )}
    </>
  );
}

/** The independent-evidence check's sources as rows: the same stored values, for a reader who wants to check one. */
function EvidenceTable({ visual }: { visual: AnswerVisual }) {
  const data = visual.data as { columns?: string[]; rows?: { ref: string; cells: string[] }[] } | null;
  const columns = data?.columns ?? [];
  return (
    <div className="max-w-full overflow-x-auto">
      <table className="w-full border-collapse text-xs" aria-label={visual.title}>
        <thead>
          <tr>{columns.map((name) => <th key={name} scope="col" className="border-b border-line-strong px-2 py-1 text-left font-semibold text-ink-secondary">{name}</th>)}</tr>
        </thead>
        <tbody>
          {(data?.rows ?? []).map((row) => (
            <tr key={row.ref} className="border-b border-line">
              {row.cells.map((cell, index) => <td key={index} className="px-2 py-1 align-top text-ink">{cell}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

type SourceFigureData = {
  label: string; source: { title: string; doi?: string | null; pmid?: string | null };
  pack: { approved: boolean }; display: { mode: string; reason: string; attribution: string; url: string };
  file_url: string | null; asset_ref: string;
};

/** A figure of a paper, shown only as far as its rights go: the file when the product holds it and may show
 * it; otherwise its caption, its licence and a link to the original. Never a redrawn imitation. */
function SourceFigure({ visual }: { visual: AnswerVisual }) {
  const data = visual.data as SourceFigureData | null;
  const [url, setUrl] = useState<string | null>(null);
  const embed = data?.display.mode === 'embed' && data.file_url;
  useEffect(() => {
    if (!embed || !data) return undefined;
    let revoked: string | null = null;
    let cancelled = false;
    getKnowledgeAssetFile(data.asset_ref).then((blob) => {
      if (cancelled) return;
      revoked = URL.createObjectURL(blob);
      setUrl(revoked);
    }).catch(() => setUrl(null));
    return () => { cancelled = true; if (revoked) URL.revokeObjectURL(revoked); };
  }, [embed, data]);
  if (!data) return null;
  return (
    <div className="space-y-1.5 rounded-lg border border-line bg-card p-3 text-xs" data-testid="source-figure">
      <p className="font-medium text-ink">{visual.title}</p>
      {embed && url && <img src={url} alt={visual.alt_text} className="block h-auto max-w-[420px] rounded bg-white" />}
      {visual.caption && <p className="text-ink-secondary">{visual.caption}</p>}
      <p className="text-ink-tertiary" data-testid="figure-rights">
        {data.display.mode === 'embed' ? 'Shown exactly as in the original.' : `Image not shown: ${data.display.reason}.`}
        {' '}{data.display.attribution}
        {data.pack.approved ? '' : ' · pack not yet reviewed by the science team'}
      </p>
      {data.display.url && (
        <a href={data.display.url} target="_blank" rel="noreferrer noopener" className="font-medium text-link underline">
          Open the original paper
        </a>
      )}
    </div>
  );
}

function EvidenceFigures({ sessionId, answerId, print, visuals }: {
  sessionId: string; answerId: string; print: boolean; visuals: AnswerVisual[];
}) {
  return (
    <details open id={figuresId(answerId)} className="group scroll-mt-20 rounded-xl bg-surface-muted p-3" data-testid="answer-visuals">
      <summary className="cursor-pointer select-none text-xs font-semibold text-ink">
        Cross-check with independent evidence ({plural(visuals.length, 'figure')})
      </summary>
      <p className="mt-1 text-xs text-ink-tertiary">
        The server draws these from the saved check of this run; the model writes no number or caption in the figures.
      </p>
      <div className="mt-3 space-y-4">
        {visuals.map((visual) => (
          <VisualFigure key={visual.visual_id} visual={visual} sessionId={sessionId} print={print} />
        ))}
      </div>
    </details>
  );
}

function VisualFigure({ visual, sessionId, print }: { visual: AnswerVisual; sessionId: string; print: boolean }) {
  // A figure that comes with its data is drawn here: at the page's width, in the theme's colours,
  // with a cut-off the reader can move. The picture is what a report embeds, and what is shown when
  // the data cannot be read.
  // On paper the picture is the figure: a slider and a tooltip mean nothing there.
  const chart = !print && visual.kind === 'standing_strip' ? parseLogStrip(visual.data) : null;
  if (chart) {
    return (
      <figure className="space-y-1.5">
        <div className="max-w-[720px] rounded-lg bg-card p-3" data-testid="answer-chart">
          <LogStripChart data={chart} sessionId={sessionId} altText={visual.alt_text} />
        </div>
        <figcaption className="text-xs text-ink-secondary">{visual.caption}</figcaption>
      </figure>
    );
  }
  const src = `data:${visual.media_type};charset=utf-8,${encodeURIComponent(visual.svg)}`;
  if (print) {
    return (
      <figure className="space-y-1.5 break-inside-avoid">
        <img src={src} alt={visual.alt_text} className="block h-auto w-full max-w-[640px] rounded-lg bg-white" />
        <figcaption className="text-xs text-ink-secondary">{visual.caption}</figcaption>
      </figure>
    );
  }
  return (
    <figure className="space-y-1.5">
      {/* A figure is drawn 640 units wide with 11-13 unit text. Shrunk to a phone's width the text is
          under 5 px (measured live 2026-12-28: 254 css px for 640), so below a readable width the
          figure keeps its drawn size and scrolls sideways instead. */}
      <div className="max-w-[640px] overflow-x-auto rounded-lg bg-white" data-testid="answer-figure-scroller">
        <img src={src} alt={visual.alt_text} className="block h-auto w-full min-w-[560px]" />
      </div>
      <p className="text-2xs text-ink-tertiary sm:hidden">Swipe sideways to see the whole figure.</p>
      <figcaption className="text-xs text-ink-secondary">{visual.caption}</figcaption>
    </figure>
  );
}
