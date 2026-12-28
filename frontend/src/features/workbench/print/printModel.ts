import type { Message } from '../../../shared/api/types';

/** What an exported session is made of, in reading order. */
export type PrintItem =
  | { kind: 'message'; message: Message }
  | { kind: 'analysis'; analysisId: string };

interface AnalysisEvent {
  type: string;
  entity_id: string;
  occurred_at: string;
}

/** The session as one linear document.
 *
 * The messages are the transcript. Each analysis the session ran is set right after the message
 * that asked for it: an analysis has no message of its own, only an `analysis.created` event, so it
 * goes before the first message written after that event. System events are bookkeeping, not part
 * of the conversation, and are left out. */
export function buildPrintItems(messages: readonly Message[], events: readonly AnalysisEvent[]): PrintItem[] {
  const ordered = [...messages]
    .filter((message) => message.role !== 'system_event')
    .sort((a, b) => a.sequence - b.sequence);
  const seen = new Set<string>();
  const analyses = events
    .filter((event) => event.type === 'analysis.created' && event.entity_id)
    .filter((event) => (seen.has(event.entity_id) ? false : (seen.add(event.entity_id), true)))
    .map((event) => ({ analysisId: event.entity_id, at: Date.parse(event.occurred_at) }))
    .sort((a, b) => a.at - b.at);

  const items: PrintItem[] = [];
  let next = 0;
  for (const message of ordered) {
    const written = Date.parse(message.created_at);
    while (next < analyses.length && analyses[next].at < written) {
      items.push({ kind: 'analysis', analysisId: analyses[next].analysisId });
      next += 1;
    }
    items.push({ kind: 'message', message });
  }
  for (; next < analyses.length; next += 1) items.push({ kind: 'analysis', analysisId: analyses[next].analysisId });
  return items;
}

/** A file name a person would keep: the session's title and the day, with nothing a file system dislikes.
 * A browser uses the page title as the default name of the PDF it saves. */
export function printTitle(title: string | null | undefined, day: string): string {
  const forbidden = '\\/:*?"<>|';
  const base = Array.from(title ?? '')
    .map((ch) => (ch.charCodeAt(0) < 32 || forbidden.includes(ch) ? ' ' : ch))
    .join('')
    .replace(/\s+/g, ' ')
    .trim()
    .slice(0, 80);
  return `ToxAgent - ${base || 'session'} - ${day}`;
}
