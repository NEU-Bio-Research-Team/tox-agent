import { describe, expect, it } from 'vitest';
import type { Message } from '../../../shared/api/types';
import { buildPrintItems, printTitle } from './printModel';

function message(sequence: number, role: Message['role'], at: string): Message {
  return { message_id: `msg_${sequence}`, sequence, role, parts: [], created_at: at } as unknown as Message;
}
const event = (id: string, at: string, type = 'analysis.created') => ({ type, entity_id: id, occurred_at: at });

describe('buildPrintItems', () => {
  it('puts an analysis right after the message that asked for it', () => {
    const items = buildPrintItems(
      [message(1, 'user', '2026-12-28T10:00:00Z'), message(2, 'user', '2026-12-28T10:05:00Z'), message(3, 'assistant', '2026-12-28T10:06:00Z')],
      [event('ana_a', '2026-12-28T10:00:30Z')],
    );
    expect(items.map((i) => (i.kind === 'analysis' ? i.analysisId : i.message.sequence))).toEqual([1, 'ana_a', 2, 3]);
  });

  it('keeps several analyses in the order they ran, and one that has no message after it at the end', () => {
    const items = buildPrintItems(
      [message(1, 'user', '2026-12-28T10:00:00Z'), message(2, 'user', '2026-12-28T11:00:00Z')],
      [event('ana_b', '2026-12-28T11:00:20Z'), event('ana_a', '2026-12-28T10:00:20Z')],
    );
    expect(items.map((i) => (i.kind === 'analysis' ? i.analysisId : i.message.sequence))).toEqual([1, 'ana_a', 2, 'ana_b']);
  });

  it('counts an analysis once and ignores other events and system events', () => {
    const items = buildPrintItems(
      [message(1, 'user', '2026-12-28T10:00:00Z'), message(2, 'system_event', '2026-12-28T10:00:10Z'), message(3, 'assistant', '2026-12-28T10:09:00Z')],
      [event('ana_a', '2026-12-28T10:00:20Z'), event('ana_a', '2026-12-28T10:00:21Z'), event('x', '2026-12-28T10:00:22Z', 'tool.started')],
    );
    expect(items.map((i) => (i.kind === 'analysis' ? i.analysisId : i.message.role))).toEqual(['user', 'ana_a', 'assistant']);
  });

  it('is empty for an empty session', () => {
    expect(buildPrintItems([], [])).toEqual([]);
  });
});

describe('printTitle', () => {
  it('makes a name a file system accepts and a person recognises', () => {
    expect(printTitle('HERG analysis: sotalol / "question 2"?', '2026-12-29')).toBe('ToxAgent - HERG analysis sotalol question 2 - 2026-12-29');
  });

  it('has a name for a session with no title', () => {
    expect(printTitle(null, '2026-12-29')).toBe('ToxAgent - session - 2026-12-29');
    expect(printTitle('   ', '2026-12-29')).toBe('ToxAgent - session - 2026-12-29');
  });
});
