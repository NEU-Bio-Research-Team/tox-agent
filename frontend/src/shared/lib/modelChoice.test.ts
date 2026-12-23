import { describe, expect, it } from 'vitest';
import { choiceForSession, providerDisplayName } from './modelChoice';

const models = ['a', 'b'];

describe('choiceForSession', () => {
  it("keeps the session's own pick while it is offered", () => {
    expect(choiceForSession({ saved: 'b', lastChoice: 'a', models })).toBe('b');
  });

  it('falls back to the last pick, then to the default', () => {
    expect(choiceForSession({ saved: 'gone', lastChoice: 'a', models })).toBe('a');
    expect(choiceForSession({ saved: null, lastChoice: 'gone', models })).toBeNull();
  });
});

describe('providerDisplayName', () => {
  it('names a known provider and keeps an unknown id', () => {
    expect(providerDisplayName('openrouter')).toBe('OpenRouter');
    expect(providerDisplayName('other')).toBe('other');
    expect(providerDisplayName(null)).toBeNull();
  });
});
