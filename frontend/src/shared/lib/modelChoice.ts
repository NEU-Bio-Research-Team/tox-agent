/**
 * Which of the workspace's models a session starts on.
 *
 * Its own saved pick while the workspace still offers it; otherwise the user's
 * last pick; otherwise `null`, which the server reads as the default.
 */
export function choiceForSession({
  saved,
  lastChoice,
  models,
}: {
  saved: string | null;
  lastChoice: string | null;
  models: string[];
}): string | null {
  if (saved && models.includes(saved)) return saved;
  if (lastChoice && models.includes(lastChoice)) return lastChoice;
  return null;
}

/** The provider's name as a person writes it. */
export function providerDisplayName(providerId: string | null): string | null {
  if (!providerId) return null;
  return {
    openrouter: 'OpenRouter',
    openai: 'OpenAI',
    anthropic: 'Anthropic',
    google: 'Google',
    openai_compatible: 'máy chủ model do đơn vị vận hành cấu hình',
  }[providerId] ?? providerId;
}
