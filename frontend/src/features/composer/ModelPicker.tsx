import { useState } from 'react';
import { Check, ChevronDown, Cpu } from 'lucide-react';
import { Popover, PopoverContent, PopoverTrigger } from '../../shared/ui/popover';

// The chat's model picker. The workspace names the models and pays for them
// (ADR 0015); a session picks one. With a single model there is nothing to
// pick, and the control only says which model answers.

export function ModelPicker({
  models,
  value,
  providerName,
  loading,
  onChoose,
  disabled,
}: {
  models: string[];
  /** The model the next run uses; `null` when this deployment has no agent. */
  value: string | null;
  providerName: string | null;
  loading?: boolean;
  onChoose: (modelId: string) => void;
  disabled?: boolean;
}) {
  const [open, setOpen] = useState(false);
  const label = value ?? (loading ? 'Loading…' : 'No agent');

  return (
    <Popover open={open} onOpenChange={setOpen}>
      <PopoverTrigger asChild>
        <button
          type="button"
          disabled={disabled || !value}
          aria-label={`AI model: ${label}`}
          className="group flex h-8 max-w-[240px] items-center gap-1.5 rounded-full border px-2.5 text-xs transition-colors hover:bg-[var(--surface-hover)] disabled:opacity-50"
          style={{ borderColor: 'var(--line)', color: 'var(--ink-secondary)' }}
        >
          <Cpu className="h-3.5 w-3.5 shrink-0" />
          <span className="truncate font-medium text-ink">{label}</span>
          <ChevronDown className="h-3 w-3 shrink-0 transition-transform group-data-[state=open]:rotate-180" />
        </button>
      </PopoverTrigger>
      <PopoverContent align="start" side="top" sideOffset={8} className="w-[320px] overflow-hidden p-0">
        <div role="listbox" aria-label="Available models" className="max-h-[320px] overflow-y-auto overscroll-contain py-1">
          {models.map((model) => (
            <button
              key={model}
              type="button"
              role="option"
              aria-selected={model === value}
              onClick={() => {
                onChoose(model);
                setOpen(false);
              }}
              className="flex w-full items-center gap-2 px-3 py-1.5 text-left transition-colors hover:bg-[var(--surface-hover)]"
            >
              <span className="min-w-0 flex-1 truncate font-mono text-13">{model}</span>
              {model === value ? <Check className="h-4 w-4 shrink-0" style={{ color: 'var(--purple-600)' }} /> : null}
            </button>
          ))}
        </div>
        <p className="border-t px-3 py-2 text-2xs leading-relaxed text-ink-tertiary">
          The question and structure you send to the agent are forwarded to {providerName ?? 'the model provider'} using the system's key.
        </p>
      </PopoverContent>
    </Popover>
  );
}
