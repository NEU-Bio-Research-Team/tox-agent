import { ScanLine } from 'lucide-react';
import type { StructureRecognitionTextContent } from '../../../shared/api/types';
import { Button } from '../../../shared/ui/button';

export function StructureRecognitionCard({
  content,
  onUseSmiles,
}: {
  content: StructureRecognitionTextContent;
  /** Prefill only: the user retains the final edit and submit action. */
  onUseSmiles: (smiles: string) => void;
}) {
  const confidence = content.confidence === undefined ? null : Math.round(content.confidence * 100);

  return (
    <div
      className="my-2 max-w-lg rounded-xl border p-3"
      style={{ backgroundColor: 'var(--surface-muted)', borderColor: 'var(--line)' }}
    >
      <div className="flex items-center gap-2">
        <ScanLine className="h-4 w-4 shrink-0 text-link" />
        <h3 className="text-sm font-medium text-ink">
          Structure recognised from the image
        </h3>
      </div>
      <p className="mt-2 text-xs text-ink-secondary">
        Recognised SMILES
      </p>
      <code className="mt-1 block break-all rounded bg-black/10 px-2 py-1 font-mono text-xs text-ink">
        {content.smiles}
      </code>
      {content.canonical_smiles !== content.smiles && (
        <p className="mt-1 break-all font-mono text-xs text-ink-tertiary">
          Canonical: {content.canonical_smiles}
        </p>
      )}
      <p className="mt-2 text-xs text-ink-secondary">
        {confidence === null
          ? 'The OCR service gave no confidence for this recognition.'
          : `Recognition confidence: ${confidence}%`}
      </p>
      <p className="mt-1 text-xs text-ink-tertiary">
        This confidence reflects only the image recognition, not confidence in the toxicity prediction or a safety assessment.
      </p>
      <Button size="sm" variant="outline" className="mt-3" onClick={() => onUseSmiles(content.smiles)}>
        Edit the SMILES for a new analysis
      </Button>
    </div>
  );
}
