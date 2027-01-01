import { useState } from 'react';
import { CanvasMoleculeEditor, type CanvasEditorOnChangeMolecule } from 'react-ocl';
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from '../../shared/ui/dialog';
import { Button } from '../../shared/ui/button';

/**
 * A full 2D structure editor (atoms, bonds, templates, undo) rendered
 * entirely client-side by openchemlib's canvas editor — no backend call, no
 * new predictor endpoint. The SMILES it produces feeds the composer's
 * existing `smiles` field, so it rides the same submit path a pasted SMILES
 * string already does.
 */
export function StructureEditorDialog({
  open,
  onOpenChange,
  onConfirm,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  onConfirm: (smiles: string) => void;
}) {
  const [pendingSmiles, setPendingSmiles] = useState('');

  const handleChange = (event: CanvasEditorOnChangeMolecule) => {
    setPendingSmiles(event.getSmiles());
  };

  return (
    <Dialog
      open={open}
      onOpenChange={(next) => {
        if (!next) setPendingSmiles('');
        onOpenChange(next);
      }}
    >
      <DialogContent className="sm:max-w-2xl">
        <DialogHeader>
          <DialogTitle>Draw molecular structure</DialogTitle>
          <DialogDescription>
            Draw a 2D structure with the tool below, then use the generated SMILES to analyse.
          </DialogDescription>
        </DialogHeader>

        <div
          className="h-[420px] w-full overflow-hidden rounded-lg border"
          style={{ borderColor: 'var(--line)', backgroundColor: 'var(--depiction-bg)' }}
        >
          <CanvasMoleculeEditor width="100%" height="100%" onChange={handleChange} />
        </div>

        <p className="truncate font-mono text-xs text-ink-secondary">
          {pendingSmiles || 'No structure drawn yet.'}
        </p>

        <DialogFooter>
          <Button variant="outline" onClick={() => onOpenChange(false)}>
            Cancel
          </Button>
          <Button
            disabled={!pendingSmiles}
            onClick={() => {
              onConfirm(pendingSmiles);
              onOpenChange(false);
              setPendingSmiles('');
            }}
          >
            Use this structure
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
