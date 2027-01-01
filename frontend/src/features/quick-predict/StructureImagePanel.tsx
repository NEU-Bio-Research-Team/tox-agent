import { useEffect, useRef, useState, type DragEvent } from 'react';
import { AlertCircle, CheckCircle2, ImagePlus, Loader2, UploadCloud } from 'lucide-react';
import { Button } from '../../shared/ui/button';
import { Callout } from '../../shared/ui/callout';
import { Input } from '../../shared/ui/input';
import { cn } from '../../shared/ui/utils';
import { recognizeStructure } from '../../shared/api/endpoints';
import { ApiError, type RecognizedStructure } from '../../shared/api/types';
import { errorMessage } from '../../shared/lib/labels';
import { MAX_IMAGE_BYTES, isAcceptedMimeType, type AcceptedMimeType } from '../composer/structureImage';

function readBase64(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      const result = reader.result;
      if (typeof result !== 'string') return reject(new Error('unreadable'));
      resolve(result.slice(result.indexOf(',') + 1));
    };
    reader.onerror = () => reject(new Error('unreadable'));
    reader.readAsDataURL(file);
  });
}

/**
 * The "Upload Image" tab. The production layout — drop zone, preview, an
 * explicit extract step — over this control plane's recognition endpoint.
 *
 * Recognition is a guess, so its result lands in a field the user can correct
 * before analysing, with the confidence the recogniser reported beside it.
 * Whether recognition exists at all is a fact about the deployment, read from
 * the capability inventory by the caller; when it does not, the tab says so
 * instead of offering an upload that can only fail.
 */
export function StructureImagePanel({
  available,
  smiles,
  onSmilesChange,
  disabled = false,
}: {
  available: boolean;
  smiles: string;
  onSmilesChange: (smiles: string) => void;
  disabled?: boolean;
}) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [file, setFile] = useState<(File & { type: AcceptedMimeType }) | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [dragActive, setDragActive] = useState(false);
  const [extracting, setExtracting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [recognized, setRecognized] = useState<RecognizedStructure | null>(null);

  useEffect(() => {
    if (!file) {
      setPreviewUrl(null);
      return;
    }
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  const locked = disabled || extracting || !available;

  const choose = (candidate: File | undefined) => {
    setError(null);
    setRecognized(null);
    if (!candidate) return;
    if (!isAcceptedMimeType(candidate.type)) {
      setError('Only PNG, JPEG or WebP images are supported.');
      return;
    }
    if (candidate.size > MAX_IMAGE_BYTES) {
      setError(`Image exceeds the limit ${(MAX_IMAGE_BYTES / 1_000_000).toFixed(0)}MB.`);
      return;
    }
    setFile(candidate as File & { type: AcceptedMimeType });
  };

  const onDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setDragActive(false);
    if (!locked) choose(event.dataTransfer.files?.[0]);
  };

  const extract = async () => {
    if (!file || locked) return;
    setExtracting(true);
    setError(null);
    setRecognized(null);
    try {
      const result = await recognizeStructure({ mime_type: file.type, data_base64: await readBase64(file) });
      setRecognized(result);
      onSmilesChange(result.canonical_smiles);
    } catch (err) {
      setError(err instanceof ApiError ? errorMessage(err.code, err.message) : 'Could not recognise the image.');
    } finally {
      setExtracting(false);
    }
  };

  return (
    <div className="space-y-3">
      {!available && (
        <Callout tone="neutral">Structure recognition from images is not enabled in this deployment. Enter a SMILES or draw the molecule.</Callout>
      )}

      <div
        onDragOver={(event) => {
          event.preventDefault();
          if (!locked) setDragActive(true);
        }}
        onDragLeave={() => setDragActive(false)}
        onDrop={onDrop}
        className={cn(
          'rounded-xl border-2 border-dashed p-6 transition-colors',
          dragActive ? 'border-brand bg-brand-soft' : 'border-line-strong bg-canvas-subtle',
          !available && 'opacity-60',
        )}
      >
        <input
          ref={inputRef}
          type="file"
          accept="image/png,image/jpeg,image/webp"
          className="hidden"
          aria-label="Structure image"
          disabled={locked}
          onChange={(event) => {
            choose(event.target.files?.[0]);
            event.target.value = '';
          }}
        />
        <div className="flex flex-col items-center gap-2 text-center">
          <UploadCloud className="size-8 text-link" />
          <p className="text-sm font-medium text-ink">Drag and drop a molecule image here</p>
          <p className="text-xs text-ink-secondary">PNG, JPG or WebP, up to 5MB</p>
          <Button type="button" variant="outline" onClick={() => inputRef.current?.click()} disabled={locked}>
            <ImagePlus />
            Choose an image
          </Button>
        </div>
      </div>

      {previewUrl && (
        <div className="overflow-hidden rounded-xl border border-line">
          <img src={previewUrl} alt="Uploaded molecule image" className="max-h-[280px] w-full bg-depiction object-contain" />
        </div>
      )}

      <div className="flex items-center gap-2">
        <Button type="button" onClick={() => void extract()} disabled={!file || locked}>
          {extracting ? (
            <>
              <Loader2 className="animate-spin" />
              Recognising…
            </>
          ) : (
            <>
              <CheckCircle2 />
              Extract SMILES from image
            </>
          )}
        </Button>
        {file && (
          <p className="min-w-0 truncate text-xs text-ink-secondary">{file.name}</p>
        )}
      </div>

      {error && (
        <Callout tone="danger" role="alert" icon={<AlertCircle />}>{error}</Callout>
      )}

      {recognized && (
        <div className="space-y-2 rounded-lg border border-line px-4 py-3 text-sm text-ink">
          <div className="flex items-center gap-2 font-medium">
            <CheckCircle2 className="size-4 text-success" />
            SMILES extracted
          </div>
          <p className="text-xs text-ink-secondary">
            {recognized.confidence != null
              ? `Confidence: ${(recognized.confidence * 100).toFixed(1)}%.`
              : 'The recogniser reported no confidence.'}{' '}
            Check the structure and correct the SMILES if needed. Recognition is only a guess.
          </p>
          <Input
            className="font-mono text-xs"
            value={smiles}
            onChange={(event) => onSmilesChange(event.target.value)}
            aria-label="Recognised SMILES (editable)"
            disabled={disabled}
            spellCheck={false}
          />
        </div>
      )}
    </div>
  );
}
