import type { ClarificationTextContent } from '../../../shared/api/types';
import { Button } from '../../../shared/ui/button';
import { CompoundNameLookup } from '../../compound-lookup/CompoundNameLookup';

/** Every option the router can send is a UI action, never literal text to
 * resend as a chat message — sending the raw option string back (the
 * previous behavior) produced the exact same clarification again, since the
 * backend never treated "submit_smiles" as anything but ordinary prose. */
const OPTION_LABEL: Record<string, string> = {
  submit_smiles: 'Enter SMILES',
};

/** The two questions that are waiting for a structure. A name can answer them, once a person
 * has looked it up and chosen among the records PubChem holds under it. */
const ASKS_FOR_A_STRUCTURE = new Set(['molecule_missing', 'smiles_missing']);

export function ClarificationCard({
  content,
  onAction,
  onUseSmiles,
}: {
  content: ClarificationTextContent;
  onAction: (action: string) => void;
  /** Prefill only: the user keeps the final edit and the send. */
  onUseSmiles?: (smiles: string) => void;
}) {
  // `out_of_scope` and `capability_unavailable` both carry their text in
  // `.message`; an ordinary clarification carries it in `.question`. OCR
  // messages are rendered locally because the transport-safe backend text is
  // English today, while the UI must distinguish an unavailable deployment
  // capability from an image that simply could not be recognised.
  const code = content.code;
  const capability = content.capability;
  const reason = content.reason;
  const text =
    code === 'capability_unavailable' && capability === 'structure_recognition'
      ? 'The image structure-recognition service is not enabled in this environment. Use a SMILES or draw the structure to analyse right away.'
      : code === 'structure_recognition_failed' && reason === 'service_unavailable'
        ? 'The structure recognition service is currently unreachable. Try again later, or enter a SMILES directly.'
        : code === 'structure_recognition_failed' && reason === 'no_structure_detected'
          ? 'No chemical structure could be recognised in the image. Use a clearer image, or enter a SMILES directly.'
          : code === 'structure_recognition_failed' && reason === 'attachment_unavailable'
            ? 'The uploaded image is no longer available for recognition. Upload the image again or enter a SMILES directly.'
            : content.message || content.question;

  return (
    <div className="my-2 max-w-lg rounded-xl border p-3 bg-brand-soft-strong">
      <p className="text-sm text-ink">
        {text}
      </p>
      {content.options && content.options.length > 0 && (
        <div className="mt-2 flex flex-wrap gap-2">
          {content.options.map((option) => (
            <Button key={option} size="sm" variant="outline" onClick={() => onAction(option)}>
              {OPTION_LABEL[option] ?? option}
            </Button>
          ))}
        </div>
      )}
      {onUseSmiles && ASKS_FOR_A_STRUCTURE.has(code) && (
        <CompoundNameLookup initialName={content.name_hint ?? ''} onUseSmiles={onUseSmiles} />
      )}
    </div>
  );
}
