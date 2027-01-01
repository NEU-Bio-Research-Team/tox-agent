import { useEffect, useRef, useState, type FormEvent } from 'react';
import { ExternalLink, Loader2, Search } from 'lucide-react';
import { Button } from '../../shared/ui/button';
import { Input } from '../../shared/ui/input';
import { resolveCompoundName } from '../../shared/api/endpoints';
import { ApiError, type CompoundCandidate, type CompoundNameResult } from '../../shared/api/types';

const CAUTION_LABEL: Record<CompoundCandidate['caution_codes'][number], string> = {
  charged: 'ion (charged)',
  multi_component: 'multi-component (salt or mixture)',
  very_small: 'very small (no more than 3 heavy atoms)',
};

type Phase =
  | { kind: 'idle' }
  | { kind: 'loading' }
  | { kind: 'done'; result: CompoundNameResult }
  | { kind: 'error'; message: string };

function describeFailure(error: unknown): string {
  if (error instanceof ApiError) {
    if (error.code === 'capability_unavailable') return 'Name-based structure lookup is not enabled in this deployment.';
    if (error.code === 'invalid_request') {
      return 'Enter only a substance name. If you have a SMILES, enter it in the SMILES box.';
    }
    if (error.status === 429) return 'Too many lookup requests. Try again in a few seconds.';
  }
  return 'Lookup failed right now. Try again later.';
}

/**
 * Name → the structures PubChem holds under it, for a person to choose from.
 *
 * Two-step by design, like image recognition: this only *offers* structures. A name does not
 * say which one is meant ("xyanua" is an ion, a gas and two salts), so every record is listed
 * with its formula and SMILES and the person picks one into the SMILES field, edits it if
 * they wish, and sends it as usual. Nothing leaves the browser until the button is pressed,
 * and only the name does; the line under the field says so.
 */
export function CompoundNameLookup({
  initialName = '',
  onUseSmiles,
}: {
  initialName?: string;
  /** Prefill only: the user keeps the final edit and the send. */
  onUseSmiles: (smiles: string) => void;
}) {
  const [name, setName] = useState(initialName);
  const [phase, setPhase] = useState<Phase>({ kind: 'idle' });
  const [chosen, setChosen] = useState<number | null>(null);
  const current = useRef(0);

  useEffect(() => () => { current.current += 1; }, []);

  const search = async (event?: FormEvent) => {
    event?.preventDefault();
    const typed = name.trim();
    if (!typed || phase.kind === 'loading') return;
    const ticket = ++current.current;
    setPhase({ kind: 'loading' });
    setChosen(null);
    try {
      const result = await resolveCompoundName(typed);
      if (ticket === current.current) setPhase({ kind: 'done', result });
    } catch (error) {
      if (ticket === current.current) setPhase({ kind: 'error', message: describeFailure(error) });
    }
  };

  return (
    <div className="mt-3 border-t pt-3" style={{ borderColor: 'var(--line)' }}>
      <form onSubmit={search} className="flex flex-wrap items-center gap-2">
        <label className="sr-only" htmlFor="compound-name-lookup">Substance name</label>
        <Input
          id="compound-name-lookup"
          value={name}
          onChange={(event) => setName(event.target.value)}
          placeholder="Substance name, e.g. paracetamol or cyanide"
          maxLength={100}
          className="h-8 min-w-0 flex-1 text-sm"
        />
        <Button type="submit" size="sm" variant="outline" disabled={!name.trim() || phase.kind === 'loading'}>
          {phase.kind === 'loading'
            ? <Loader2 className="mr-1 h-3.5 w-3.5 animate-spin" />
            : <Search className="mr-1 h-3.5 w-3.5" />}
          Search PubChem
        </Button>
      </form>
      <p className="mt-1 text-xs text-ink-tertiary">
        Only the substance name is sent to PubChem (NIH). No SMILES or conversation content is sent.
      </p>

      {phase.kind === 'error' && <p role="alert" className="mt-2 text-sm text-danger-ink">{phase.message}</p>}

      {phase.kind === 'done' && <Outcome result={phase.result} chosen={chosen} onChoose={(candidate) => {
        setChosen(candidate.cid);
        onUseSmiles(candidate.smiles);
      }} />}
    </div>
  );
}

function Outcome({
  result,
  chosen,
  onChoose,
}: {
  result: CompoundNameResult;
  chosen: number | null;
  onChoose: (candidate: CompoundCandidate) => void;
}) {
  if (result.status === 'unavailable') {
    return (
      <p role="status" className="mt-2 text-sm text-ink-secondary">
        PubChem could not be reached. It is unknown whether this substance exists; try again later.
      </p>
    );
  }
  if (result.status === 'not_found') {
    return (
      <p role="status" className="mt-2 text-sm text-ink-secondary">
        PubChem has no record for «{result.query}». Try the English name or the IUPAC name, or enter a SMILES.
      </p>
    );
  }
  const searchedAs = result.terms.filter((term) => term.toLowerCase() !== result.query.toLowerCase());
  return (
    <div className="mt-2">
      <p className="text-sm text-ink">
        Found {result.candidates.length} structures for «{result.query}»
        {searchedAs.length > 0 && <span className="text-ink-secondary"> (searched: {result.terms.join(', ')})</span>}.
        {' '}Check, then choose the substance you actually want to analyse.
      </p>
      <ul className="mt-2 space-y-2">
        {result.candidates.map((candidate) => (
          <li
            key={candidate.cid}
            className="rounded-lg border p-2"
            style={{ borderColor: 'var(--line)', backgroundColor: 'var(--surface)' }}
          >
            <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1">
              <span className="text-sm font-medium text-ink">
                {candidate.name ?? 'PubChem lists no name for this record'}
              </span>
              <a
                href={candidate.canonical_url}
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-1 text-xs text-link"
              >
                PubChem CID {candidate.cid}
                <ExternalLink className="h-3 w-3" aria-hidden />
              </a>
            </div>
            <p className="mt-0.5 text-xs text-ink-secondary">
              {[candidate.formula, candidate.molecular_weight == null ? null : `${candidate.molecular_weight} g/mol`]
                .filter(Boolean).join(' · ')}
              {candidate.matched_term.toLowerCase() !== result.query.toLowerCase() && ` · matched by “${candidate.matched_term}”`}
            </p>
            <code className="mt-1 block break-all rounded bg-black/10 px-2 py-1 font-mono text-xs text-ink">
              {candidate.smiles}
            </code>
            {candidate.caution_codes.length > 0 && (
              <p className="mt-1 text-xs text-warning-ink">
                Note: {candidate.caution_codes.map((code) => CAUTION_LABEL[code]).join('; ')}. The model may not apply to this form.
              </p>
            )}
            <Button
              size="sm"
              variant={chosen === candidate.cid ? 'default' : 'outline'}
              className="mt-2"
              aria-label={`Use structure ${candidate.name ?? `CID ${candidate.cid}`}`}
              onClick={() => onChoose(candidate)}
            >
              {chosen === candidate.cid ? 'Added to the SMILES box' : 'Use this structure'}
            </Button>
          </li>
        ))}
      </ul>
      {result.not_found.length > 0 && (
        <p className="mt-2 text-xs text-ink-tertiary">PubChem has no record for: {result.not_found.join(', ')}.</p>
      )}
      {result.truncated && (
        <p className="mt-1 text-xs text-ink-tertiary">There are more records. Type a more specific name to narrow them.</p>
      )}
      <p className="mt-2 text-xs text-ink-tertiary">
        Structures are taken verbatim from PubChem, not guessed by the model. After you choose, you still review and send as usual.
      </p>
    </div>
  );
}
