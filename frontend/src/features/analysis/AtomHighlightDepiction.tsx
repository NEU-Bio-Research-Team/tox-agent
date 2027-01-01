import { MoleculeDepiction } from './MoleculeDepiction';

const ATOM_ORDER_VERSION = 'rdkit-output-order-v1';

/** A single-hue sequential ramp keyed to magnitude only (D-XAI-7). No
 * red/green, no toxic/safe colour coding. Alpha ∝ relative_importance / max.
 * These bars say how large a contribution is, never which way it pushed: direction
 * is in the structure drawing above them (signed, with +/- notes and a legend,
 * XAI-02), and the two are meant to be read together. */
function rampAlpha(value: number, max: number): number {
  if (max <= 0) return 0;
  return 0.12 + 0.78 * Math.min(1, value / max);
}

export interface AtomHighlightAtom {
  atom_index: number;
  symbol: string;
  relative_importance: number;
}

export interface AtomHighlightBond {
  bond_index: number;
  begin_atom_index: number;
  end_atom_index: number;
  relative_importance: number;
  display_importance?: number;
  source: 'explicit_token' | 'adjacent_atom_derived';
}

/**
 * PR-C3 spike outcome: `smiles-drawer`'s `highlight_atoms` keys off SMILES
 * atom-map classes (`[C:1]`), not positional atom index, so it cannot align to
 * the `atom_index` contract (D-XAI-4) without rewriting the string the panel is
 * required to depict. So the depiction stays the plain 2D structure and the
 * per-atom attribution is shown as a ranked magnitude bar list beside it —
 * which is index-exact by construction. `atom_order_version` is still checked:
 * a mismatch means even the bar list's indices are untrustworthy.
 */
export function AtomHighlightDepiction({
  smiles,
  atomOrderVersion,
  atoms,
  bonds = [],
  depictionSvg,
  size = 220,
  topK = 8,
}: {
  /** MUST be `canonical_smiles` from the explain response. */
  smiles: string;
  atomOrderVersion: string | null;
  atoms: AtomHighlightAtom[];
  bonds?: AtomHighlightBond[];
  /** Sanitized server-rendered RDKit SVG. Numeric atoms/bonds remain source of truth. */
  depictionSvg?: string | null;
  size?: number;
  topK?: number;
}) {
  const aligned = atomOrderVersion === ATOM_ORDER_VERSION;
  const ranked = [...atoms]
    .sort((a, b) => b.relative_importance - a.relative_importance)
    .slice(0, topK);
  const max = ranked.length > 0 ? ranked[0].relative_importance : 0;

  return (
    <div className="space-y-3">
      <div className="flex justify-center rounded-xl bg-white p-2">
        {depictionSvg ? (
          <img className="max-w-full" style={{ width: size, height: Math.round(size * .68) }} src={`data:image/svg+xml;charset=utf-8,${encodeURIComponent(depictionSvg)}`} alt={`Structure ${smiles} with atom and bond attribution`} />
        ) : <MoleculeDepiction smiles={smiles} size={size} />}
      </div>

      {!aligned ? (
        <p className="text-xs text-warning">
          Could not align attribution to atoms for this atom-order version ({atomOrderVersion ?? 'unknown'}); showing only the structure and the token list.
        </p>
      ) : (
        <>
          <ul className="space-y-1">
            {ranked.map((atom) => (
            <li key={atom.atom_index} className="flex items-center gap-2 text-xs">
              <span
                className="w-14 shrink-0 font-mono"
                style={{ color: 'var(--ink-secondary)' }}
              >
                {atom.symbol}
                <span style={{ color: 'var(--ink-tertiary)' }}>#{atom.atom_index}</span>
              </span>
              <span className="relative h-3 flex-1 overflow-hidden rounded bg-surface-muted">
                <span
                  className="absolute inset-y-0 left-0 rounded"
                  style={{
                    width: `${Math.max(2, (atom.relative_importance / (max || 1)) * 100)}%`,
                    backgroundColor: 'var(--brand)',
                    opacity: rampAlpha(atom.relative_importance, max),
                  }}
                />
              </span>
              <span className="w-12 shrink-0 text-right font-mono text-ink-tertiary">
                {(atom.relative_importance * 100).toFixed(1)}%
              </span>
            </li>
            ))}
          </ul>
          {bonds.length > 0 && <p className="text-xs text-ink-secondary">
            Bonds: {bonds.filter((bond) => bond.source === 'explicit_token').length} assigned directly from a token; the remaining bonds use a display colour inferred from adjacent atoms.
          </p>}
        </>
      )}
    </div>
  );
}
