import { RefreshCw } from 'lucide-react';
import type { RecoveryBanner as RecoveryBannerData } from '../hooks/useSessionEvents';

export function RecoveryBanner({ banner }: { banner: RecoveryBannerData }) {
  return (
    <div
      className="my-2 flex items-start gap-2 rounded-lg border p-3 text-xs"
      style={{ borderColor: 'var(--warning)', backgroundColor: 'var(--surface-muted)' }}
    >
      <RefreshCw className="mt-0.5 h-3.5 w-3.5 shrink-0 text-warning" />
      <span style={{ color: 'var(--ink-secondary)' }}>
        The runtime lost connection mid-turn (run <code className="font-mono">{banner.originalRunId.slice(0, 12)}…</code>). A recovery run was created <code className="font-mono">{banner.recoveryRunId.slice(0, 12)}…</code> — the original run stays unchanged in the history, and no text is silently appended to it.
      </span>
    </div>
  );
}
