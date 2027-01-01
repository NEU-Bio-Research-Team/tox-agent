import { useEffect, useState, type ReactNode } from 'react';
import { Link, useNavigate } from 'react-router';
import { ExternalLink } from 'lucide-react';
import { WorkspacePage } from '../../app/shell/WorkspacePage';
import { ReleaseNotesModal } from '../../app/shell/ReleaseNotesModal';
import { APP_COMMIT, APP_VERSION, BUILD_TIME_LABEL } from '../../app/build-info';
import { FEEDBACK_URL, REPO_URL } from '../../app/links';
import { Button } from '../../shared/ui/button';
import { DataList, DataRow } from '../../shared/ui/data-row';
import { PageHeader } from '../../shared/ui/page-header';
import { Segmented } from '../../shared/ui/segmented';
import { StatusPill } from '../../shared/ui/status-pill';
import { Switch } from '../../shared/ui/switch';
import { cn } from '../../shared/ui/utils';
import { getToken, API_BASE_URL } from '../../shared/api/client';
import { queryClient as sharedQueryClient } from '../../shared/lib/queryClient';
import { applyTheme, getTheme, type Theme } from '../../shared/lib/theme';
import { scrollToSection, useActiveSection } from '../../shared/hooks/useActiveSection';
import { signOut } from '../auth/firebaseAuth';
import { getDeveloperModeEnabled, getExpertModeEnabled, setDeveloperModeEnabled, setExpertModeEnabled } from '../../shared/lib/preferences';
import { getHealthReady, listWorkspaceModels, type HealthReady, type WorkspaceModels } from '../../shared/api/endpoints';
import { providerDisplayName } from '../../shared/lib/modelChoice';

const SECTIONS = [
  { id: 'ai', label: 'AI model' },
  { id: 'account', label: 'Account' },
  { id: 'display', label: 'Display' },
  { id: 'advanced', label: 'Advanced' },
  { id: 'about', label: 'About this release' },
] as const;

function Section({ id, title, description, children }: { id: string; title: string; description?: ReactNode; children: ReactNode }) {
  return (
    <section id={id} aria-labelledby={`${id}-title`} className="scroll-mt-6 space-y-4">
      <div className="space-y-1.5">
        <h2 id={`${id}-title`} className="text-xl font-semibold tracking-tight text-ink">{title}</h2>
        {description ? <p className="max-w-[64ch] text-sm leading-relaxed text-ink-secondary">{description}</p> : null}
      </div>
      {children}
    </section>
  );
}

function controlPlaneStatus(health: HealthReady | null) {
  if (!health) return <StatusPill tone="neutral">Could not read the status</StatusPill>;
  if (!health.ready) return <StatusPill tone="warning" dot>Not ready</StatusPill>;
  const mode = health.mode === 'agent_enabled' ? 'agent mode' : health.mode === 'predictor_only' ? 'predictor only' : null;
  return <StatusPill tone="success" dot>{mode ? `Ready · ${mode}` : 'Ready'}</StatusPill>;
}

/**
 * Settings (plan section 6.4): a section list on the left and label-left,
 * control-right rows. The first section says which model answers and where a
 * question is sent; there is nothing to configure in it. Version, build and
 * release notes moved here from the old navigation bar.
 */
export function SettingsPage() {
  const navigate = useNavigate();
  const [expertMode, setExpertMode] = useState(getExpertModeEnabled());
  const [developerMode, setDeveloperMode] = useState(getDeveloperModeEnabled());
  const [theme, setTheme] = useState<Theme>(() => getTheme());
  const [health, setHealth] = useState<HealthReady | null>(null);
  const [notesOpen, setNotesOpen] = useState(false);
  const [models, setModels] = useState<WorkspaceModels | null>(null);
  const [active, setActive] = useActiveSection(SECTIONS.map((section) => section.id));

  useEffect(() => { void getHealthReady().then(setHealth).catch(() => setHealth(null)); }, []);
  useEffect(() => { void listWorkspaceModels().then(setModels).catch(() => setModels(null)); }, []);

  const disconnect = () => {
    signOut();
    sharedQueryClient.clear();
    navigate('/');
  };

  return (
    <WorkspacePage title="Settings" width="page">
      <PageHeader title="Settings" description="AI model, account and how ToxAgent is displayed." />

      <div className="flex flex-wrap items-start gap-x-10 gap-y-6">
        <nav aria-label="Settings sections" className="flex w-full shrink-0 gap-1 overflow-x-auto md:sticky md:top-2 md:w-[200px] md:flex-col md:gap-0.5 md:overflow-visible">
          {SECTIONS.map((section) => (
            <a
              key={section.id}
              href={`#${section.id}`}
              aria-current={active === section.id ? 'true' : undefined}
              onClick={(event) => {
                event.preventDefault();
                scrollToSection(section.id, setActive);
              }}
              className={cn(
                'flex h-9 shrink-0 items-center rounded-[10px] px-3 text-sm transition-colors',
                active === section.id ? 'bg-brand-soft-strong font-semibold text-brand-ink' : 'text-ink-secondary hover:bg-surface-muted hover:text-ink',
              )}
            >
              {section.label}
            </a>
          ))}
        </nav>

        <div className="flex min-w-0 max-w-3xl flex-[1_1_520px] flex-col gap-12">
          <Section
            id="ai"
            title="AI model"
            description={<>The agent runs on a model configured by the operator. The question and structure you send to the agent are forwarded to that provider. <Link to="/docs/ai-model" className="underline">See more</Link></>}
          >
            <DataList>
              <DataRow title="Provider" description="Where your questions are sent.">
                <span className="text-sm text-ink">
                  {models?.available ? providerDisplayName(models.provider_id) : 'No agent on this server'}
                </span>
              </DataRow>
              <DataRow title="Default model" description="Change it per conversation right in the chat box.">
                <code className="font-mono text-13 text-ink">{models?.default_model_id ?? '—'}</code>
              </DataRow>
            </DataList>
          </Section>

          <Section id="account" title="Account" description="The connection between this browser and the ToxAgent server.">
            <DataList>
              <DataRow title="Control plane" description="The server this interface is calling.">
                <code className="font-mono text-13 text-ink">{API_BASE_URL || 'same origin'}</code>
                {controlPlaneStatus(health)}
              </DataRow>
              <DataRow title="Access token" description="Sign-in token, saved in this browser.">
                <code className="font-mono text-sm tracking-widest text-ink">{getToken() ? '••••••••' : 'not connected'}</code>
              </DataRow>
              <DataRow title="Disconnect" description="Remove the token from this browser. Your sessions are still stored on the server.">
                <Button variant="outline" className="border-danger-border text-danger hover:bg-danger-soft hover:text-danger" onClick={disconnect}>
                  Disconnect
                </Button>
              </DataRow>
            </DataList>
          </Section>

          <Section id="display" title="Display">
            <DataList>
              <DataRow title="Appearance" description="Light or dark. Saved in this browser.">
                <Segmented<Theme>
                  label="Appearance"
                  value={theme}
                  onValueChange={(next) => {
                    applyTheme(next);
                    setTheme(next);
                  }}
                  options={[
                    { value: 'light', label: 'Light' },
                    { value: 'dark', label: 'Dark' },
                  ]}
                />
              </DataRow>
            </DataList>
          </Section>

          <Section id="advanced" title="Advanced" description="For people who need to see the agent's detailed trail.">
            <DataList>
              <DataRow
                titleId="developer-mode-label"
                title="Show Run Details"
                description="Shows trace, runtime, usage and raw event links in each run. Tool traces are not put into the normal transcript."
              >
                <Switch
                  id="developer-mode"
                  aria-labelledby="developer-mode-label"
                  checked={developerMode}
                  onCheckedChange={(checked) => { setDeveloperMode(checked); setDeveloperModeEnabled(checked); }}
                />
              </DataRow>
              <DataRow
                titleId="expert-mode-label"
                title="Expert mode: threshold override"
                description={<>Only shows the control. The backend still refuses (403) if your token has no role <code className="font-mono text-xs">expert</code>, so turning it on here does not grant access by itself.</>}
              >
                <Switch
                  id="expert-mode"
                  aria-labelledby="expert-mode-label"
                  checked={expertMode}
                  onCheckedChange={(checked) => { setExpertMode(checked); setExpertModeEnabled(checked); }}
                />
              </DataRow>
            </DataList>
          </Section>

          <Section id="about" title="About this release">
            <DataList>
              <DataRow title="Version" description="The version running in this browser.">
                <span className="flex items-center gap-2 font-mono text-13 text-ink">
                  v{APP_VERSION} · {APP_COMMIT}
                  <StatusPill tone="brand" className="uppercase tracking-wide">Beta</StatusPill>
                </span>
              </DataRow>
              <DataRow title="Build time">
                <span className="font-mono text-13 text-ink">{BUILD_TIME_LABEL}</span>
              </DataRow>
              <DataRow title="Release notes" description="What changed in this release.">
                <Button variant="outline" onClick={() => setNotesOpen(true)}>View notes</Button>
              </DataRow>
              <DataRow title="Feedback and source code">
                <Button asChild variant="outline" className="gap-1.5">
                  <a href={FEEDBACK_URL} target="_blank" rel="noopener noreferrer">Feedback <ExternalLink /></a>
                </Button>
                <Button asChild variant="outline" className="gap-1.5">
                  <a href={REPO_URL} target="_blank" rel="noopener noreferrer">GitHub <ExternalLink /></a>
                </Button>
              </DataRow>
            </DataList>
          </Section>
        </div>
      </div>

      <ReleaseNotesModal open={notesOpen} onOpenChange={setNotesOpen} />
    </WorkspacePage>
  );
}
