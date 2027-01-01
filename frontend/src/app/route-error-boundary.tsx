import { isRouteErrorResponse, useRouteError } from 'react-router';
import { Button } from '../shared/ui/button';
import { Logo } from '../shared/ui/logo';

function describeError(error: unknown): { title: string; detail: string; status?: string } {
  if (isRouteErrorResponse(error)) {
    return {
      title: 'Could not load the page',
      status: `${error.status} ${error.statusText}`.trim(),
      detail: typeof error.data === 'string' ? error.data : 'An unexpected routing error occurred.',
    };
  }
  if (error instanceof Error) {
    return { title: 'Application error', detail: error.message || 'An unexpected error occurred.' };
  }
  return { title: 'Application error', detail: 'An unknown error occurred.' };
}

export function RouteErrorBoundary() {
  const description = describeError(useRouteError());

  return (
    <div className="flex min-h-screen items-center justify-center bg-canvas-subtle px-6 py-12">
      <main className="w-full max-w-md space-y-6">
        <Logo withWordmark />
        <section className="space-y-4 rounded-xl border border-line bg-card p-6">
          <h1 className="text-2xl font-bold text-ink">{description.title}</h1>
          {description.status ? <p className="text-sm font-semibold text-danger">{description.status}</p> : null}
          <p className="text-sm text-ink-secondary">{description.detail}</p>
          <div className="flex flex-wrap gap-3">
            <Button type="button" onClick={() => window.location.reload()}>
              Reload page
            </Button>
            <Button type="button" variant="outline" onClick={() => { window.location.href = '/sessions'; }}>
              Back to sessions
            </Button>
          </div>
        </section>
      </main>
    </div>
  );
}
