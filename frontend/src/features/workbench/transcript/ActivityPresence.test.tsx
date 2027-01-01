import { render, screen } from '@testing-library/react';
import { MemoryRouter } from 'react-router';
import { describe, expect, it } from 'vitest';
import { ActivityPresence } from './ActivityPresence';

describe('ActivityPresence', () => {
  it('keeps repeated semantic work behind one compact progress line', () => {
    render(
      <MemoryRouter>
        <ActivityPresence
          status="running"
          tools={[]}
          activities={[
            { activity_id: 'a1', phase: 'retrieval', kind: 'literature_search', label_key: 'activity.searching_literature', status: 'completed' },
            { activity_id: 'a2', phase: 'retrieval', kind: 'literature_search', label_key: 'activity.searching_literature', status: 'started' },
          ]}
        />
      </MemoryRouter>,
    );

    expect(screen.getByText('Searching for related studies…')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: '2 activities' })).toBeInTheDocument();
    expect(screen.queryByText('search_toxicology_evidence')).toBeNull();
  });

  it('names the independent-evidence check in words, from the activity key or from the tool name', () => {
    const { unmount } = render(
      <MemoryRouter>
        <ActivityPresence
          status="running"
          tools={[]}
          activities={[
            { activity_id: 'a1', phase: 'retrieval', kind: 'independent_evidence', label_key: 'activity.checking_independent_evidence', status: 'started' },
          ]}
        />
      </MemoryRouter>,
    );
    expect(screen.getByText('Cross-checking with independent evidence…')).toBeInTheDocument();
    unmount();
    // Before the server's activity event arrives only the tool name is known.
    render(
      <MemoryRouter>
        <ActivityPresence
          status="running"
          tools={[{ tool_call_id: 'c1', tool_name: 'assess_prediction_standing', status: 'running' } as never]}
          activities={[]}
        />
      </MemoryRouter>,
    );
    expect(screen.getByText('Cross-checking with independent evidence…')).toBeInTheDocument();
    expect(screen.queryByText('assess_prediction_standing')).toBeNull();
  });
});
