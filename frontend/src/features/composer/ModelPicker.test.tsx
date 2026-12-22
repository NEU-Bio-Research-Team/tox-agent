import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { ModelPicker } from './ModelPicker';

afterEach(cleanup);

const MODELS = ['vendor/default', 'vendor/other'];

describe('ModelPicker', () => {
  it('lists the workspace models, marks the one in use and says where data goes', () => {
    render(<ModelPicker models={MODELS} value="vendor/default" providerName="OpenRouter" onChoose={vi.fn()} />);
    fireEvent.click(screen.getByRole('button', { name: /Model AI: vendor\/default/ }));
    expect(screen.getByRole('option', { name: /vendor\/default/ }).getAttribute('aria-selected')).toBe('true');
    expect(screen.getByRole('option', { name: /vendor\/other/ })).toBeTruthy();
    expect(screen.getByText(/chuyển tới OpenRouter/)).toBeTruthy();
  });

  it('picks a model with one click', () => {
    const onChoose = vi.fn();
    render(<ModelPicker models={MODELS} value="vendor/default" providerName="OpenRouter" onChoose={onChoose} />);
    fireEvent.click(screen.getByRole('button', { name: /Model AI/ }));
    fireEvent.click(screen.getByRole('option', { name: /vendor\/other/ }));
    expect(onChoose).toHaveBeenCalledWith('vendor/other');
  });

  it('cannot be opened on a deployment with no agent', () => {
    render(<ModelPicker models={[]} value={null} providerName={null} onChoose={vi.fn()} />);
    const button = screen.getByRole('button', { name: /Model AI: Không có agent/ }) as HTMLButtonElement;
    expect(button.disabled).toBe(true);
  });
});
