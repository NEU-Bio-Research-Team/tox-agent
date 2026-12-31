import { render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import { ClarificationCard } from './ClarificationCard';

vi.mock('../../../shared/api/endpoints', () => ({ resolveCompoundName: vi.fn() }));

const needsStructure = {
  reason: 'the request is missing something the router will not guess at',
  code: 'molecule_missing',
  question: 'Phân tích độc tính chạy trên cấu trúc phân tử.',
  options: ['submit_smiles'],
};

describe('ClarificationCard', () => {
  it('offers the name the request gave, without looking it up', () => {
    render(<ClarificationCard content={{ ...needsStructure, name_hint: 'xyanua' }} onAction={vi.fn()} onUseSmiles={vi.fn()} />);
    expect(screen.getByLabelText('Tên chất')).toHaveValue('xyanua');
    expect(screen.getByRole('button', { name: /Tra trên PubChem/i })).toBeEnabled();
    expect(screen.getByRole('button', { name: 'Nhập SMILES' })).toBeInTheDocument();
  });

  it('still offers an empty name field when the request named nothing', () => {
    render(<ClarificationCard content={needsStructure} onAction={vi.fn()} onUseSmiles={vi.fn()} />);
    expect(screen.getByLabelText('Tên chất')).toHaveValue('');
    expect(screen.getByRole('button', { name: /Tra trên PubChem/i })).toBeDisabled();
  });

  it('does not offer a name lookup for a question that is not waiting for a structure', () => {
    render(
      <ClarificationCard
        content={{ ...needsStructure, code: 'question_missing', question: 'Bạn muốn biết điều gì?', options: [] }}
        onAction={vi.fn()}
        onUseSmiles={vi.fn()}
      />,
    );
    expect(screen.queryByLabelText('Tên chất')).not.toBeInTheDocument();
  });

  it('does not offer a lookup it could not act on', () => {
    render(<ClarificationCard content={needsStructure} onAction={vi.fn()} />);
    expect(screen.queryByLabelText('Tên chất')).not.toBeInTheDocument();
  });
});
