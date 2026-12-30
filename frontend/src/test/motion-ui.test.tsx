import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { AnimatedNumber } from '../components/AnimatedNumber';
import { CopyButton } from '../components/CopyButton';
import { SegmentedGlass } from '../components/SegmentedGlass';

describe('motion UI primitives', () => {
  it('renders animated counts with the surrounding label text', () => {
    render(
      <span data-testid="count">
        <AnimatedNumber value={2} /> results
      </span>,
    );
    expect(screen.getByTestId('count')).toHaveTextContent('2 results');
  });

  it('confirms a copy action without changing the existing control language', async () => {
    const writeText = vi.fn().mockResolvedValue(undefined);
    Object.assign(navigator, { clipboard: { writeText } });
    render(<CopyButton value="vhotpot://pair" idleLabel="Copy pairing link" copiedLabel="Copied!" title="Copy pairing link" />);
    fireEvent.click(screen.getByTitle('Copy pairing link'));
    await waitFor(() => expect(writeText).toHaveBeenCalledWith('vhotpot://pair'));
    expect(await screen.findByText('Copied!')).toBeInTheDocument();
  });

  it('keeps segmented controls queryable after the sliding pill is added', () => {
    const { container } = render(
      <SegmentedGlass role="group" aria-label="Appearance theme">
        <button type="button" className="is-active">Light</button>
        <button type="button">Dark</button>
      </SegmentedGlass>,
    );
    expect(container.querySelector('.segmented-glass')).toBeTruthy();
    expect(screen.getByRole('button', { name: 'Light' })).toHaveClass('is-active');
  });
});
