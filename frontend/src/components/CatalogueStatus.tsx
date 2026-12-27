export type PageState = 'loading' | 'ready' | 'error' | 'stale';

interface CatalogueStatusProps {
  state: PageState;
  list: 'videos' | 'actresses';
  onRetry: () => void;
}

export function CatalogueStatus({ state, list, onRetry }: CatalogueStatusProps) {
  if (state === 'ready') return null;
  if (state === 'loading') {
    return <div className="panel" role="status">Loading {list}…</div>;
  }
  return (
    <div className="panel panel-warn" role="alert">
      {state === 'stale'
        ? `Could not refresh ${list}. Showing cached results.`
        : `Could not load ${list}.`}{' '}
      <button onClick={onRetry}>Retry</button>
    </div>
  );
}
