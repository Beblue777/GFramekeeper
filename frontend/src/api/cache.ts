/**
 * Profile- & epoch-scoped bounded LRU response cache with ETag / If-None-Match revalidation.
 *
 * - Provides 0ms paint when switching between Videos & Actresses tabs, turning pages, or
 *   hitting Back from details while quietly revalidating against the PC backend via ETag.
 * - Strictly isolates cached entries by `(profile, epoch)` and wipes instantly on profile
 *   switch or explicit invalidation.
 */

import { apiRequestConditional } from './client';
import type { ProfileId } from '../types';

export interface CataloguePage<T> {
  profile: ProfileId;
  epoch: number;
  items: T[];
  total: number;
  total_pages: number;
}

export interface CachedEntry<T = any> {
  key: string;
  profile: ProfileId;
  epoch: number;
  path: string;
  data: T;
  etag: string | null;
  rev: number;
  storedAt: number;
}

const MAX_ENTRIES = 80;
const cache = new Map<string, CachedEntry<any>>();
let cacheGen = 0;

function makeKey(profile: ProfileId, epoch: number, path: string): string {
  return `${profile}:${epoch}:${path}`;
}

export function getCachedPage<T = any>(profile: ProfileId, epoch: number, path: string): CachedEntry<T> | null {
  const key = makeKey(profile, epoch, path);
  const hit = cache.get(key);
  if (!hit) return null;
  // Refresh LRU recency
  cache.delete(key);
  cache.set(key, hit);
  return hit as CachedEntry<T>;
}

export function setCachedPage<T = any>(
  profile: ProfileId,
  epoch: number,
  path: string,
  data: T,
  etag: string | null,
): CachedEntry<T> {
  const key = makeKey(profile, epoch, path);
  const rev = Number((data as any)?.catalogue_rev ?? 0);
  const entry: CachedEntry<T> = {
    key,
    profile,
    epoch,
    path,
    data,
    etag,
    rev,
    storedAt: Date.now(),
  };
  if (cache.has(key)) cache.delete(key);
  cache.set(key, entry);
  while (cache.size > MAX_ENTRIES) {
    const oldestKey = cache.keys().next().value;
    if (oldestKey === undefined) break;
    cache.delete(oldestKey);
  }
  return entry;
}

/**
 * Mark all cached pages for a profile as stale (clear ETags so next fetch reloads fresh data).
 * When `hard` is true, evicts the entries completely.
 */
export function invalidateProfileCache(profile: ProfileId, hard = false): void {
  cacheGen += 1;
  for (const [k, entry] of Array.from(cache.entries())) {
    if (entry.profile !== profile) continue;
    if (hard) {
      cache.delete(k);
    } else {
      cache.set(k, { ...entry, etag: null });
    }
  }
}

export function clearAllClientCaches(): void {
  cacheGen += 1;
  cache.clear();
}

export interface FetchCachedResult<T> {
  data: T;
  fromCache: boolean;
  notModified: boolean;
  etag: string | null;
}

/**
 * Fetch a profile-scoped API page using `If-None-Match` when a cached ETag is present.
 * Returns `{ notModified: true }` when the server responds with HTTP 304 so React skips
 * redundant state updates and re-renders.
 */
export async function fetchCachedPage<T extends CataloguePage<unknown>>(
  profile: ProfileId,
  epoch: number,
  path: string,
  options: { signal?: AbortSignal; forceFresh?: boolean } = {},
): Promise<FetchCachedResult<T>> {
  const gen = cacheGen;
  const existing = getCachedPage<T>(profile, epoch, path);
  const cond = await apiRequestConditional<T>(path, {
    etag: options.forceFresh ? null : (existing?.etag ?? null),
    signal: options.signal,
  });
  // A cancelled prefetch may finish decoding after a new search or a profile switch.
  options.signal?.throwIfAborted();
  if (cond.notModified && existing) {
    const stillPresent = getCachedPage<T>(profile, epoch, path);
    if (!stillPresent || gen !== cacheGen) {
      const freshGen = cacheGen;
      const fresh = await apiRequestConditional<T>(path, { etag: null, signal: options.signal });
      options.signal?.throwIfAborted();
      if (fresh.data === undefined || fresh.data?.profile !== profile || fresh.data.epoch !== epoch || !Array.isArray(fresh.data.items)) {
        throw new Error('Invalid catalogue page for this session');
      }
      if (freshGen === cacheGen) setCachedPage(profile, epoch, path, fresh.data, fresh.etag);
      return { data: fresh.data, fromCache: false, notModified: false, etag: fresh.etag };
    }
    return {
      data: existing.data,
      fromCache: true,
      notModified: true,
      etag: cond.etag ?? existing.etag,
    };
  }
  if (cond.data === undefined) {
    throw new Error('Unexpected empty 304 response without cached entry');
  }
  if (cond.data?.profile !== profile || cond.data.epoch !== epoch || !Array.isArray(cond.data.items)) {
    throw new Error('Invalid catalogue page for this session');
  }
  if (gen === cacheGen) {
    setCachedPage(profile, epoch, path, cond.data, cond.etag);
  }
  return {
    data: cond.data,
    fromCache: false,
    notModified: false,
    etag: cond.etag,
  };
}
