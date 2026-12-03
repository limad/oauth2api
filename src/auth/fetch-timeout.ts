// OAuth token exchanges/refreshes and identity lookups must not hang: a stalled
// fetch (NAT drop without RST) would keep AccountManager.refreshAll() locked and
// stop the auto-refresh of every account of that provider.
export const OAUTH_FETCH_TIMEOUT_MS = 30_000;

export function oauthTimeout(): AbortSignal {
  return AbortSignal.timeout(OAUTH_FETCH_TIMEOUT_MS);
}
