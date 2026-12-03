import type { AccountManager } from "../accounts/manager";

type ModelList = Array<{ id: string; owned_by: string }>;

/**
 * Per-provider cache of an upstream model list. `load` returns the list to
 * cache, or null when it fell back (nothing cached, retried next time).
 * Concurrent cold calls share one upstream request.
 */
export function makeModelsCache(ttlMs: number) {
  const cache = new WeakMap<AccountManager, { at: number; list: ModelList }>();
  const inflight = new WeakMap<AccountManager, Promise<ModelList | null>>();
  return async function get(
    manager: AccountManager,
    load: () => Promise<ModelList | null>,
    fallback: () => ModelList,
  ): Promise<ModelList> {
    const cached = cache.get(manager);
    if (cached && Date.now() - cached.at < ttlMs) return cached.list;
    let p = inflight.get(manager);
    if (!p) {
      p = load().then((list) => {
        if (list) cache.set(manager, { at: Date.now(), list });
        return list;
      });
      inflight.set(manager, p);
      p.finally(() => inflight.delete(manager)).catch(() => {});
    }
    return (await p) ?? fallback();
  };
}
