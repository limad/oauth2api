import { AccountManager } from "../accounts/manager";

const BASE_URL = "https://chatgpt.com/backend-api";
const MODELS_PATH = "/codex/models";
const CACHE_TTL_MS = 5 * 60 * 1000; // matches codex-rs/models-manager DEFAULT_MODEL_CACHE_TTL
// The backend validates client_version as plain semver (a "name/x.y.z" string
// is rejected with 400 "Invalid client_version format"); mimic a codex-cli release.
// 0.167.1 is required for gpt-6.1-sol (0.163.0 for gpt-6-luna) and newer model listing.
const CLIENT_VERSION = "0.167.1";

// Static fallback used when no account is loaded or the upstream /codex/models
// call fails. User-confirmed list of models currently accepted by the
// ChatGPT-account codex backend; kept private since the upstream proxy is the
// authoritative source — this list only papers over startup and outages.
const FALLBACK_MODELS = [
  "gpt-6-luna",
  "gpt-5.6-luna",
  "gpt-5.6-terra",
  "gpt-5.5",
  "gpt-5.4",
  "gpt-5.4-mini",
  "gpt-5.3-codex",
  "gpt-5.2",
];

interface UpstreamModel {
  slug: string;
  display_name?: string;
  visibility?: string;
}

interface ModelsResponse {
  models: UpstreamModel[];
}

interface CacheEntry {
  fetchedAt: number;
  etag: string | null;
  models: UpstreamModel[];
}

let cache: CacheEntry | null = null;

async function fetchUpstream(
  manager: AccountManager,
): Promise<{ models: UpstreamModel[]; etag: string | null } | null> {
  const result = manager.getNextAccount();
  if (!result.account) return null;
  const account = result.account;

  const url = `${BASE_URL}${MODELS_PATH}?client_version=${encodeURIComponent(CLIENT_VERSION)}`;
  const headers: Record<string, string> = {
    Authorization: `Bearer ${account.token.accessToken}`,
    Accept: "application/json",
    "User-Agent": `oauth2api/1.0.0`,
  };
  if (account.chatgptAccountId) {
    headers["ChatGPT-Account-ID"] = account.chatgptAccountId;
  }
  if (cache?.etag) {
    headers["If-None-Match"] = cache.etag;
  }

  let resp: Response;
  try {
    resp = await fetch(url, {
      method: "GET",
      headers,
      signal: AbortSignal.timeout(10_000),
    });
  } catch (err: any) {
    const cause = err?.cause;
    const detail = cause
      ? `${cause.code || cause.name || "error"}: ${cause.message || String(cause)}`
      : err?.message || String(err);
    console.error(`[codex] /codex/models fetch failed: ${detail}`);
    return null;
  }

  // 304 Not Modified — cache is still valid.
  if (resp.status === 304 && cache) {
    return { models: cache.models, etag: cache.etag };
  }

  if (!resp.ok) {
    const text = await resp.text().catch(() => "");
    console.error(
      `[codex] /codex/models returned ${resp.status}: ${text.slice(0, 200)}`,
    );
    return null;
  }

  let parsed: ModelsResponse;
  try {
    parsed = (await resp.json()) as ModelsResponse;
  } catch (err: any) {
    console.error(`[codex] /codex/models JSON parse failed: ${err.message}`);
    return null;
  }
  if (!Array.isArray(parsed.models)) {
    console.error("[codex] /codex/models response missing 'models' array");
    return null;
  }
  const etag = resp.headers.get("etag");
  return { models: parsed.models, etag };
}

/** Upstream model cards (cached, ETag, stale-while-error), or null when none could be had. */
async function upstreamModels(manager: AccountManager): Promise<UpstreamModel[] | null> {
  // Cache hit within TTL — return immediately.
  if (cache && Date.now() - cache.fetchedAt < CACHE_TTL_MS) return cache.models;
  const fresh = await fetchUpstream(manager);
  if (fresh) {
    cache = { fetchedAt: Date.now(), etag: fresh.etag, models: fresh.models };
    return fresh.models;
  }
  // Stale-while-error: prefer slightly-stale cache over fallback if we have one.
  return cache ? cache.models : null;
}

export async function listCodexModels(
  manager: AccountManager,
): Promise<Array<{ id: string; owned_by: string }>> {
  const models = await upstreamModels(manager);
  if (models) return models.map((m) => ({ id: m.slug, owned_by: "openai" }));
  return FALLBACK_MODELS.map((id) => ({ id, owned_by: "openai" }));
}

/**
 * Full model cards as the Codex backend returns them (context window,
 * reasoning levels, tools...), for Codex CLI clients that fetch their catalog
 * from `<base_url>/models?client_version=...`. Fetched with our own
 * CLIENT_VERSION, so models gated on a newer client are listed too. Null when
 * no card is available (no account, upstream down and nothing cached).
 */
export async function codexClientCatalog(manager: AccountManager): Promise<any[] | null> {
  return upstreamModels(manager);
}

/** @internal — test hook to reset the module-level cache between cases. */
export function __resetCodexModelsCache(): void {
  cache = null;
}
