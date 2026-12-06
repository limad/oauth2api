import fs from "node:fs";
import path from "node:path";
import { AccountManager } from "../accounts/manager";
import type { ModelInfo } from "../providers/types";
import { authHeaders, V1_INTERNAL_BASES, methodUrl } from "./gemini-api";

// `fetchAvailableModels` is what Antigravity itself calls at startup (captured
// 2026-10-05 with mitmproxy): body `{"project": <cloudaicompanionProject>}`, answer
// `{models: {<id>: {displayName, apiProvider, quotaInfo, ...}}, deprecatedModelIds, ...}`.
// The catalogue depends on the account (plan / entitlement), so it is cached per account.
const CACHE_TTL_MS = 10 * 60 * 1000;
const DEFAULT_PROJECT = "aicode-consumers";

function ownedBy(apiProvider: string | undefined): string {
  return apiProvider === "API_PROVIDER_GOOGLE_GEMINI" ? "google" : "antigravity";
}

/** Keeps user-selectable chat models; drops internal/tab/completion backends and disabled models. */
export function parseAvailableModels(
  data: any,
): ModelInfo[] {
  const out: ModelInfo[] = [];
  const models = data?.models;
  if (!models || typeof models !== "object") return out;
  for (const [id, m] of Object.entries<any>(models)) {
    if (!m?.displayName || m.apiProvider === "API_PROVIDER_INTERNAL") continue;
    if (m.disabled || /-disabled$/.test(id)) continue;
    if (/^(tab_|chat_)/.test(id) || /-tiered$/.test(id)) continue;
    if (/image/.test(id)) continue; // image generation: not a chat model
    const mime = m.supportedMimeTypes || {};
    const hasMime = (re: RegExp) => Object.keys(mime).some((k) => re.test(k));
    const info: ModelInfo = {
      id,
      owned_by: ownedBy(m.apiProvider),
      display_name: m.displayName,
      capabilities: {
        vision: !!m.supportsImages || hasMime(/^image\//),
        pdf: !!mime["application/pdf"],
        audioInput: hasMime(/^audio\//),
        videoInput: !!m.supportsVideo,
        tools: true,
        reasoning: !!m.supportsThinking,
        thinkingBudget: m.thinkingBudget,
        contextWindow: m.maxTokens,
        maxOutput: m.maxOutputTokens,
      },
    };
    if (m.maxTokens) info.context_length = m.maxTokens;
    if (m.maxOutputTokens) info.max_completion_tokens = m.maxOutputTokens;
    if (typeof m.quotaInfo?.remainingFraction === "number") {
      info.quota = {
        remaining_fraction: m.quotaInfo.remainingFraction,
        reset_time: m.quotaInfo.resetTime,
      };
    }
    out.push(info);
  }
  return out;
}

async function fetchForAccount(
  token: { accessToken: string; geminiProjectId?: string; geminiApiBase?: string },
): Promise<ModelInfo[] | null> {
  const base = token.geminiApiBase || V1_INTERNAL_BASES[0];
  try {
    const resp = await fetch(methodUrl(base, "fetchAvailableModels"), {
      method: "POST",
      headers: authHeaders(token.accessToken),
      body: JSON.stringify({ project: token.geminiProjectId || DEFAULT_PROJECT }),
      signal: AbortSignal.timeout(10_000),
    });
    if (!resp.ok) {
      console.error(`[gemini] fetchAvailableModels returned ${resp.status}`);
      return null;
    }
    const list = parseAvailableModels(await resp.json());
    return list.length ? list : null;
  } catch (err: any) {
    console.error(`[gemini] fetchAvailableModels failed: ${err?.message || err}`);
    return null;
  }
}

const REFRESH_MS = 60 * 60 * 1000;

/**
 * Live Gemini/Antigravity catalogue. No hardcoded list: it is fetched from
 * `fetchAvailableModels`, refreshed hourly, and persisted to
 * `<auth-dir>/gemini-models.json` so it survives restarts and upstream outages.
 * Empty until the first successful fetch when there is no persisted copy.
 */
export class GeminiCatalog {
  private models: ModelInfo[] = [];
  /** Model ids each account can serve (from its own fetchAvailableModels). In memory only. */
  private byAccount = new Map<string, Set<string>>();
  private fetchedAt = 0;
  private timer: NodeJS.Timeout | null = null;
  private readonly file: string;

  constructor(
    private readonly manager: AccountManager,
    authDir: string,
  ) {
    this.file = path.join(authDir, "gemini-models.json");
    try {
      const saved = JSON.parse(fs.readFileSync(this.file, "utf8"));
      if (Array.isArray(saved?.models)) this.set(saved.models, saved.fetchedAt || 0);
    } catch {
      /* no persisted catalogue yet */
    }
  }

  private set(models: ModelInfo[], at: number): void {
    this.models = models;
    this.fetchedAt = at;
  }

  /** Starts the hourly refresh (and an immediate one). Safe to call twice. */
  start(): void {
    if (this.timer) return;
    void this.refresh();
    this.timer = setInterval(() => void this.refresh(), REFRESH_MS);
    this.timer.unref();
  }

  async refresh(): Promise<void> {
    // Provider paused after a Google TOS_VIOLATION: no call at all, even a model list.
    if (this.manager.getSuspension()) return;
    // Accounts paused by the operator: no call on their behalf, even a model list.
    const accounts = this.manager.getAllAccounts().filter((a) => !this.manager.isPaused(a.token.email));
    if (accounts.length === 0) return;

    // Merge model catalogues from all connected accounts so that models
    // specific to higher entitlement tiers (e.g. Gemini 4 Argon, Claude 5.5)
    // are available even if other accounts don't have access to them.
    const merged = new Map<string, ModelInfo>();
    for (const acct of accounts) {
      const list = await fetchForAccount(acct.token);
      if (!list) continue;
      this.byAccount.set(acct.token.email, new Set(list.map((m) => m.id)));
      for (const m of list) {
        if (!merged.has(m.id)) {
          merged.set(m.id, m);
        }
      }
    }
    if (merged.size === 0) return;

    const fresh = Array.from(merged.values());
    this.set(fresh, Date.now());
    try {
      fs.writeFileSync(
        this.file,
        JSON.stringify({ fetchedAt: this.fetchedAt, models: fresh }),
        { mode: 0o600 },
      );
    } catch (err: any) {
      console.error(`[gemini] cannot persist model catalogue: ${err?.message || err}`);
    }
  }

  /** Emails of accounts known to serve `modelId`, or null when no per-account catalogue is known yet. */
  accountsServing(modelId: string): Set<string> | null {
    if (this.byAccount.size === 0) return null;
    const out = new Set<string>();
    for (const [email, ids] of this.byAccount) if (ids.has(modelId)) out.add(email);
    return out;
  }

  async list(): Promise<ModelInfo[]> {
    if (Date.now() - this.fetchedAt > CACHE_TTL_MS) await this.refresh();
    return this.models;
  }
}
