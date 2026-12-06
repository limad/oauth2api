import { createHash } from "crypto";
import { ProviderId, TokenData } from "../auth/types";
import fs from "fs";
import path from "path";
import { saveToken, loadAllTokens, tokenFilePath } from "../auth/token-storage";
import { getDeviceId } from "../utils/common";
import { RefreshTokenExhaustedError } from "../auth/refresh-errors";

// Reauth-required cooldown: long enough that the account doesn't keep
// hitting the upstream, but bounded so a re-login auto-recovers next sweep.
const REAUTH_COOLDOWN_MS = 24 * 60 * 60 * 1000;

const DEFAULT_REFRESH_LEAD_MS = 4 * 60 * 60 * 1000; // anthropic default
const REFRESH_CHECK_INTERVAL_MS = 60 * 1000; // check every 60s

/**
 * Per-provider refresh trigger. Anthropic tokens have a known TTL so the
 * "expires-lead" policy works (refresh N ms before expiresAt). Codex tokens
 * have a short access-token TTL but a long refresh-token idle window, so
 * the official codex CLI refreshes once every 8 days regardless of TTL —
 * `since-last-refresh` mirrors that behaviour.
 */
export type RefreshPolicy =
  | { kind: "expires-lead"; leadMs: number }
  | { kind: "since-last-refresh"; maxAgeMs: number };

const DEFAULT_REFRESH_POLICY: RefreshPolicy = {
  kind: "expires-lead",
  leadMs: DEFAULT_REFRESH_LEAD_MS,
};

export type AccountFailureKind =
  | "rate_limit"
  | "auth"
  | "forbidden"
  | "server"
  | "network"
  /** Paused by the operator (`.paused-<provider>.json`): never chosen, never refreshed. */
  | "paused";

const FAILURE_BACKOFF: Record<
  AccountFailureKind,
  { baseMs: number; maxMs: number }
> = {
  rate_limit: { baseMs: 60 * 1000, maxMs: 15 * 60 * 1000 },
  auth: { baseMs: 10 * 60 * 1000, maxMs: 60 * 60 * 1000 },
  forbidden: { baseMs: 10 * 60 * 1000, maxMs: 60 * 60 * 1000 },
  server: { baseMs: 5 * 1000, maxMs: 5 * 60 * 1000 },
  network: { baseMs: 5 * 1000, maxMs: 5 * 60 * 1000 },
  // Never recorded as a failure (an operator pause is not an upstream answer).
  paused: { baseMs: 0, maxMs: 0 },
};

export interface UsageData {
  inputTokens: number;
  outputTokens: number;
  cacheCreationInputTokens: number;
  cacheReadInputTokens: number;
  /** Reasoning-model output tokens (codex Responses output_tokens_details.reasoning_tokens). */
  reasoningOutputTokens: number;
  /**
   * Anthropic only: split of cacheCreationInputTokens by cache lifetime
   * (usage.cache_creation.ephemeral_5m / ephemeral_1h_input_tokens). Set
   * only when the upstream sent the split; cacheCreationInputTokens stays
   * the total. A 5 min write and a 1 h write are billed differently.
   */
  cacheCreation5mInputTokens?: number;
  cacheCreation1hInputTokens?: number;
}

/**
 * Copy the Anthropic cache-write split (usage.cache_creation) into `usage`
 * when the upstream sent it. Leaves `usage` untouched otherwise.
 */
export function applyCacheCreationSplit(u: any, usage: UsageData): void {
  const cc = u?.cache_creation;
  if (!cc || typeof cc !== "object") return;
  const m5 = Number(cc.ephemeral_5m_input_tokens);
  const h1 = Number(cc.ephemeral_1h_input_tokens);
  if (!Number.isFinite(m5) && !Number.isFinite(h1)) return;
  usage.cacheCreation5mInputTokens = Number.isFinite(m5) ? m5 : 0;
  usage.cacheCreation1hInputTokens = Number.isFinite(h1) ? h1 : 0;
}

/**
 * Extract usage from a non-streamed JSON response. Handles both Anthropic
 * Messages shape (input_tokens / cache_creation_input_tokens / …), OpenAI
 * Responses shape (input_tokens_details.cached_tokens / …) and OpenAI Chat
 * Completions shape (prompt_tokens / prompt_tokens_details.cached_tokens / …).
 */
/** OpenAI Chat Completions `usage` (Copilot, Mistral). prompt_tokens includes cached ones. */
export function chatCompletionsUsage(u: any): UsageData {
  return {
    inputTokens: u?.prompt_tokens || 0,
    outputTokens: u?.completion_tokens || 0,
    cacheCreationInputTokens: 0,
    cacheReadInputTokens: u?.prompt_tokens_details?.cached_tokens || 0,
    reasoningOutputTokens: u?.completion_tokens_details?.reasoning_tokens || 0,
  };
}

export function extractUsage(resp: any): UsageData {
  const u = resp?.usage ?? resp?.response?.usage;
  if (!u) {
    return {
      inputTokens: 0,
      outputTokens: 0,
      cacheCreationInputTokens: 0,
      cacheReadInputTokens: 0,
      reasoningOutputTokens: 0,
    };
  }
  if (u.input_tokens === undefined && u.prompt_tokens !== undefined) {
    return chatCompletionsUsage(u);
  }
  const usage: UsageData = {
    inputTokens: u.input_tokens || 0,
    outputTokens: u.output_tokens || 0,
    // Anthropic-only field; OpenAI Responses has no equivalent.
    cacheCreationInputTokens: u.cache_creation_input_tokens || 0,
    // Anthropic: cache_read_input_tokens. OpenAI Responses: input_tokens_details.cached_tokens.
    cacheReadInputTokens:
      u.cache_read_input_tokens ?? u.input_tokens_details?.cached_tokens ?? 0,
    // OpenAI Responses only.
    reasoningOutputTokens: u.output_tokens_details?.reasoning_tokens || 0,
  };
  applyCacheCreationSplit(u, usage);
  return usage;
}

interface AccountState {
  token: TokenData;
  cooldownUntil: number;
  failureCount: number;
  lastFailureKind: AccountFailureKind | null;
  lastError: string | null;
  lastFailureAt: string | null;
  lastSuccessAt: string | null;
  lastRefreshAt: string | null;
  totalRequests: number;
  totalSuccesses: number;
  totalFailures: number;
  totalInputTokens: number;
  totalOutputTokens: number;
  totalCacheCreationInputTokens: number;
  totalCacheReadInputTokens: number;
  totalReasoningOutputTokens: number;
  refreshPromise: Promise<boolean> | null;
}

export interface AccountSnapshot {
  email: string;
  available: boolean;
  /** Paused by the operator (`.paused-<provider>.json`). */
  paused: boolean;
  cooldownUntil: number;
  failureCount: number;
  lastError: string | null;
  lastFailureAt: string | null;
  lastSuccessAt: string | null;
  lastRefreshAt: string | null;
  totalRequests: number;
  totalSuccesses: number;
  totalFailures: number;
  totalInputTokens: number;
  totalOutputTokens: number;
  totalCacheCreationInputTokens: number;
  totalCacheReadInputTokens: number;
  totalReasoningOutputTokens: number;
  expiresAt: string;
  refreshing: boolean;
  /** Codex only — chatgpt_plan_type claim ("plus", "pro", "free", …). */
  planType?: string;
}

export interface AvailableAccount {
  token: TokenData;
  deviceId: string;
  accountUuid: string;
  provider: ProviderId;
  chatgptAccountId?: string;
}

export type AccountResult =
  | { account: AvailableAccount }
  | {
      account: null;
      failureKind: AccountFailureKind | null;
      retryAfterMs: number | null;
    };

/**
 * How getNextAccount picks an account among the available ones:
 * - "sticky" (default): keep the current account for 20-60 min, then move to the next one.
 * - "fill-first": always the first available account (accounts sorted by email), so the
 *   others stay untouched until it is paused.
 */
export type AccountStrategy = "sticky" | "fill-first";
export const ACCOUNT_STRATEGIES: readonly AccountStrategy[] = ["sticky", "fill-first"];

/** Upper bound of a pause taken from an upstream reset hint (guards against a bogus date). */
export const MAX_RESET_HINT_MS = 7 * 24 * 60 * 60 * 1000;

/** lastError of the accounts paused because another account of the provider got TOS_VIOLATION. */
export const PROVIDER_SUSPENDED_ERROR = "forbidden: provider paused after TOS_VIOLATION on another account";

/**
 * Provider-wide pause after a Google TOS_VIOLATION, persisted in the auth dir as
 * `.suspended-<provider>.json` (a dot file: never read as a token, see loadAllTokens).
 */
export interface ProviderSuspension {
  email: string;
  at: string;
  until: number;
}

const STICKY_MIN_MS = 20 * 60 * 1000; // 20 minutes
const STICKY_MAX_MS = 60 * 60 * 1000; // 60 minutes

function randomStickyDuration(): number {
  return STICKY_MIN_MS + Math.random() * (STICKY_MAX_MS - STICKY_MIN_MS);
}

// Lower = more recoverable, preferred when all accounts are unavailable
const FAILURE_PRIORITY: Record<AccountFailureKind, number> = {
  rate_limit: 0,
  server: 1,
  network: 2,
  forbidden: 3,
  auth: 4,
  paused: 5,
};

export type RefreshFn = (refreshToken: string) => Promise<TokenData>;

export interface AccountManagerOptions {
  provider: ProviderId;
  refresh: RefreshFn;
  /** Default: expires-lead 4h. Codex should pass since-last-refresh 8d. */
  refreshPolicy?: RefreshPolicy;
}

export interface ReloadStats {
  /** Emails that were not in memory before reload — newly loaded from disk. */
  added: string[];
  /** Existing emails whose access token differed on disk and was replaced. */
  updated: string[];
  /** Existing emails identical to disk — no change. */
  unchanged: string[];
  /** Emails whose token file was deleted: dropped from memory. */
  removed: string[];
}

function buildAvailableAccount(
  authDir: string,
  email: string,
  token: TokenData,
  provider: ProviderId,
): AvailableAccount {
  return {
    token,
    deviceId: getDeviceId(authDir, email),
    accountUuid: token.accountUuid,
    provider,
    chatgptAccountId:
      provider === "codex" ? token.accountUuid || undefined : undefined,
  };
}

export class AccountManager {
  private accounts: Map<string, AccountState> = new Map();
  private accountOrder: string[] = []; // emails in insertion order for round-robin
  private lastUsedIndex: number = -1;
  private stickyUntil: number = 0; // timestamp until which current account is sticky
  private authDir: string;
  private refreshTimer: NodeJS.Timeout | null = null;
  private statsTimer: NodeJS.Timeout | null = null;
  private refreshing = false;
  readonly provider: ProviderId;
  private refreshFn: RefreshFn;
  private refreshPolicy: RefreshPolicy;
  private reloadPromise: Promise<ReloadStats> | null = null;
  private strategy: AccountStrategy = "sticky";
  private suspension: ProviderSuspension | null = null;
  /** Emails paused by the operator, read from `.paused-<provider>.json`. */
  private paused = new Set<string>();

  constructor(authDir: string, opts: AccountManagerOptions) {
    this.authDir = authDir;
    this.provider = opts.provider;
    this.refreshFn = opts.refresh;
    this.refreshPolicy = opts.refreshPolicy ?? DEFAULT_REFRESH_POLICY;
  }

  setStrategy(strategy: AccountStrategy): void {
    this.strategy = strategy;
  }

  getStrategy(): AccountStrategy {
    return this.strategy;
  }

  load(): void {
    const tokens = loadAllTokens(this.authDir, this.provider);
    for (const token of tokens) {
      // Backfill provider in case storage layer missed it (defensive).
      if (!token.provider) token.provider = this.provider;
      this.accounts.set(token.email, this.createAccountState(token));
      this.accountOrder.push(token.email);
    }
    console.log(`[${this.provider}] loaded ${this.accounts.size} account(s)`);
    this.restoreSuspension();
    this.loadPaused();
  }

  /**
   * Operator pause, per account: `<auth-dir>/.paused-<provider>.json` =
   * `{"emails": ["a@b.c", ...]}` (a dot file: never read as a token). A paused
   * account is never chosen (not even through `x-oauth2api-profile`), its token
   * is not refreshed and no catalogue call is made with it, so nothing reaches
   * the upstream on its behalf. Its token stays on disk: resuming needs no
   * re-login. Read at start and on every reload (POST /admin/reload).
   */
  private loadPaused(): void {
    const file = this.pausedPath();
    const next = new Set<string>();
    if (fs.existsSync(file)) {
      try {
        const raw = JSON.parse(fs.readFileSync(file, "utf-8"));
        if (!Array.isArray(raw?.emails)) throw new Error("bad format");
        for (const e of raw.emails) if (typeof e === "string" && e) next.add(e);
      } catch (err: any) {
        // Unreadable file: keep the previous pauses rather than resuming everything.
        console.error(`[${this.provider}] unreadable ${path.basename(file)}: ${err?.message || err}`);
        return;
      }
    }
    const before = [...this.paused].sort().join(",");
    this.paused = next;
    const after = [...next].sort().join(",");
    if (before !== after) {
      console.log(`[${this.provider}] paused account(s): ${after || "none"}`);
    }
  }

  private pausedPath(): string {
    return path.join(this.authDir, `.paused-${this.provider}.json`);
  }

  isPaused(email: string): boolean {
    return this.paused.has(email);
  }

  /** Not paused and not in cooldown. */
  private usable(email: string, now: number): boolean {
    return this.accounts.get(email)!.cooldownUntil <= now && !this.paused.has(email);
  }

  /**
   * Google suspended `email` (403 TOS_VIOLATION). Its other accounts share the
   * client, the IP and the usage pattern that got it flagged: pause them all
   * until `untilMs` (capped at MAX_RESET_HINT_MS) so no request reaches Google
   * from this provider, and persist the pause so a daemon restart keeps it.
   * Lifted by a re-login of `email` (addAccount or reload with a new token),
   * by deleting the file before a restart, or when `untilMs` is reached.
   */
  suspendProvider(email: string, untilMs: number): void {
    const until = Math.min(untilMs, Date.now() + MAX_RESET_HINT_MS);
    this.suspension = { email, at: new Date().toISOString(), until };
    this.applySuspension();
    const file = this.suspensionPath();
    const tmp = `${file}.tmp-${process.pid}-${Date.now()}`;
    try {
      fs.writeFileSync(tmp, JSON.stringify(this.suspension), { mode: 0o600 });
      fs.renameSync(tmp, file);
    } catch (err: any) {
      try {
        fs.unlinkSync(tmp);
      } catch {
        /* never created */
      }
      console.error(`[${this.provider}] could not persist the provider pause: ${err?.message || err}`);
    }
    console.error(
      `[${this.provider}] all ${this.accounts.size} account(s) paused until ${new Date(until).toISOString()}: TOS_VIOLATION on ${email}`,
    );
  }

  getSuspension(): ProviderSuspension | null {
    if (this.suspension && this.suspension.until <= Date.now()) this.suspension = null;
    return this.suspension;
  }

  private suspensionPath(): string {
    return path.join(this.authDir, `.suspended-${this.provider}.json`);
  }

  private applySuspension(): void {
    const s = this.suspension;
    if (!s) return;
    for (const acct of this.accounts.values()) {
      acct.cooldownUntil = Math.max(acct.cooldownUntil, s.until);
      acct.lastFailureKind = "forbidden";
      if (acct.token.email === s.email) {
        acct.lastError = "forbidden: TOS_VIOLATION";
      } else {
        acct.lastError = PROVIDER_SUSPENDED_ERROR;
      }
    }
  }

  private restoreSuspension(): void {
    const file = this.suspensionPath();
    if (!fs.existsSync(file)) return;
    try {
      const s = JSON.parse(fs.readFileSync(file, "utf-8")) as ProviderSuspension;
      if (typeof s?.email !== "string" || !Number.isFinite(s?.until)) throw new Error("bad format");
      if (s.until <= Date.now()) {
        fs.unlinkSync(file);
        return;
      }
      this.suspension = { email: s.email, at: String(s.at || ""), until: Math.min(s.until, Date.now() + MAX_RESET_HINT_MS) };
      this.applySuspension();
      console.error(
        `[${this.provider}] provider still paused until ${new Date(this.suspension.until).toISOString()} (TOS_VIOLATION on ${s.email})`,
      );
    } catch (err: any) {
      // Unreadable file: keep it for the operator, do not guess a pause.
      console.error(`[${this.provider}] unreadable ${path.basename(file)}: ${err?.message || err}`);
    }
  }

  /** A new token for the suspended account (re-login after an appeal) lifts the provider pause. */
  private liftSuspensionFor(email: string): void {
    if (!this.suspension || this.suspension.email !== email) return;
    for (const acct of this.accounts.values()) {
      if (acct.lastError !== PROVIDER_SUSPENDED_ERROR) continue;
      acct.cooldownUntil = 0;
      acct.failureCount = 0;
      acct.lastFailureKind = null;
      acct.lastError = null;
      acct.lastFailureAt = null;
    }
    this.suspension = null;
    try {
      fs.unlinkSync(this.suspensionPath());
    } catch {
      /* already gone */
    }
    console.log(`[${this.provider}] provider pause lifted: ${email} logged in again`);
  }

  /**
   * Re-read tokens from disk and reconcile with in-memory state. Used to pick
   * up new tokens written by `--login` while the server is running, fixing
   * the race where the server's pending refresh would otherwise consume a
   * just-rotated refresh token (codex `refresh_token_reused`).
   *
   * Semantics: upsert only.
   *   - new email on disk → added
   *   - existing email, accessToken changed → token replaced, cooldown +
   *     lastError cleared, stats preserved
   *   - existing email, accessToken identical → unchanged
   *   - existing in memory but its token file deleted → dropped (ai_proxy's
   *     "delete account" removes the file then calls /admin/reload; keeping it
   *     let the next auto-refresh rewrite the file and bring the account back)
   *
   * Concurrent calls share one in-flight promise. In-flight refreshes are
   * awaited first so a refresh's post-await `acct.token = newToken` cannot
   * clobber freshly reconciled state.
   */
  reload(): Promise<ReloadStats> {
    if (!this.reloadPromise) {
      this.reloadPromise = this.performReload().finally(() => {
        this.reloadPromise = null;
      });
    }
    return this.reloadPromise;
  }

  private async performReload(): Promise<ReloadStats> {
    // Wait for any in-flight refresh to finish before reconciling. Otherwise:
    //   t0  refresh in flight: acct.refreshPromise pending, awaiting refreshFn
    //   t1  reload reads disk, replaces acct.token = T_disk
    //   t2  refresh's await resolves with T_refresh, sets acct.token = T_refresh
    //       → reload's effect is silently overwritten
    const inFlight = Array.from(this.accounts.values())
      .map((a) => a.refreshPromise)
      .filter((p): p is Promise<boolean> => p !== null);
    if (inFlight.length) {
      await Promise.allSettled(inFlight);
    }

    const tokens = loadAllTokens(this.authDir, this.provider);
    const stats: ReloadStats = { added: [], updated: [], unchanged: [], removed: [] };

    for (const token of tokens) {
      if (!token.provider) token.provider = this.provider;
      const existing = this.accounts.get(token.email);
      if (!existing) {
        this.accounts.set(token.email, this.createAccountState(token));
        this.accountOrder.push(token.email);
        stats.added.push(token.email);
        continue;
      }
      // Compare BOTH accessToken and refreshToken: the precise race we're
      // fixing is about a rotated refresh token, and OAuth doesn't forbid the
      // server returning the same access_token + a new refresh_token (rare in
      // OpenAI's current behaviour but defensive coding here costs nothing).
      const tokenChanged =
        existing.token.accessToken !== token.accessToken ||
        existing.token.refreshToken !== token.refreshToken;
      if (!tokenChanged) {
        stats.unchanged.push(token.email);
        continue;
      }
      // Token rotated on disk — replace in place and clear failure state, but
      // preserve stats (operational continuity for the operator).
      existing.token = token;
      existing.cooldownUntil = 0;
      existing.failureCount = 0;
      existing.lastFailureKind = null;
      existing.lastError = null;
      existing.lastFailureAt = null;
      stats.updated.push(token.email);
      this.liftSuspensionFor(token.email);
    }

    // Only a missing file drops an account: a file that exists but failed to
    // parse keeps the in-memory account (no loss on a bad read).
    const stickyEmail = this.lastUsedIndex >= 0 ? this.accountOrder[this.lastUsedIndex] : null;
    for (const email of [...this.accountOrder]) {
      const acct = this.accounts.get(email)!;
      if (fs.existsSync(tokenFilePath(this.authDir, this.provider, acct.token.email))) continue;
      this.accounts.delete(email);
      this.accountOrder.splice(this.accountOrder.indexOf(email), 1);
      stats.removed.push(email);
    }
    if (stats.removed.length) {
      // Keep the round-robin / sticky cursor on the same account, or reset it.
      this.lastUsedIndex = stickyEmail ? this.accountOrder.indexOf(stickyEmail) : -1;
      if (this.lastUsedIndex < 0) this.stickyUntil = 0;
    }

    this.loadPaused();

    console.log(
      `[${this.provider}] reload: +${stats.added.length} added, ${stats.updated.length} updated, ${stats.unchanged.length} unchanged, -${stats.removed.length} removed`,
    );
    return stats;
  }

  addAccount(token: TokenData): void {
    if (!token.provider) token.provider = this.provider;
    if (token.provider !== this.provider) {
      throw new Error(
        `addAccount: token.provider=${token.provider} does not match manager.provider=${this.provider}`,
      );
    }
    const existing = this.accounts.get(token.email);
    if (existing) {
      existing.token = token;
      existing.cooldownUntil = 0;
      existing.failureCount = 0;
      existing.lastFailureKind = null;
      existing.lastError = null;
      existing.lastFailureAt = null;
      existing.lastSuccessAt = new Date().toISOString();
      existing.lastRefreshAt = new Date().toISOString();
      this.liftSuspensionFor(token.email);
    } else {
      const state = this.createAccountState(token);
      state.lastSuccessAt = new Date().toISOString();
      state.lastRefreshAt = new Date().toISOString();
      this.accounts.set(token.email, state);
      this.accountOrder.push(token.email);
    }

    saveToken(this.authDir, token);
  }

  /** Stable pseudonymous id of an account: the `x-oauth2api-profile` value, also sent as X-Oauth2Api-Account-Id. */
  profileIdForEmail(email: string): string {
    return `${this.provider}:${createHash("sha1")
      .update(`${this.provider}:${email}`)
      .digest("hex")}`;
  }

  getAccountByProfileId(profileId: string): AccountResult {
    const email = this.accountOrder.find((item) => this.profileIdForEmail(item) === profileId);
    if (!email) {
      return { account: null, failureKind: null, retryAfterMs: null };
    }
    const acct = this.accounts.get(email)!;
    const now = Date.now();
    if (this.paused.has(email)) {
      return { account: null, failureKind: "paused", retryAfterMs: null };
    }
    if (acct.cooldownUntil > now) {
      const kind = acct.lastFailureKind ?? "network";
      return {
        account: null,
        failureKind: kind,
        retryAfterMs: kind === "auth" || kind === "forbidden" ? null : Math.max(0, acct.cooldownUntil - now),
      };
    }
    return {
      account: buildAvailableAccount(this.authDir, email, acct.token, this.provider),
    };
  }

  /**
   * Account selection, following the strategy (see AccountStrategy). "sticky" keeps
   * the same account for 20-60 min before rotating to the next one; "fill-first"
   * always takes the first available account. Both skip paused accounts at once.
   */
  getNextAccount(accept?: (email: string) => boolean): AccountResult {
    const count = this.accountOrder.length;
    if (count === 0) {
      return { account: null, failureKind: null, retryAfterMs: null };
    }
    // A filter that matches no account at all is ignored rather than failing the
    // request: the upstream answer (404, 403...) is more useful than a local refusal.
    const filter =
      accept && this.accountOrder.some((e) => accept(e)) ? accept : undefined;
    const allowed = (email: string) => !filter || filter(email);

    const now = Date.now();

    if (this.strategy === "fill-first") {
      const sorted = [...this.accountOrder].sort();
      for (const email of sorted) {
        const acct = this.accounts.get(email)!;
        if (this.usable(email, now) && allowed(email)) {
          this.lastUsedIndex = this.accountOrder.indexOf(email);
          return {
            account: buildAvailableAccount(this.authDir, email, acct.token, this.provider),
          };
        }
      }
      return this.unavailableResult(now, allowed);
    }

    // Try to keep using the current sticky account
    if (this.lastUsedIndex >= 0 && now < this.stickyUntil) {
      const email = this.accountOrder[this.lastUsedIndex];
      const acct = this.accounts.get(email)!;
      if (this.usable(email, now) && allowed(email)) {
        return {
          account: buildAvailableAccount(
            this.authDir,
            email,
            acct.token,
            this.provider,
          ),
        };
      }
    }

    // Pick the next available account
    const startIdx = this.lastUsedIndex >= 0 ? this.lastUsedIndex + 1 : 0;
    for (let i = 0; i < count; i++) {
      const idx = (startIdx + i) % count;
      const email = this.accountOrder[idx];
      const acct = this.accounts.get(email)!;
      if (this.usable(email, now) && allowed(email)) {
        this.lastUsedIndex = idx;
        this.stickyUntil = now + randomStickyDuration();
        return {
          account: buildAvailableAccount(
            this.authDir,
            email,
            acct.token,
            this.provider,
          ),
        };
      }
    }

    return this.unavailableResult(now, allowed);
  }

  /**
   * Whether getNextAccount would hand out an account now, without changing the rotation
   * (same filter rule: a filter matching no account is ignored).
   */
  hasAvailableAccount(accept?: (email: string) => boolean): boolean {
    const filter =
      accept && this.accountOrder.some((e) => accept(e)) ? accept : undefined;
    const now = Date.now();
    return this.accountOrder.some(
      (email) => this.usable(email, now) && (!filter || filter(email)),
    );
  }

  /** All accounts in cooldown: reports the most recoverable one. */
  // Reports on the accounts the request could use (`allowed`, e.g. Gemini's
  // per-model filter): another account's state would give the client a wrong
  // reason and Retry-After.
  private unavailableResult(
    now: number,
    allowed: (email: string) => boolean = () => true,
  ): AccountResult {
    const eligible = this.accountOrder.filter((e) => allowed(e));
    // Paused accounts give no reason or Retry-After: they will not come back on their own.
    const order = (eligible.length ? eligible : this.accountOrder).filter((e) => !this.paused.has(e));
    if (order.length === 0) {
      return { account: null, failureKind: "paused", retryAfterMs: null };
    }
    const firstAcct = this.accounts.get(order[0])!;
    let bestKind: AccountFailureKind = firstAcct.lastFailureKind ?? "network";
    let bestRemainingMs = Math.max(0, firstAcct.cooldownUntil - now);
    for (const email of order.slice(1)) {
      const acct = this.accounts.get(email)!;
      const kind = acct.lastFailureKind ?? "network";
      const remainingMs = Math.max(0, acct.cooldownUntil - now);
      if (
        FAILURE_PRIORITY[kind] < FAILURE_PRIORITY[bestKind] ||
        (FAILURE_PRIORITY[kind] === FAILURE_PRIORITY[bestKind] &&
          remainingMs < bestRemainingMs)
      ) {
        bestKind = kind;
        bestRemainingMs = remainingMs;
      }
    }

    const isRecoverable = bestKind !== "auth" && bestKind !== "forbidden";
    return {
      account: null,
      failureKind: bestKind,
      retryAfterMs: isRecoverable ? bestRemainingMs : null,
    };
  }

  recordAttempt(email: string): void {
    const acct = this.accounts.get(email);
    if (acct) {
      acct.totalRequests++;
    }
  }

  recordSuccess(email: string, usage?: UsageData): void {
    const acct = this.accounts.get(email);
    if (!acct) return;

    acct.cooldownUntil = 0;
    acct.failureCount = 0;
    acct.lastFailureKind = null;
    acct.lastError = null;
    acct.lastFailureAt = null;
    acct.lastSuccessAt = new Date().toISOString();
    acct.totalSuccesses++;

    if (usage) {
      acct.totalInputTokens += usage.inputTokens;
      acct.totalOutputTokens += usage.outputTokens;
      acct.totalCacheCreationInputTokens += usage.cacheCreationInputTokens;
      acct.totalCacheReadInputTokens += usage.cacheReadInputTokens;
      acct.totalReasoningOutputTokens += usage.reasoningOutputTokens;
    }
  }

  /**
   * `resetAtMs`: when the upstream says the account is usable again (Retry-After, Codex
   * `resets_at`...). The pause is the longer of the backoff and that date, capped at
   * MAX_RESET_HINT_MS, so an exhausted account is not called again before it resets.
   */
  recordFailure(
    email: string,
    kind: AccountFailureKind,
    detail?: string,
    resetAtMs?: number | null,
  ): void {
    const acct = this.accounts.get(email);
    if (!acct) return;

    acct.failureCount++;
    acct.totalFailures++;
    acct.lastFailureKind = kind;
    acct.lastFailureAt = new Date().toISOString();
    acct.lastError = detail ? `${kind}: ${detail}` : kind;

    const { baseMs, maxMs } = FAILURE_BACKOFF[kind];
    const backoffMs = Math.min(
      baseMs * 2 ** Math.max(0, acct.failureCount - 1),
      maxMs,
    );
    const now = Date.now();
    const hintMs =
      resetAtMs != null && Number.isFinite(resetAtMs)
        ? Math.min(Math.max(0, resetAtMs - now), MAX_RESET_HINT_MS)
        : 0;
    const cooldownMs = Math.max(backoffMs, hintMs);
    acct.cooldownUntil = now + cooldownMs;
    console.log(
      `[${this.provider}] account ${email} cooled down for ${Math.round(
        cooldownMs / 1000,
      )}s (${kind}${hintMs > backoffMs ? ", upstream reset" : ""})`,
    );
  }

  /**
   * Refresh an account's token. Concurrent callers share a single in-flight
   * promise — critical for providers (e.g. Codex) where refresh tokens rotate
   * and any second concurrent refresh would invalidate the first.
   */
  refreshAccount(email: string): Promise<boolean> {
    const acct = this.accounts.get(email);
    if (!acct) return Promise.resolve(false);
    // Assignment must be synchronous (before any await) so concurrent callers
    // see the in-flight promise.
    if (!acct.refreshPromise) {
      acct.refreshPromise = this.performRefresh(acct);
    }
    return acct.refreshPromise;
  }

  getSnapshots(): AccountSnapshot[] {
    const now = Date.now();
    const snapshots: AccountSnapshot[] = [];
    for (const acct of this.accounts.values()) {
      snapshots.push({
        email: acct.token.email,
        available: acct.cooldownUntil <= now && !this.paused.has(acct.token.email),
        paused: this.paused.has(acct.token.email),
        cooldownUntil: acct.cooldownUntil,
        failureCount: acct.failureCount,
        lastError: acct.lastError,
        lastFailureAt: acct.lastFailureAt,
        lastSuccessAt: acct.lastSuccessAt,
        lastRefreshAt: acct.lastRefreshAt,
        totalRequests: acct.totalRequests,
        totalSuccesses: acct.totalSuccesses,
        totalFailures: acct.totalFailures,
        totalInputTokens: acct.totalInputTokens,
        totalOutputTokens: acct.totalOutputTokens,
        totalCacheCreationInputTokens: acct.totalCacheCreationInputTokens,
        totalCacheReadInputTokens: acct.totalCacheReadInputTokens,
        totalReasoningOutputTokens: acct.totalReasoningOutputTokens,
        expiresAt: acct.token.expiresAt,
        refreshing: acct.refreshPromise !== null,
        planType: acct.token.planType,
      });
    }
    return snapshots;
  }

  startAutoRefresh(): void {
    const timer = setInterval(
      () =>
        this.refreshAll().catch((err) =>
          console.error(
            `[${this.provider}] refresh cycle failed:`,
            err.message,
          ),
        ),
      REFRESH_CHECK_INTERVAL_MS,
    );
    timer.unref();
    this.refreshTimer = timer;
    this.refreshAll().catch((err) =>
      console.error(`[${this.provider}] initial refresh failed:`, err.message),
    );
  }

  stopAutoRefresh(): void {
    if (this.refreshTimer) {
      clearInterval(this.refreshTimer);
      this.refreshTimer = null;
    }
  }

  startStatsLogger(): void {
    const timer = setInterval(() => this.logStats(), 5 * 60 * 1000);
    timer.unref();
    this.statsTimer = timer;
  }

  stopStatsLogger(): void {
    if (this.statsTimer) {
      clearInterval(this.statsTimer);
      this.statsTimer = null;
    }
  }

  private logStats(): void {
    if (this.accounts.size === 0) return;
    let totalReqs = 0;
    for (const acct of this.accounts.values()) {
      totalReqs += acct.totalRequests;
    }
    if (totalReqs === 0) return;
    console.log(
      `[DEBUG] ===== [${this.provider}] account stats (${new Date().toISOString()}) =====`,
    );
    for (const acct of this.accounts.values()) {
      const available = acct.cooldownUntil <= Date.now();
      console.log(
        `[DEBUG]   ${acct.token.email}: ` +
          `available=${available}, ` +
          `requests=${acct.totalRequests}, ` +
          `successes=${acct.totalSuccesses}, ` +
          `failures=${acct.totalFailures}, ` +
          `input_tokens=${acct.totalInputTokens}, ` +
          `output_tokens=${acct.totalOutputTokens}, ` +
          `cache_creation=${acct.totalCacheCreationInputTokens}, ` +
          `cache_read=${acct.totalCacheReadInputTokens}, ` +
          `reasoning=${acct.totalReasoningOutputTokens}, ` +
          `total_tokens=${acct.totalInputTokens + acct.totalOutputTokens + acct.totalCacheCreationInputTokens + acct.totalCacheReadInputTokens}`,
      );
    }
    console.log(`[DEBUG] ====================================================`);
  }

  get accountCount(): number {
    return this.accounts.size;
  }

  /** Returns all currently loaded accounts (with device IDs and credentials). */
  getAllAccounts(): AvailableAccount[] {
    const out: AvailableAccount[] = [];
    for (const email of this.accountOrder) {
      const acct = this.accounts.get(email);
      if (acct) {
        out.push(buildAvailableAccount(this.authDir, email, acct.token, this.provider));
      }
    }
    return out;
  }

  private shouldRefresh(acct: AccountState, now: number): boolean {
    // A cooldown means a recent attempt already failed (backoff) or the
    // refresh token was declared permanently unusable (terminal, 24h). In
    // both cases hammering the upstream every REFRESH_CHECK_INTERVAL_MS
    // achieves nothing but log noise and extra load on the provider — wait
    // out the cooldown before trying again.
    if (acct.cooldownUntil > now) return false;
    // Paused by the operator: no refresh call either (the token is renewed on resume).
    if (this.paused.has(acct.token.email)) return false;
    const policy = this.refreshPolicy;
    if (policy.kind === "expires-lead") {
      const expiresAt = new Date(acct.token.expiresAt).getTime();
      return expiresAt - now <= policy.leadMs;
    }
    // since-last-refresh: refresh when lastRefreshAt is older than maxAgeMs.
    // No timestamp known → treat as "fresh" (just loaded; give it time).
    if (!acct.lastRefreshAt) return false;
    const last = new Date(acct.lastRefreshAt).getTime();
    return now - last >= policy.maxAgeMs;
  }

  private async refreshAll(): Promise<void> {
    if (this.refreshing) return;
    this.refreshing = true;
    try {
      const now = Date.now();
      for (const acct of this.accounts.values()) {
        if (this.shouldRefresh(acct, now)) {
          await this.refreshAccount(acct.token.email);
        }
      }
    } finally {
      this.refreshing = false;
    }
  }

  private async performRefresh(acct: AccountState): Promise<boolean> {
    try {
      console.log(
        `[DEBUG] [${this.provider}] refreshing token for ${acct.token.email}…`,
      );
      const refreshed = await this.refreshFn(acct.token.refreshToken);
      const refreshAt = new Date().toISOString();
      // Compose the new token preserving fields the provider may not return.
      // Fields a provider leaves undefined on refresh must not erase stored ones.
      const returned = Object.fromEntries(
        Object.entries(refreshed).filter(([, v]) => v !== undefined),
      ) as Partial<TokenData>;
      const newToken: TokenData = {
        ...acct.token,
        ...returned,
        // The email is the account's key (this.accounts, accountOrder, token file name):
        // never take it from a refresh, which may answer "unknown" when the provider's
        // identity lookup fails (e.g. Google userinfo 5xx) and would orphan the account.
        email: acct.token.email,
        provider: this.provider,
        // Some providers omit accountUuid on refresh — keep the original.
        accountUuid: refreshed.accountUuid || acct.token.accountUuid,
        lastRefreshAt: refreshAt,
      };
      // Persist BEFORE mutating in-memory state or releasing the lock — if the
      // disk write fails we want the old token to remain in-memory so the next
      // attempt can retry from a known state.
      saveToken(this.authDir, newToken);
      acct.token = newToken;
      acct.cooldownUntil = 0;
      acct.failureCount = 0;
      acct.lastFailureKind = null;
      acct.lastError = null;
      acct.lastFailureAt = null;
      acct.lastSuccessAt = refreshAt;
      acct.lastRefreshAt = refreshAt;
      console.log(
        `[DEBUG] [${this.provider}] token refreshed for ${newToken.email}, expires ${newToken.expiresAt}`,
      );
      return true;
    } catch (err: any) {
      if (err instanceof RefreshTokenExhaustedError) {
        // Terminal — refresh token cannot be reused. Long cooldown + clear
        // operator-facing message; don't keep hammering the upstream.
        const message = `refresh token ${err.reason}; re-run \`oauth2api --login --provider=${this.provider}\` to re-authorize`;
        acct.failureCount++;
        acct.totalFailures++;
        acct.lastFailureKind = "auth";
        acct.lastFailureAt = new Date().toISOString();
        acct.lastError = message;
        acct.cooldownUntil = Date.now() + REAUTH_COOLDOWN_MS;
        console.error(
          `[${this.provider}] account ${acct.token.email} needs re-auth: ${message}`,
        );
      } else {
        this.recordFailure(acct.token.email, "auth", err.message);
        console.error(
          `[${this.provider}] token refresh failed for ${acct.token.email}: ${err.message}`,
        );
      }
      return false;
    } finally {
      // Release the lock LAST so concurrent waiters always observe a completed
      // refresh (success: new token persisted; failure: cooldown set).
      acct.refreshPromise = null;
    }
  }

  private createAccountState(token: TokenData): AccountState {
    return {
      token,
      cooldownUntil: 0,
      failureCount: 0,
      lastFailureKind: null,
      lastError: null,
      lastFailureAt: null,
      lastSuccessAt: null,
      // Seed from the persisted last_refresh so refresh policies that depend
      // on the timestamp (e.g. codex's since-last-refresh) work after a restart.
      lastRefreshAt: token.lastRefreshAt ?? null,
      totalRequests: 0,
      totalSuccesses: 0,
      totalFailures: 0,
      totalInputTokens: 0,
      totalOutputTokens: 0,
      totalCacheCreationInputTokens: 0,
      totalCacheReadInputTokens: 0,
      totalReasoningOutputTokens: 0,
      refreshPromise: null,
    };
  }
}
