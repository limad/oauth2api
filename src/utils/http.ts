import { Response as ExpressResponse } from "express";
import {
  AccountFailureKind,
  AccountManager,
  AccountResult,
  AvailableAccount,
  MAX_RESET_HINT_MS,
} from "../accounts/manager";
import { ProviderId } from "../auth/types";
import { Config, isDebugLevel } from "../config";
import { comboFallbackKind, deferToNextComboMember } from "./combo";
import { noteAttempt, noteRequestError, requestPolicy } from "./request-policy";

export const MAX_RETRIES = 3;
export const RETRYABLE_STATUSES = new Set([429, 500, 502, 503, 504]);

export function classifyFailure(status: number): AccountFailureKind {
  if (status === 429) return "rate_limit";
  if (status === 401) return "auth";
  if (status === 403) return "forbidden";
  return "server";
}

/**
 * Detects a bare Google Code Assist 429 (`status: "RESOURCE_EXHAUSTED"` with no
 * `error.details`), which Google sometimes returns when rejecting a request
 * payload regardless of account quota. Real quota exhaustion carries structured
 * `error.details` (`google.rpc.ErrorInfo` / `google.rpc.RetryInfo`).
 */
export function isAmbiguousGoogle429(status: number, body: string): boolean {
  if (status !== 429 || !body) return false;
  try {
    const parsed = JSON.parse(body);
    const err = parsed?.error;
    if (!err || typeof err !== "object") return false;
    if (err.status !== "RESOURCE_EXHAUSTED") return false;
    if (Array.isArray(err.details)) return err.details.length === 0;
    return !err.details;
  } catch {
    return false;
  }
}

/**
 * Google suspends an account it judges in breach of its terms with a 403
 * PERMISSION_DENIED carrying `google.rpc.ErrorInfo` reason TOS_VIOLATION
 * (Antigravity, CLIProxyAPI 5a351d95). Retrying it every hour only adds calls
 * from a flagged account: it is paused for MAX_RESET_HINT_MS instead, until a
 * re-login replaces the token (the reload clears the cooldown).
 */
export function isGoogleTosViolation(status: number, body: string): boolean {
  if (status !== 403 || !body) return false;
  try {
    const details = JSON.parse(body)?.error?.details;
    return (
      Array.isArray(details) &&
      details.some(
        (d: any) =>
          d?.["@type"] === "type.googleapis.com/google.rpc.ErrorInfo" &&
          typeof d.reason === "string" &&
          d.reason.toUpperCase() === "TOS_VIOLATION",
      )
    );
  } catch {
    return false;
  }
}

/**
 * Header set on a Response the proxy builds itself (never by an upstream) to say
 * "this request failed, the account is fine": surfaced to the client with no
 * cooldown and no retry, like `requestErrorStatuses`. Its value is the stats
 * failure kind (e.g. "empty_output").
 */
export const REQUEST_ERROR_HEADER = "x-oauth2api-request-error";

/**
 * Account profile asked by the client. `x-oauth2api-profile` is the header;
 * the former `x-auth2api-profile` is still read so existing clients keep
 * working.
 */
export function profileHeader(req: { header(name: string): string | undefined }): string | undefined {
  return req.header("x-oauth2api-profile") || req.header("x-auth2api-profile") || undefined;
}

/**
 * Providers whose 429 limits cover the whole account. Claude and Gemini/Antigravity
 * also have per-model limits: pausing the account until a model's reset would block
 * the other models, so they keep the short backoff.
 */
const ACCOUNT_WIDE_LIMIT_PROVIDERS: ReadonlySet<ProviderId> = new Set<ProviderId>([
  "codex",
  "copilot",
  "cursor",
  "mistral",
]);

/**
 * When the upstream says a rate-limited account is usable again (epoch ms), or null:
 * `Retry-After` (seconds or HTTP date), Codex `error.resets_at` (epoch seconds) or
 * `error.resets_in_seconds`. The latest date wins.
 */
export function upstreamResetAt(
  headers: { get(name: string): string | null },
  body: string,
  now: number = Date.now(),
): number | null {
  const hints: number[] = [];
  const ra = headers.get("retry-after")?.trim();
  if (ra) {
    if (/^\d+(\.\d+)?$/.test(ra)) hints.push(now + parseFloat(ra) * 1000);
    else hints.push(Date.parse(ra));
  }
  let err: any = null;
  try {
    err = body ? JSON.parse(body)?.error : null;
  } catch {
    err = null;
  }
  if (err && typeof err === "object") {
    if (typeof err.resets_at === "number") hints.push(err.resets_at * 1000);
    if (typeof err.resets_in_seconds === "number") hints.push(now + err.resets_in_seconds * 1000);
  }
  const valid = hints.filter((t) => Number.isFinite(t) && t > now);
  return valid.length ? Math.max(...valid) : null;
}

/** Reset hint to pause the account with, only for account-wide limits (see above). */
export function accountResetAt(
  provider: ProviderId,
  status: number,
  headers: { get(name: string): string | null },
  body: string,
  now: number = Date.now(),
): number | null {
  if (status !== 429 || !ACCOUNT_WIDE_LIMIT_PROVIDERS.has(provider)) return null;
  return upstreamResetAt(headers, body, now);
}

const FAILURE_RESPONSES: Record<
  AccountFailureKind,
  { status: number; message: string }
> = {
  rate_limit: {
    status: 429,
    message: "Rate limited on the configured account",
  },
  auth: {
    status: 503,
    message: "Configured account requires re-authentication",
  },
  forbidden: { status: 503, message: "Configured account is forbidden" },
  server: { status: 503, message: "Upstream server temporarily unavailable" },
  network: { status: 503, message: "Upstream network temporarily unavailable" },
  paused: { status: 503, message: "Configured account is paused by the operator" },
};

function statsContext(resp: ExpressResponse): any {
  return (resp.locals as any)?.stats;
}

function tagStatsFailure(
  resp: ExpressResponse,
  failureKind: string | null,
  provider?: ProviderId,
): void {
  const ctx = statsContext(resp);
  if (!ctx) return;
  ctx.failureKind = failureKind;
  if (provider) ctx.provider = provider;
}

export function accountUnavailable(
  resp: ExpressResponse,
  result: Extract<AccountResult, { account: null }>,
  provider: ProviderId,
): void {
  const { failureKind, retryAfterMs } = result;
  tagStatsFailure(resp, failureKind || "no_account", provider);
  noteRequestError(resp, failureKind || "no_account");
  // Combo: every account of this member is paused (or none is loaded): next member, no upstream call.
  const status = failureKind ? FAILURE_RESPONSES[failureKind].status : 503;
  if (deferToNextComboMember(resp, status, failureKind || "no_account")) return;

  // No accounts at all for this provider.
  if (!failureKind) {
    resp.status(503).json({
      error: {
        message: `No ${provider} accounts loaded. Run: oauth2api --login --provider=${provider}`,
        type: "no_account_for_provider",
        provider,
      },
    });
    return;
  }

  const { message } = FAILURE_RESPONSES[failureKind];
  if (retryAfterMs && retryAfterMs > 0) {
    resp.setHeader(
      "Retry-After",
      Math.max(1, Math.ceil(retryAfterMs / 1000)).toString(),
    );
  }
  resp.status(status).json({ error: { message } });
}

export interface ProxyOptions {
  manager: AccountManager;
  upstream: (
    account: AvailableAccount,
    signal: AbortSignal,
  ) => Promise<Response>;
  success: (upstream: Response, account: AvailableAccount) => Promise<void>;
  /**
   * Optional translator from upstream error body to client-format error body.
   * Required when the inbound and outbound formats differ (e.g. OpenAI Chat
   * client hitting Anthropic upstream) so we don't leak provider-shaped errors.
   */
  errorAdapter?: (status: number, body: string) => any;
  maxRetries?: number;
  profile?: string;
  /** Restricts rotation to accounts that can serve the requested model (Gemini/Antigravity catalogue differs per plan). */
  accountFilter?: (email: string) => boolean;
  /**
   * Upstream statuses that mean "this request is refused", not "this account is
   * unusable": no cooldown, no retry, surfaced to the client. Mistral answers 403
   * for one model or feature (e.g. Labs models not enabled) while the key still
   * serves every other model.
   */
  requestErrorStatuses?: readonly number[];
}

function waitForRetry(ms: number, signal: AbortSignal): Promise<boolean> {
  if (signal.aborted) return Promise.resolve(false);

  return new Promise((resolve) => {
    const timer = setTimeout(() => {
      cleanup();
      resolve(true);
    }, ms);
    const onAbort = () => {
      cleanup();
      resolve(false);
    };
    const cleanup = () => {
      clearTimeout(timer);
      signal.removeEventListener("abort", onAbort);
    };

    signal.addEventListener("abort", onAbort, { once: true });
  });
}

function ambiguous429RejectionBody(count: number): string {
  return JSON.stringify({
    error: {
      message: `Google a refusé cette requête (429 RESOURCE_EXHAUSTED sans détail de quota) sur ${count} comptes : rejet probablement lié au contenu de la requête, comptes non mis en pause`,
      type: "upstream_request_rejected",
    },
  });
}

export async function proxyWithRetry(
  tag: string,
  resp: ExpressResponse,
  config: Config,
  options: ProxyOptions,
): Promise<void> {
  const { manager } = options;
  // jeeai-v1 (see request-policy.ts): at most two upstream calls, no failover after
  // 401/403, one rotation after a quota 429, one same-account retry after 5xx/network.
  const strict = requestPolicy(resp) === "jeeai-v1";
  const maxRetries = strict ? 2 : options.maxRetries ?? MAX_RETRIES;
  let lastFailure: string | null = null;
  // jeeai-v1: account to call again (5xx, network, refreshed 401), and accounts already called.
  let retrySame: AvailableAccount | null = null;
  const tried = new Set<string>();
  let lastStatus = 500;
  let lastErrBody = "";
  let lastRetryAfter: string | null = null;
  let lastProxyRequestError: string | null = null;
  const refreshedAccounts = new Set<string>();
  const ambiguousAccounts: string[] = [];

  const requestController = new AbortController();
  const abortRequest = () => {
    if (!requestController.signal.aborted) {
      requestController.abort(new Error("client disconnected"));
    }
  };
  resp.on("close", abortRequest);

  // Move on to another account after an account-level refusal (401/403), without
  // waiting: only when attempts remain, the request is not pinned to one account
  // (profile) and an account is still available.
  const canFailOver = (
    attempt: number,
    accept: ((email: string) => boolean) | undefined,
  ): boolean =>
    !strict &&
    !options.profile &&
    attempt < maxRetries - 1 &&
    !requestController.signal.aborted &&
    manager.hasAvailableAccount(accept);

  try {
    for (let attempt = 0; attempt < maxRetries; attempt++) {
      const accountFilter =
        ambiguousAccounts.length > 0
          ? (email: string) =>
              !ambiguousAccounts.includes(email) &&
              (!options.accountFilter || options.accountFilter(email))
          : options.accountFilter;
      const reused = retrySame !== null;
      const result: AccountResult = retrySame
        ? { account: retrySame }
        : options.profile
          ? manager.getAccountByProfileId(options.profile)
          : manager.getNextAccount(
              strict && tried.size > 0
                ? (email: string) => !tried.has(email) && (!accountFilter || accountFilter(email))
                : accountFilter,
            );
      retrySame = null;
      if (!result.account) {
        if (ambiguousAccounts.length > 0) {
          if (isDebugLevel(config.debug, "errors")) {
            console.error(
              `${tag} ambiguous Google 429 on ${ambiguousAccounts.join(", ")} and no other account available: rejecting request without account cooldown`,
            );
          }
          lastStatus = 429;
          lastRetryAfter = null;
          lastErrBody = ambiguous429RejectionBody(ambiguousAccounts.length);
          tagStatsFailure(resp, "request_rejected", manager.provider);
          break;
        }
        return accountUnavailable(resp, result, manager.provider);
      }
      const account: AvailableAccount = result.account;
      // jeeai-v1 rotation: getNextAccount falls back to any account when the filter
      // matches none, so it may hand back the account that just failed.
      if (strict && !reused && tried.has(account.token.email)) break;
      // getNextAccount ignores a filter that matches no account, so it can hand
      // back an already-rejected account or one that cannot serve the model.
      if (
        ambiguousAccounts.length > 0 &&
        accountFilter &&
        !accountFilter(account.token.email)
      ) {
        if (isDebugLevel(config.debug, "errors")) {
          console.error(
            `${tag} ambiguous Google 429 on ${ambiguousAccounts.join(", ")} and no other eligible account: rejecting request without account cooldown`,
          );
        }
        lastStatus = 429;
        lastRetryAfter = null;
        lastErrBody = ambiguous429RejectionBody(ambiguousAccounts.length);
        tagStatsFailure(resp, "request_rejected", manager.provider);
        break;
      }
      manager.recordAttempt(account.token.email);
      tried.add(account.token.email);
      noteAttempt(resp, manager.profileIdForEmail?.(account.token.email) ?? "unknown");
      // Surface upstream account attribution to the per-request stats slot
      // (set by server.ts requireApiKey middleware). Done here so failure
      // paths and abandoned requests still get an account label, not just
      // success calls.
      const statsCtx = (resp.locals as any)?.stats;
      if (statsCtx) {
        statsCtx.accountEmail = account.token.email;
        statsCtx.provider = manager.provider;
      }

      let upstream: Response;
      try {
        upstream = await options.upstream(account, requestController.signal);
      } catch (err: any) {
        if (requestController.signal.aborted) return;
        tagStatsFailure(resp, "network", manager.provider);
        manager.recordFailure(account.token.email, "network", err.message);
        lastFailure = "network";
        if (isDebugLevel(config.debug, "errors")) {
          console.error(
            `${tag} attempt ${attempt + 1} network failure: ${err.message}`,
          );
        }
        if (attempt < maxRetries - 1) {
          const shouldContinue = await waitForRetry(
            (attempt + 1) * 1000,
            requestController.signal,
          );
          if (!shouldContinue) return;
          if (strict) retrySame = account;
          continue;
        }
        if (deferToNextComboMember(resp, 502, "network")) return;
        noteRequestError(resp, "network");
        resp.status(502).json({ error: { message: "Upstream network error" } });
        return;
      }

      if (upstream.ok) {
        if (ambiguousAccounts.length > 0) {
          if (isDebugLevel(config.debug, "errors")) {
            console.error(
              `${tag} retry succeeded on ${account.token.email}: recording rate_limit failure for ${ambiguousAccounts.join(", ")}`,
            );
          }
          for (const email of ambiguousAccounts) {
            manager.recordFailure(email, "rate_limit");
          }
        }
        tagStatsFailure(resp, null, manager.provider);
        try {
          await options.success(upstream, account);
        } catch (err: any) {
          if (requestController.signal.aborted || resp.destroyed) return;
          tagStatsFailure(resp, "handler_error", manager.provider);
          const message = err?.message || String(err);
          if (isDebugLevel(config.debug, "errors")) {
            console.error(`${tag} success handler failed: ${message}`);
          }
          if (!resp.headersSent) {
            resp
              .status(500)
              .json({ error: { message: "Internal server error" } });
          } else if (!resp.writableEnded) {
            resp.end();
          }
        }
        return;
      }

      lastStatus = upstream.status;
      const proxyRequestError = upstream.headers.get(REQUEST_ERROR_HEADER);
      lastProxyRequestError = proxyRequestError;
      const requestError =
        !!options.requestErrorStatuses?.includes(lastStatus) || !!proxyRequestError;
      tagStatsFailure(
        resp,
        proxyRequestError
          ? proxyRequestError
          : requestError
          ? "client_error"
          : lastStatus >= 400 && lastStatus < 500
            ? lastStatus === 401 || lastStatus === 403 || lastStatus === 429
              ? classifyFailure(lastStatus)
              : "client_error"
            : classifyFailure(lastStatus),
        manager.provider,
      );
      lastRetryAfter = upstream.headers.get("retry-after");
      try {
        lastErrBody = await upstream.text();
        if (isDebugLevel(config.debug, "errors")) {
          console.error(
            `${tag} attempt ${attempt + 1} failed (${lastStatus}): ${lastErrBody}`,
          );
        }
      } catch {
        /* ignore */
      }

      if (isAmbiguousGoogle429(lastStatus, lastErrBody)) {
        if (!ambiguousAccounts.includes(account.token.email)) {
          ambiguousAccounts.push(account.token.email);
        }
        // jeeai-v1: likely tied to the request itself, so no rotation and no cooldown.
        if (strict || ambiguousAccounts.length >= 2 || attempt >= maxRetries - 1) {
          if (isDebugLevel(config.debug, "errors")) {
            console.error(
              `${tag} ambiguous Google 429 on ${ambiguousAccounts.length} account(s) (${ambiguousAccounts.join(", ")}): rejecting request without account cooldown`,
            );
          }
          lastRetryAfter = null;
          lastErrBody = ambiguous429RejectionBody(ambiguousAccounts.length);
          tagStatsFailure(resp, "request_rejected", manager.provider);
          break;
        }
        if (isDebugLevel(config.debug, "errors")) {
          console.error(
            `${tag} ambiguous Google 429 on ${account.token.email}: deferring cooldown and retrying on another account`,
          );
        }
      } else if (lastStatus === 401) {
        // Only refresh once per account per proxy attempt. A second 401 after a
        // successful refresh usually means the cause isn't the access token (bad
        // header, account state, server-side issue) — refreshing again would
        // burn a freshly rotated refresh token for nothing, and on Codex this
        // races with the documented refresh_token_reused failure mode
        // (openai/codex#10332).
        if (!refreshedAccounts.has(account.token.email)) {
          refreshedAccounts.add(account.token.email);
          const refreshed = await manager.refreshAccount(account.token.email);
          if (refreshed) {
            // jeeai-v1: the call after the refresh counts, on the same account.
            if (strict) {
              if (attempt >= maxRetries - 1) break;
              retrySame = manager.getAccountByProfileId(manager.profileIdForEmail(account.token.email)).account ?? null;
              if (!retrySame) break;
              continue;
            }
            attempt--;
            continue;
          }
          // Refresh failed: performRefresh already paused the account.
        } else {
          // Still 401 with a fresh token: the account itself is refused (revoked,
          // entitlement removed). Pause it, or every request would pick it again
          // and spend one more refresh.
          manager.recordFailure(account.token.email, "auth", lastErrBody.slice(0, 200));
        }
        // The paused account is skipped from now on: serve this request elsewhere.
        if (canFailOver(attempt, accountFilter)) continue;
      } else if (requestError) {
        break;
      } else if (
        lastStatus === 403 ||
        lastStatus === 429 ||
        lastStatus >= 500
      ) {
        // Account-level failures: cooldown, may retry on another account. A 429
        // that says when the account resets pauses it until then (account-wide limits only).
        const tosViolation = isGoogleTosViolation(lastStatus, lastErrBody);
        if (tosViolation) {
          console.error(
            `${tag} account ${account.token.email} suspended by Google (403 TOS_VIOLATION): paused until re-login`,
          );
        }
        manager.recordFailure(
          account.token.email,
          classifyFailure(lastStatus),
          tosViolation ? "TOS_VIOLATION" : undefined,
          tosViolation
            ? Date.now() + MAX_RESET_HINT_MS
            : accountResetAt(manager.provider, lastStatus, upstream.headers, lastErrBody),
        );
        // TOS_VIOLATION: never fail over. The other accounts of the provider share
        // what got this one flagged; trying them only risks their suspension too.
        if (tosViolation) {
          manager.suspendProvider(account.token.email, Date.now() + MAX_RESET_HINT_MS);
          lastFailure = "tos_violation";
          break;
        }
        if (strict) {
          if (lastStatus === 403) break;
          // Quota 429: one rotation, never back to an account already called.
          if (lastStatus === 429) {
            if (
              !options.profile &&
              attempt < maxRetries - 1 &&
              !requestController.signal.aborted &&
              manager.hasAvailableAccount((e) => !tried.has(e) && (!accountFilter || accountFilter(e))) &&
              manager.getAllAccounts().some((a) => !tried.has(a.token.email) && (!accountFilter || accountFilter(a.token.email)))
            ) {
              continue;
            }
            break;
          }
          // 5xx: one retry on the same account.
          if (attempt < maxRetries - 1) {
            const shouldContinue = await waitForRetry(1000, requestController.signal);
            if (!shouldContinue) return;
            retrySame = account;
            continue;
          }
          break;
        }
        // 403 is not retried on the same account, but the account is now paused:
        // another one may serve the request.
        if (lastStatus === 403 && canFailOver(attempt, accountFilter)) continue;
      }
      // Other 4xx (400, 404, 422, …) are client request errors — the account is
      // healthy, the request body is bad. Do NOT cool down the account, and do
      // NOT retry; surface the upstream error to the client immediately.

      if (!RETRYABLE_STATUSES.has(lastStatus)) break;
      if (attempt < maxRetries - 1) {
        const shouldContinue = await waitForRetry(
          (attempt + 1) * 1000,
          requestController.signal,
        );
        if (!shouldContinue) return;
      }
    }
  } finally {
    resp.off("close", abortRequest);
  }

  // Client already gone — don't try to write the terminal error response.
  if (
    requestController.signal.aborted ||
    resp.destroyed ||
    resp.writableEnded
  ) {
    return;
  }

  // Combo: a failure another member may not share (quota, outage, account or model refusal).
  const fallbackKind = comboFallbackKind(lastStatus, lastErrBody, lastProxyRequestError);
  if (fallbackKind && deferToNextComboMember(resp, lastStatus, fallbackKind)) return;

  // Forward upstream Retry-After verbatim — most useful on 429.
  if (lastRetryAfter) resp.setHeader("Retry-After", lastRetryAfter);
  noteRequestError(resp, lastFailure ?? (resp.locals as any)?.stats?.failureKind ?? lastProxyRequestError ?? `upstream_${lastStatus}`);

  // Translate upstream error body if an adapter is provided. This prevents
  // provider-shaped errors (e.g. Anthropic JSON, Codex JSON) leaking into a
  // client expecting OpenAI Chat error shape.
  const adapter = options.errorAdapter;
  if (adapter) {
    try {
      const translated = adapter(lastStatus, lastErrBody);
      resp.status(lastStatus).json(translated);
      return;
    } catch {
      // fall through to default handling
    }
  }

  try {
    const parsed = lastErrBody ? JSON.parse(lastErrBody) : null;
    if (parsed && typeof parsed === "object") {
      resp.status(lastStatus).json(parsed);
    } else {
      resp
        .status(lastStatus)
        .json({ error: { message: "Upstream request failed" } });
    }
  } catch {
    resp
      .status(lastStatus)
      .json({ error: { message: "Upstream request failed" } });
  }
}
