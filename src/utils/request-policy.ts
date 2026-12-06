import { randomUUID } from "crypto";

/**
 * Retry policy chosen by the client, per request (`X-Oauth2Api-Policy`).
 *
 * - `default`: the historical behaviour (up to MAX_RETRIES, failover between
 *   accounts of the provider after 401/403/429/5xx).
 * - `jeeai-v1`: for agent clients that must know exactly what was sent upstream
 *   (JeeAi). At most two upstream calls:
 *   - 400 and other request errors: one call, the refusal is returned;
 *   - 429 on an account quota: one rotation to another available account;
 *   - ambiguous 429 (Google RESOURCE_EXHAUSTED without detail): stop, no rotation;
 *   - 401: no failover, at most one refresh of the same account, then one call (counted);
 *   - 403: no failover, no retry; TOS_VIOLATION also pauses the provider;
 *   - network error, timeout, 5xx: at most one retry on the same account
 *     (the client is told through `X-Oauth2Api-Attempts`: the first call may be billed).
 *   Combos are left as they are: a combo only runs when the client names it.
 *
 * An unknown policy is refused (400) rather than silently served with `default`:
 * a client that asked for a policy must not get another one.
 */
export type RequestPolicy = "default" | "jeeai-v1";

export const SUPPORTED_POLICIES: readonly RequestPolicy[] = ["jeeai-v1"];

export const POLICY_HEADER = "x-oauth2api-policy";
export const RUN_ID_HEADER = "x-jeeai-run-id";

/** Response headers, readable before the first byte of a stream. */
export const TELEMETRY_HEADERS = {
  requestId: "X-Oauth2Api-Request-Id",
  policy: "X-Oauth2Api-Policy",
  servedModel: "X-Oauth2Api-Served-Model",
  accountId: "X-Oauth2Api-Account-Id",
  attempts: "X-Oauth2Api-Attempts",
  requestError: "X-Oauth2Api-Request-Error",
} as const;

export interface PolicyLocals {
  policy: RequestPolicy;
  requestId: string;
  runId: string | null;
  /** Upstream calls made for this request, combo members included. */
  attempts: number;
}

type ResLike = {
  locals: Record<string, any>;
  headersSent: boolean;
  setHeader(name: string, value: string): unknown;
};

export function parsePolicy(value: string | undefined): RequestPolicy | null {
  if (value === undefined || value.trim() === "") return "default";
  const v = value.trim().toLowerCase();
  return (SUPPORTED_POLICIES as readonly string[]).includes(v) ? (v as RequestPolicy) : null;
}

/** Run id given by the client: kept for stats correlation only, never sent upstream. */
export function parseRunId(value: string | undefined): string | null {
  if (!value) return null;
  const v = value.trim();
  return /^[A-Za-z0-9._:-]{1,64}$/.test(v) ? v : null;
}

/** Seeds the per-request policy slot and the headers known before any upstream call. */
export function initRequestPolicy(
  res: ResLike,
  policy: RequestPolicy,
  runId: string | null,
): PolicyLocals {
  const slot: PolicyLocals = { policy, requestId: randomUUID(), runId, attempts: 0 };
  res.locals.oauth2api = slot;
  res.setHeader(TELEMETRY_HEADERS.requestId, slot.requestId);
  res.setHeader(TELEMETRY_HEADERS.policy, policy);
  return slot;
}

export function policySlot(res: { locals?: Record<string, any> }): PolicyLocals | undefined {
  return res.locals?.oauth2api;
}

export function requestPolicy(res: { locals?: Record<string, any> }): RequestPolicy {
  return policySlot(res)?.policy ?? "default";
}

function setIfOpen(res: ResLike, name: string, value: string): void {
  if (!res.headersSent) res.setHeader(name, value);
}

/** One more upstream call, made with the account whose profile id is given. */
export function noteAttempt(res: ResLike, accountId: string): void {
  const slot = policySlot(res);
  if (slot) {
    slot.attempts++;
    setIfOpen(res, TELEMETRY_HEADERS.attempts, String(slot.attempts));
  }
  setIfOpen(res, TELEMETRY_HEADERS.accountId, accountId);
}

export function noteServedModel(res: ResLike, model: string): void {
  setIfOpen(res, TELEMETRY_HEADERS.servedModel, model);
}

export function noteRequestError(res: ResLike, kind: string): void {
  setIfOpen(res, TELEMETRY_HEADERS.requestError, kind);
}
