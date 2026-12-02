import type { Request, Response } from "express";
import { echoRequestedModel } from "./model-echo";

/**
 * `model-combos` (name -> ordered list of 2 to 5 models): a client asks for the combo name and the
 * proxy serves the request with the first member that can take it. When a member fails in a way
 * another provider would not (no account available, 429, 5xx, account refusal, model refusal), the
 * same client request is replayed through the same handler with the next member, as long as nothing
 * has been sent to the client yet. Errors caused by the request itself (400, 404, 413, 422, context
 * too long, proxy-built request errors) are returned as is: they would fail on every member.
 * Without any combo configured no code path changes.
 */

export const COMBO_MIN_MEMBERS = 2;
export const COMBO_MAX_MEMBERS = 5;
/** Response header naming the model that really served a combo request. */
export const SERVED_MODEL_HEADER = "x-oauth2api-served-model";

export type ComboTable = Map<string, string[]>;

export interface ComboSkip {
  model: string;
  status: number;
  kind: string;
}

export interface ComboContext {
  name: string;
  members: string[];
  index: number;
  tried: ComboSkip[];
  deferred: ComboSkip | null;
}

function membersOf(value: unknown): string[] | null {
  if (typeof value === "string") return value.split(",").map((m) => m.trim());
  if (Array.isArray(value)) return value.map((m) => String(m).trim());
  return null;
}

/**
 * Validates the raw `model-combos` value. Members may be aliases (resolved to their target here);
 * a combo is dropped, with a warning, if it is also an alias, contains a combo, or does not have
 * 2 to 5 distinct members.
 */
export function normalizeCombos(
  raw: unknown,
  aliases: Record<string, string>,
  warn: (msg: string) => void = (m) => console.warn(m),
): Record<string, string[]> {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return {};
  const entries = Object.entries(raw as Record<string, unknown>).map(
    ([k, v]) => [String(k).trim(), membersOf(v)] as const,
  );
  const names = new Set(entries.map(([k]) => k));
  const out: Record<string, string[]> = {};
  for (const [name, list] of entries) {
    if (!name || !list) {
      warn(`model-combos: ignored entry "${name}" (expected a list of models)`);
      continue;
    }
    if (Object.prototype.hasOwnProperty.call(aliases, name)) {
      warn(`model-combos: ignored combo "${name}" (also a model alias)`);
      continue;
    }
    const members: string[] = [];
    let nested: string | null = null;
    for (const m of list) {
      if (!m) continue;
      if (names.has(m)) {
        nested = m;
        break;
      }
      const real = Object.prototype.hasOwnProperty.call(aliases, m) ? aliases[m] : m;
      if (!members.includes(real)) members.push(real);
    }
    if (nested) {
      warn(`model-combos: ignored combo "${name}" (contains combo "${nested}")`);
      continue;
    }
    if (members.length < COMBO_MIN_MEMBERS || members.length > COMBO_MAX_MEMBERS) {
      warn(
        `model-combos: ignored combo "${name}" (${members.length} distinct model(s), ${COMBO_MIN_MEMBERS} to ${COMBO_MAX_MEMBERS} expected)`,
      );
      continue;
    }
    out[name] = members;
  }
  return out;
}

/** Drops the combos named like a real model of the catalogue (the model must stay reachable). */
export function dropShadowingCombos(
  combos: ComboTable,
  modelIds: Iterable<string>,
  log: (msg: string) => void = (m) => console.error(m),
): void {
  if (combos.size === 0) return;
  for (const id of modelIds) {
    if (combos.delete(id)) {
      log(`[combo] "${id}" is also a model id: combo disabled until the configuration is fixed`);
    }
  }
}

function comboContext(res: Response): ComboContext | undefined {
  return (res.locals as any)?.combo;
}

/**
 * Failure kind that lets a combo move to its next member, or null when the error belongs to the
 * request and must reach the client. `proxyRequestError` is the kind carried by a response the
 * proxy built itself to reject the request (e.g. Gemini `empty_output`): never a fallback case.
 */
export function comboFallbackKind(
  status: number,
  body: string,
  proxyRequestError: string | null = null,
): string | null {
  if (proxyRequestError) return null;
  if (status === 429) return "rate_limit";
  if (status >= 500) return "server";
  if (status === 401) return "auth";
  if (status === 403) return "forbidden";
  if (!body) return null;
  // Refusals of the model by the account's plan or client version: another member can serve.
  if (/not supported when using Codex with a ChatGPT account/i.test(body)) return "codex_version_gate";
  try {
    const code = JSON.parse(body)?.error?.code;
    if (typeof code === "string" && (/_CHANGEABLE$/.test(code) || code === "ERROR_GPT_4_VISION_PREVIEW_RATE_LIMIT")) {
      return "model_refused";
    }
  } catch {
    /* not JSON */
  }
  return null;
}

/**
 * Called where proxyWithRetry would write its final error. Returns true (and writes nothing) when
 * the request runs a combo with a member left and nothing has reached the client yet.
 */
export function deferToNextComboMember(res: Response, status: number, kind: string): boolean {
  const ctx = comboContext(res);
  if (!ctx || ctx.index >= ctx.members.length - 1) return false;
  if (res.headersSent || res.writableEnded || res.destroyed) return false;
  ctx.deferred = { model: ctx.members[ctx.index], status, kind };
  return true;
}

type Handler = (req: Request, res: Response) => Promise<void>;

/**
 * Wraps a route handler: a request whose `model` is a combo name is replayed member by member
 * (a fresh copy of the client body each time: handlers and cloaking modify it in place). With
 * `firstMemberOnly` (count_tokens) the first member answers, without fallback.
 */
export function withCombos(
  combos: ComboTable,
  handler: Handler,
  opts: { firstMemberOnly?: boolean; log?: (msg: string) => void } = {},
): Handler {
  if (combos.size === 0) return handler;
  const log = opts.log ?? ((m: string) => console.log(m));
  return async (req, res) => {
    const name = req.body && typeof req.body === "object" ? req.body.model : undefined;
    const members = typeof name === "string" ? combos.get(name) : undefined;
    if (!members) return handler(req, res);
    echoRequestedModel(res, name);
    if (opts.firstMemberOnly) {
      req.body.model = members[0];
      res.setHeader(SERVED_MODEL_HEADER, members[0]);
      return handler(req, res);
    }

    const original = structuredClone(req.body);
    const ctx: ComboContext = { name, members, index: 0, tried: [], deferred: null };
    (res.locals as any).combo = ctx;
    const stats = (res.locals as any).stats;
    if (stats) {
      stats.combo = name;
      stats.comboTried = ctx.tried;
    }
    for (let i = 0; i < members.length; i++) {
      ctx.index = i;
      ctx.deferred = null;
      req.body = structuredClone(original);
      req.body.model = members[i];
      if (stats) {
        stats.accountEmail = null;
        stats.failureKind = null;
        stats.usage = null;
      }
      res.removeHeader("Retry-After");
      res.setHeader(SERVED_MODEL_HEADER, members[i]);
      await handler(req, res);
      const skip = ctx.deferred as ComboSkip | null;
      if (!skip) return;
      ctx.tried.push(skip);
      const line = `[combo] ${name}: ${skip.model} ${skip.status} ${skip.kind} -> ${members[i + 1]}`;
      // A Codex version refusal usually means a stale pinned client version in the config.
      log(skip.kind === "codex_version_gate" ? `WARNING: ${line} (check cloaking.codex.cli-version)` : line);
    }
  };
}
