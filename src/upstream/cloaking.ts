import crypto from "crypto";
import { Request } from "express";
import type { Config } from "../config";
import { AvailableAccount } from "../accounts/manager";
import { extractApiKey, hashApiKey } from "../utils/common";
import {
  getSessionID,
  DEFAULT_CLI_VERSION,
  DEFAULT_ENTRYPOINT,
} from "./anthropic-api";
import { applyAutoCache } from "./auto-cache";

/**
 * Fingerprint algorithm — exact replica of Claude Code's utils/fingerprint.ts
 *
 * Algorithm: SHA256(SALT + msg[4] + msg[7] + msg[20] + version).slice(0, 3)
 * The salt and char indices must match the backend validator exactly.
 */
const FINGERPRINT_SALT = "59cf53e54c78";

function extractFirstUserMessageText(messages: any[]): string {
  if (!Array.isArray(messages)) return "";
  const first = messages.find((m: any) => m.role === "user");
  if (!first) return "";
  if (typeof first.content === "string") return first.content;
  if (Array.isArray(first.content)) {
    const textBlock = first.content.find((b: any) => b.type === "text");
    if (textBlock) return textBlock.text || "";
  }
  return "";
}

export function computeFingerprint(messageText: string, version: string): string {
  const indices = [4, 7, 20];
  const chars = indices.map((i) => messageText[i] || "0").join("");
  const input = `${FINGERPRINT_SALT}${chars}${version}`;
  return crypto.createHash("sha256").update(input).digest("hex").slice(0, 3);
}

function generateBillingHeader(
  messages: any[],
  version: string,
  entrypoint: string,
  workload?: string,
): string {
  const msgText = extractFirstUserMessageText(messages);
  const fp = computeFingerprint(msgText, version);

  // cc_workload: optional workload tag (e.g., for cron-initiated requests)
  const workloadPair = workload ? ` cc_workload=${workload};` : "";

  return `x-anthropic-billing-header: cc_version=${version}.${fp}; cc_entrypoint=${entrypoint};${workloadPair}`;
}

/**
 * Build metadata.user_id — JSON-stringified object matching real Claude Code.
 *
 * - device_id: fixed per oauth2api instance (one "installation")
 * - account_uuid: fixed per OAuth account
 * - session_id: varies per API key (each downstream user = separate CLI session)
 */
function buildUserId(
  deviceId: string,
  accountUuid: string,
  sessionId: string,
): string {
  return JSON.stringify({
    device_id: deviceId,
    account_uuid: accountUuid,
    session_id: sessionId,
  });
}

/** Checks if system block is a billing header */
function isBillingHeaderBlock(block: any): boolean {
  return (
    typeof block.text === "string" &&
    (block.text.includes("x-anthropic-billing-header") ||
      isStandaloneBillingBlock(block))
  );
}

const LEADING_BILLING_LINE_RE = /^(x-anthropic-billing-header:[^\n]*?)\r?\n/i;

/** A block holding the billing line alone (what Claude Code sends as system[0]). */
function isStandaloneBillingBlock(block: any): boolean {
  return (
    typeof block?.text === "string" &&
    /^x-anthropic-billing-header:[^\n]*$/i.test(block.text.trim())
  );
}

/**
 * Splits a leading billing line off the text blocks that carry more after it:
 * the first one becomes a standalone block (kept as the billing header), the
 * others are dropped. The rest of each text keeps its cache_control.
 */
function splitLeadingBillingLine(blocks: any[]): void {
  let billing: any = null;
  for (let i = 0; i < blocks.length; i++) {
    const block = blocks[i];
    if (block?.type !== "text" || typeof block.text !== "string") continue;
    const m = LEADING_BILLING_LINE_RE.exec(block.text);
    if (!m) continue;
    const rest = block.text.slice(m[0].length);
    if (!rest.trim()) continue;
    blocks[i] = { ...block, text: rest };
    if (!billing && !blocks.some(isStandaloneBillingBlock)) {
      billing = { type: "text", text: m[1] };
      blocks.unshift(billing);
      i++;
    }
  }
}

/** Checks if system block is the CLI prefix */
function isPrefixBlock(block: any): boolean {
  return (
    typeof block.text === "string" && block.text.includes("You are Claude Code")
  );
}

/**
 * Apply Claude Code cloaking to the request body.
 *
 * Supports two modes:
 * 1. OpenAI-compatible clients: Injects billing header, prefix, and metadata
 * 2. Claude Code CLI clients: Detects existing prefix/billing header, avoids duplication
 *
 * Always injects metadata.user_id (since external clients don't have the oauth2api device_id).
 */
export interface CloakingOptions {
  body?: any;
  request: Request;
  account: AvailableAccount;
  config: Config;
}

/**
 * Anthropic refuses a ttl="1h" cache_control placed after a 5m one (processing order:
 * tools, system, messages). The injected CLI prefix block must therefore not be 5m
 * when the client's own blocks use 1h (Claude Desktop / Claude Code do).
 */
function injectedPrefixCacheControl(body: any): { type: "ephemeral"; ttl?: "1h" } {
  const hasTtl = (blocks: any, ttl: string): boolean =>
    Array.isArray(blocks) &&
    blocks.some(
      (b) =>
        b?.cache_control?.ttl === ttl ||
        (Array.isArray(b?.content) && hasTtl(b.content, ttl)),
    );
  const hasShortCache = (blocks: any): boolean =>
    Array.isArray(blocks) &&
    blocks.some((b) => b?.cache_control && b.cache_control.ttl !== "1h");
  const later = [body.system, ...(body.messages ?? []).map((m: any) => m?.content)];
  const needs1h = later.some((blocks) => hasTtl(blocks, "1h"));
  if (needs1h && !hasShortCache(body.tools)) {
    return { type: "ephemeral", ttl: "1h" };
  }
  return { type: "ephemeral" };
}

/** Anthropic accepts at most 4 cache_control breakpoints per request. */
const MAX_CACHE_BREAKPOINTS = 4;

function countCacheBreakpoints(body: any): number {
  const count = (blocks: any): number =>
    Array.isArray(blocks)
      ? blocks.reduce(
          (n: number, b: any) =>
            n + (b?.cache_control ? 1 : 0) + count(b?.content),
          0,
        )
      : 0;
  return (
    count(body.tools) +
    count(body.system) +
    (body.messages ?? []).reduce(
      (n: number, m: any) => n + count(m?.content),
      0,
    )
  );
}

/** Blocks Anthropic cannot cache (a breakpoint on them is refused). */
const UNCACHEABLE_BLOCKS = new Set(["thinking", "redacted_thinking"]);

/**
 * Anthropic automatic caching: a top-level `cache_control` applies to the last
 * cacheable block and takes one of the 4 breakpoints. Moved onto that block here
 * so the breakpoint count, the auto cache and the injected prefix TTL all see it
 * (otherwise the auto cache adds up to 3 more and the request exceeds 4 -> 400).
 */
function materializeTopLevelCacheControl(body: any): void {
  const marker = body.cache_control;
  if (!marker) return;
  delete body.cache_control;
  const messages: any[] = Array.isArray(body.messages) ? body.messages : [];
  for (let i = messages.length - 1; i >= 0; i--) {
    const msg = messages[i];
    if (typeof msg?.content === "string") {
      if (!msg.content) continue;
      msg.content = [{ type: "text", text: msg.content, cache_control: marker }];
      return;
    }
    if (!Array.isArray(msg?.content)) continue;
    for (let j = msg.content.length - 1; j >= 0; j--) {
      const block = msg.content[j];
      if (!block || UNCACHEABLE_BLOCKS.has(block.type)) continue;
      if (!block.cache_control) block.cache_control = marker;
      return;
    }
  }
  // No cacheable message block: keep the client's intent on the last system block.
  if (typeof body.system === "string" && body.system) {
    body.system = [{ type: "text", text: body.system, cache_control: marker }];
  } else if (Array.isArray(body.system) && body.system.length > 0) {
    const last = body.system[body.system.length - 1];
    if (last && !last.cache_control) last.cache_control = marker;
  }
}

export function applyCloaking(options: CloakingOptions): any {
  const { request, account, config } = options;
  const body = structuredClone(options.body ?? request.body);
  const cloaking = config.cloaking;
  const cliVersion = cloaking["cli-version"] || DEFAULT_CLI_VERSION;
  const entrypoint = cloaking.entrypoint || DEFAULT_ENTRYPOINT;

  // --- System prompt injection ---
  // Ensures billing header and CLI prefix are present in the system blocks.
  // Claude Code CLI clients may already include these; if so, keep the originals.
  // For OpenAI-compatible clients we generate them from scratch.

  materializeTopLevelCacheControl(body);

  // Breakpoints set by the client itself, before anything is injected.
  const clientBreakpoints = countCacheBreakpoints(body);

  const existingSystem = body.system || [];
  const remaining: any[] = Array.isArray(existingSystem)
    ? [...existingSystem]
    : [{ type: "text", text: existingSystem }];

  // A client system text that starts with Claude Code's billing line (an OpenAI
  // client relaying Claude Code's prompt joins it with the rest) would put a
  // per-turn line into cached text and split the prompt cache: it is moved to
  // its own block, the only place Anthropic ignores it (9router 971ae638).
  splitLeadingBillingLine(remaining);

  // Extract existing billing header and prefix if present, removing them from remaining
  const billingIdx = remaining.findIndex(isBillingHeaderBlock);
  const billingBlock =
    billingIdx >= 0
      ? remaining.splice(billingIdx, 1)[0]
      : {
          type: "text",
          text: generateBillingHeader(
            body.messages || [],
            cliVersion,
            entrypoint,
          ),
        };

  const prefixIdx = remaining.findIndex(isPrefixBlock);
  // The injected prefix only gets a breakpoint while one is left: a client that
  // already uses all four would otherwise get a 400 for a fifth.
  const prefixBlock =
    prefixIdx >= 0
      ? remaining.splice(prefixIdx, 1)[0]
      : {
          type: "text",
          text: "You are Claude Code, Anthropic's official CLI for Claude.",
          ...(countCacheBreakpoints(body) < MAX_CACHE_BREAKPOINTS
            ? { cache_control: injectedPrefixCacheControl(body) }
            : {}),
        };

  // Reassemble: billing header (pos 0), prefix (pos 1), then the rest
  body.system = [billingBlock, prefixBlock, ...remaining];

  // --- Metadata injection ---
  // metadata.user_id identifies the device, account, and session to the upstream API.
  // Claude Code CLI clients may pass a session ID header; otherwise we derive one
  // from the downstream API key so each user gets a stable, rotating session.

  const apiKeyHash = hashApiKey(extractApiKey(request.headers));

  // --- Automatic prompt cache ---
  // Only for clients that manage no cache themselves (OpenAI formats, simple
  // Anthropic clients); Claude Code / Claude Desktop keep their own breakpoints.
  if (clientBreakpoints === 0 && config["prompt-cache"]?.auto !== false) {
    applyAutoCache(body, {
      clientSystem: remaining,
      apiKeyHash,
      prefixBlock: prefixIdx < 0 ? prefixBlock : undefined,
      used: countCacheBreakpoints(body),
      ttl: config["prompt-cache"]?.ttl,
    });
  }

  let sessionID = request.headers["x-claude-code-session-id"];
  sessionID =
    typeof sessionID === "string" ? sessionID : getSessionID(apiKeyHash);

  if (!body.metadata) body.metadata = {};

  body.metadata.user_id = buildUserId(
    account.deviceId,
    account.accountUuid,
    sessionID,
  );

  return body;
}
