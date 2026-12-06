import {
  POLICY_HEADER,
  RUN_ID_HEADER,
  SUPPORTED_POLICIES,
  initRequestPolicy,
  parsePolicy,
  parseRunId,
} from "./utils/request-policy";
import { modelAliasMiddleware } from "./utils/model-echo";
import { ComboTable, dropShadowingCombos, withCombos } from "./utils/combo";
import { createMistralExtraHandler } from "./handlers/extra-endpoints";
import express from "express";
import { asyncRoute, jsonErrorHandler } from "./utils/async-route";
import net from "net";
import crypto from "crypto";
import { Config, isDebugLevel } from "./config";
import { ProviderRegistry } from "./providers/registry";
import { extractApiKey, hashApiKey } from "./utils/common";
import {
  createChatCompletionsHandler,
  createResponsesCompactHandler,
  createResponsesHandler,
} from "./handlers/openai";
import {
  createMessagesHandler,
  createCountTokensHandler,
} from "./handlers/anthropic";
import { StatsRecorder } from "./stats/recorder";
import { compileModelFilter } from "./models-filter";
import { codexClientCatalog } from "./upstream/codex-models";
import {
  createOllamaRouter,
  INTERNAL_HEADER,
  INTERNAL_SECRET,
  CLIENT_IP_HEADER,
} from "./handlers/ollama";
import { createGeminiNativeRouter, geminiApiKeyHeader } from "./handlers/gemini-native";

// Simple in-memory rate limiter per IP
const rateLimitMap = new Map<string, { count: number; resetAt: number }>();
const RATE_LIMIT_WINDOW_MS = 60 * 1000;
const RATE_LIMIT_MAX = 60;

function rateLimit(ip: string): boolean {
  const now = Date.now();
  const entry = rateLimitMap.get(ip);
  if (!entry || now > entry.resetAt) {
    rateLimitMap.set(ip, { count: 1, resetAt: now + RATE_LIMIT_WINDOW_MS });
    return true;
  }
  entry.count++;
  return entry.count <= RATE_LIMIT_MAX;
}

// Cleanup stale entries every 5 minutes
const cleanupTimer = setInterval(
  () => {
    const now = Date.now();
    for (const [ip, entry] of rateLimitMap) {
      if (now > entry.resetAt) rateLimitMap.delete(ip);
    }
  },
  5 * 60 * 1000,
);
cleanupTimer.unref();

// Gemini clients may pass the API key as ?key=: never write it to the logs.
export function logUrl(url: string): string {
  return url.replace(/([?&]key=)[^&]*/gi, "$1***");
}

// Build an IP allow-list matcher from entries like "192.168.1.50",
// "192.168.1.0/24" or "fd00::/8". Returns null when the list is empty (open).
export function buildIpAllowList(
  entries: string[],
): ((ip: string, selfIp: string) => boolean) | null {
  if (entries.length === 0) return null;
  const list = new net.BlockList();
  for (const e of entries) {
    const [addr, prefix] = e.split("/");
    const family = net.isIPv6(addr) ? "ipv6" : net.isIPv4(addr) ? "ipv4" : null;
    if (!family) {
      console.error(`[allowed-ips] ignoring invalid entry: ${e}`);
      continue;
    }
    if (prefix === undefined) {
      list.addAddress(addr, family);
      continue;
    }
    // A typo in the prefix (/33, /abc, trailing /) used to throw and stop the daemon.
    const bits = /^\d{1,3}$/.test(prefix) ? Number(prefix) : NaN;
    if (!(bits >= 0 && bits <= (family === "ipv4" ? 32 : 128))) {
      console.error(`[allowed-ips] ignoring invalid entry: ${e}`);
      continue;
    }
    list.addSubnet(addr, bits, family);
  }
  const norm = (ip: string) => ip.replace(/^::ffff:/i, "");
  const check = (ip: string) => {
    const a = norm(ip);
    const family = net.isIPv6(a) ? "ipv6" : net.isIPv4(a) ? "ipv4" : null;
    return family !== null && list.check(a, family);
  };
  return (ip, selfIp) => {
    const a = norm(ip);
    // Loopback and self-connections (the Ollama facade calling our own /v1)
    // are always allowed; a remote host cannot present our own address.
    if (a === "127.0.0.1" || a === "::1" || a === norm(selfIp)) return true;
    return check(a);
  };
}

export function createServer(
  config: Config,
  registry: ProviderRegistry,
  statsRecorder?: StatsRecorder,
): express.Application {
  const app = express();
  app.disable("x-powered-by");
  // Keys compared through fixed-length digests in constant time (no early exit on a prefix match).
  const keyDigests = [...config["api-keys"]].map((k) => crypto.createHash("sha256").update(k).digest());
  const isValidKey = (key: string): boolean => {
    const d = crypto.createHash("sha256").update(key).digest();
    let ok = false;
    for (const k of keyDigests) ok = crypto.timingSafeEqual(d, k) || ok;
    return ok;
  };
  const exposeModel = compileModelFilter(config["expose-models"]);
  const combos: ComboTable = new Map(Object.entries(config["model-combos"] ?? {}));

  const isAllowedIp = buildIpAllowList(config["allowed-ips"] ?? []);
  if (isAllowedIp) {
    app.use((req, res, next) => {
      const ip = req.socket.remoteAddress || "";
      if (isAllowedIp(ip, req.socket.localAddress || "")) {
        next();
        return;
      }
      console.error(`[allowed-ips] refused ${ip} ${req.method} ${logUrl(req.originalUrl)}`);
      res.status(403).json({ error: { message: "Forbidden" } });
    });
  }

  // JSON bodies are parsed only after requireApiKey, on each authenticated mount below:
  // an unauthenticated client must not make the daemon buffer up to `body-limit`.
  const jsonBody = express.json({ limit: config["body-limit"] });

  if (isDebugLevel(config.debug, "verbose")) {
    app.use((req, res, next) => {
      const startedAt = Date.now();
      console.error(`[debug] ${req.method} ${logUrl(req.originalUrl)} started`);
      res.on("finish", () => {
        console.error(
          `[debug] ${req.method} ${logUrl(req.originalUrl)} -> ${res.statusCode} in ${Date.now() - startedAt}ms`,
        );
      });
      next();
    });
  }

  // CORS - restrict to localhost origins only
  const LOCALHOST_RE = /^https?:\/\/(localhost|127\.0\.0\.1)(:\d+)?$/;
  app.use((_req, res, next) => {
    const origin = _req.headers.origin;
    // The allowed origin depends on the request: caches must key on it.
    res.vary("Origin");
    if (origin && LOCALHOST_RE.test(origin)) {
      res.setHeader("Access-Control-Allow-Origin", origin);
    }
    res.setHeader("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
    res.setHeader(
      "Access-Control-Allow-Headers",
      "Content-Type, Authorization, x-api-key, x-goog-api-key",
    );
    if (_req.method === "OPTIONS") {
      res.sendStatus(204);
      return;
    }
    next();
  });

  // Rate limiting middleware
  app.use(["/v1", "/api", "/v1beta", "/codex", "/backend-api/codex"], (req, res, next) => {
    // Calls made by the Ollama facade to our own /v1 are already rate-limited
    // once on /api with the real client IP.
    if (req.header(INTERNAL_HEADER) === INTERNAL_SECRET) {
      next();
      return;
    }
    // count_tokens is a cheap local call that clients poll in bursts (context meter): not counted.
    if (req.path === "/messages/count_tokens") {
      next();
      return;
    }
    const ip = req.ip || req.socket.remoteAddress || "unknown";
    if (!rateLimit(ip)) {
      res.status(429).json({ error: { message: "Too many requests" } });
      return;
    }
    next();
  });

  // API key auth middleware — accepts both OpenAI style (Authorization: Bearer)
  // and Anthropic style (x-api-key), so Claude Code and OpenAI clients both work
  const requireApiKey: express.RequestHandler = (req, res, next) => {
    const key = extractApiKey(req.headers);
    if (!key) {
      res.status(401).json({ error: { message: "Missing API key" } });
      return;
    }
    const valid = isValidKey(key);
    if (!valid) {
      res.status(403).json({ error: { message: "Invalid API key" } });
      return;
    }
    // Retry policy asked by the client (X-Oauth2Api-Policy): an unknown one is refused.
    const policy = parsePolicy(req.header(POLICY_HEADER));
    if (!policy) {
      res.status(400).json({
        error: {
          message: `Unsupported request policy: ${String(req.header(POLICY_HEADER)).slice(0, 40)} (supported: ${SUPPORTED_POLICIES.join(", ")})`,
          type: "unsupported_request_policy",
        },
      });
      return;
    }
    const runId = parseRunId(req.header(RUN_ID_HEADER));
    initRequestPolicy(res, policy, runId);
    // Seed res.locals.stats so the stats-finish middleware can record this
    // request even if the downstream handler aborts before filling in the
    // upstream account / model / usage fields.
    if (statsRecorder) {
      // A facade's internal call (Ollama /api, Gemini /v1beta) carries the real client IP.
      const internalIp =
        req.header(INTERNAL_HEADER) === INTERNAL_SECRET ? req.header(CLIENT_IP_HEADER) : undefined;
      const ip = internalIp || req.ip || req.socket.remoteAddress || "unknown";
      const ua = (req.headers["user-agent"] as string) || "";
      res.locals.stats = {
        apiKeyHash: hashApiKey(key),
        ip,
        ua,
        endpoint: `${req.method} ${req.baseUrl}${req.path}`,
        startedAt: Date.now(),
        model: null,
        provider: null,
        accountEmail: null,
        usage: null,
        failureKind: null,
        ...(runId ? { runId } : {}),
      };
    }
    next();
  };

  // Record one stats event per request that made it past auth. `finish`
  // covers normal responses; `close` covers client disconnects before the
  // response completed. A guard prevents the normal finish->close sequence
  // from double-counting.
  const statsFinishMiddleware: express.RequestHandler = (req, res, next) => {
    if (!statsRecorder) return next();
    let recorded = false;
    const recordStats = (override?: {
      status: "success" | "failure";
      statusCode: number;
      failureKind: string | null;
    }) => {
      if (recorded) return;
      recorded = true;
      const ctx = res.locals.stats as
        | {
            apiKeyHash: string;
            ip: string;
            ua: string;
            endpoint: string;
            startedAt: number;
            model: string | null;
            provider: string | null;
            accountEmail: string | null;
            usage: any;
            failureKind: string | null;
            combo?: string;
            comboTried?: { model: string; status: number; kind: string }[];
            runId?: string;
          }
        | undefined;
      if (!ctx) return;
      const status: "success" | "failure" =
        override?.status ??
        (res.statusCode >= 200 && res.statusCode < 300 ? "success" : "failure");
      statsRecorder.record({
        apiKeyHash: ctx.apiKeyHash,
        ip: ctx.ip,
        ua: ctx.ua,
        endpoint: ctx.endpoint,
        model: ctx.model,
        provider: ctx.provider as any,
        accountEmail: ctx.accountEmail,
        status,
        failureKind: override?.failureKind ?? ctx.failureKind,
        statusCode: override?.statusCode ?? res.statusCode,
        latencyMs: Date.now() - ctx.startedAt,
        usage: ctx.usage,
        ...(ctx.combo ? { combo: ctx.combo, comboTried: ctx.comboTried ?? [] } : {}),
        ...(ctx.runId ? { runId: ctx.runId } : {}),
      });
    };
    res.on("finish", () => recordStats());
    res.on("close", () => {
      if (!res.writableEnded) {
        recordStats({
          status: "failure",
          statusCode: 499,
          failureKind: "client_disconnect",
        });
      }
    });
    next();
  };

  // Health check (no account count to avoid info leak)
  app.get("/health", (_req, res) => {
    res.json({ status: "ok" });
  });

  app.use("/admin", requireApiKey);
  app.use("/admin", statsFinishMiddleware);
  app.use("/admin", express.json({ limit: "1mb" }));

  // GET /admin/stats — three-axis aggregated call statistics.
  //   byClient — keyed by sha256(api-key); show short hex prefix to operator
  //   byAccount — keyed by `${provider}:${email}` (upstream OAuth account)
  //   byApi — keyed by `${endpoint}|${model}|${provider}`
  app.get("/admin/stats", (_req, res) => {
    if (!statsRecorder) {
      res.json({ enabled: false });
      return;
    }
    res.json({
      ...statsRecorder.getSnapshot(),
      generated_at: new Date().toISOString(),
    });
  });

  // GET /admin/models — full catalogue per provider, ignoring `expose-models`, with
  // `exposed` telling whether /v1/models currently lists it. Used by the Jeedom plugin
  // to let the user pick which models to expose.
  app.get("/admin/models", asyncRoute(async (_req, res) => {
    const providers: Record<string, unknown[]> = {};
    for (const p of registry.withAccounts()) {
      const models = await p.listModels();
      providers[p.id] = models.map((m) => ({ ...m, exposed: exposeModel(m.id) }));
    }
    dropShadowingCombos(
      combos,
      Object.values(providers).flatMap((ms) => ms.map((m: any) => m.id)),
    );
    res.json({
      patterns: config["expose-models"],
      providers,
      generated_at: new Date().toISOString(),
    });
  }));

  // GET /admin/combos — each combo with, per member, its provider and whether an account could
  // serve it now (paused accounts skipped, no upstream call); `serving` = first such member.
  app.get("/admin/combos", (_req, res) => {
    const list = [...combos.entries()].map(([name, members]) => {
      const rows = members.map((model) => {
        const p = registry.forModel(model);
        return {
          model,
          provider: p.id,
          accounts: p.manager.accountCount,
          available: p.manager.hasAvailableAccount(p.accountFilter?.(model)),
        };
      });
      return { name, members: rows, serving: rows.find((r) => r.available)?.model ?? null };
    });
    res.json({ combos: list, generated_at: new Date().toISOString() });
  });

  app.get("/admin/accounts", (_req, res) => {
    const providers: Record<
      string,
      { accounts: unknown[]; account_count: number }
    > = {};
    for (const p of registry.all()) {
      providers[p.id] = {
        accounts: p.manager.getSnapshots(),
        account_count: p.manager.accountCount,
      };
    }
    res.json({
      providers,
      generated_at: new Date().toISOString(),
    });
  });

  // POST /admin/reload — re-reads token files from auth-dir and reconciles
  // each provider's in-memory state. Called automatically by `--login` after
  // a successful re-auth (see notifyServerReload in src/index.ts), and
  // available for manual use via curl. See AccountManager.reload() for
  // upsert semantics.
  app.post("/admin/reload", asyncRoute(async (_req, res) => {
    const reloaded: Record<string, unknown> = {};
    for (const p of registry.all()) {
      try {
        reloaded[p.id] = await p.manager.reload();
      } catch (err: any) {
        reloaded[p.id] = { error: err?.message || String(err) };
      }
    }
    res.json({
      reloaded,
      generated_at: new Date().toISOString(),
    });
  }));

  // Ollama-compatible facade (/api/*), translated onto /v1. Opt-in via
  // `ollama-facade: true`. Clients must send "Authorization: Bearer <key>".
  if (config["ollama-facade"] === true) {
    app.get("/", (_req, res) => {
      res.type("text/plain").send("Ollama is running");
    });
    app.use(
      "/api",
      requireApiKey,
      // No statsFinishMiddleware: chat/generate are recorded once by their
      // internal /v1 call (as for /v1beta), with the client IP carried over.
      // Ollama clients (and plain `curl -d`) don't always send a JSON content-type.
      express.json({ limit: config["body-limit"], type: () => true }),
      createOllamaRouter(),
    );
  }

  // Gemini API facade (/v1beta/models/<model>:generateContent ...), translated onto
  // /v1/messages. Usage is recorded by that internal call (one stats line per request).
  app.use(
    "/v1beta",
    geminiApiKeyHeader,
    requireApiKey,
    express.json({ limit: config["body-limit"], type: () => true }),
    createGeminiNativeRouter(),
  );

  app.use(["/v1", "/codex", "/backend-api/codex"], requireApiKey);
  app.use(["/v1", "/codex", "/backend-api/codex"], statsFinishMiddleware);
  app.use(["/v1", "/codex", "/backend-api/codex"], jsonBody);
  // Rewrite an aliased `model` to its real id before any handler sees it; responses carry the alias back.
  const modelAliases = config["model-aliases"] ?? {};
  app.use(["/v1", "/codex", "/backend-api/codex"], modelAliasMiddleware(modelAliases));
  app.get("/v1/models", asyncRoute(async (req, res) => {
    const created = Math.floor(Date.now() / 1000);
    const providers = registry.withAccounts();
    const lists = await Promise.all(providers.map((p) => p.listModels()));
    dropShadowingCombos(combos, lists.flat().map((m) => m.id));
    const data = lists.flatMap((models) =>
      models.filter((m) => exposeModel(m.id)).map((m) => ({
        ...m,
        object: "model",
        created,
      })),
    );
    // Aliases are listed whenever their target is (alias list follows `expose-models`).
    const byId = new Map(data.map((m) => [m.id, m]));
    for (const [alias, target] of Object.entries(modelAliases)) {
      const t = byId.get(target);
      if (t && !byId.has(alias)) data.push({ ...t, id: alias });
    }
    // A combo is listed when one of its members is, with that member's metadata.
    for (const [name, members] of combos) {
      const t = members.map((m) => byId.get(m)).find(Boolean);
      if (t && !byId.has(name)) data.push({ ...t, id: name });
    }
    // Codex CLI (custom provider pointed at /v1) reads its catalog from
    // `models` here, keyed on `client_version`: hand it the Codex backend's
    // own cards, so context window and reasoning levels are the real ones.
    if (typeof req.query.client_version === "string") {
      const cards = await codexCatalog();
      if (cards) {
        res.json({ object: "list", data, models: cards });
        return;
      }
    }
    res.json({ object: "list", data });
  }));

  /** Codex cards filtered like /v1/models, plus aliases of a listed card. */
  async function codexCatalog(): Promise<any[] | null> {
    const codex = registry.withAccounts().find((p) => p.id === "codex");
    if (!codex) return null;
    const upstream = await codexClientCatalog(codex.manager);
    if (!upstream?.length) return null;
    const cards = upstream.filter((m: any) => typeof m?.slug === "string" && exposeModel(m.slug));
    const bySlug = new Map(cards.map((m: any) => [m.slug, m]));
    for (const [alias, target] of Object.entries(modelAliases)) {
      const t = bySlug.get(target);
      if (t && !bySlug.has(alias)) cards.push({ ...t, slug: alias, display_name: alias });
    }
    return cards.length ? cards : null;
  }

  // Every POST route below goes through asyncRoute: a rejected handler answers 500
  // instead of stopping the process (Express 4 ignores async rejections).
  const post = (path: string, ...handlers: express.RequestHandler[]) =>
    app.post(path, ...handlers.map((h) => asyncRoute(h)));

  // Routes — OpenAI compatible
  // Combos (model-combos): replayed member by member until one serves; unchanged handlers without combos.
  post(
    "/v1/chat/completions",
    withCombos(combos, createChatCompletionsHandler(config, registry)),
  );
  post("/v1/responses", withCombos(combos, createResponsesHandler(config, registry)));
  post(
    "/v1/responses/compact",
    createResponsesCompactHandler(config, registry),
  );
  post(
    "/codex/responses/compact",
    createResponsesCompactHandler(config, registry),
  );
  post(
    "/backend-api/codex/responses/compact",
    createResponsesCompactHandler(config, registry),
  );

  // Routes — Anthropic native passthrough
  post("/v1/messages", withCombos(combos, createMessagesHandler(config, registry)));
  post(
    "/v1/messages/count_tokens",
    withCombos(combos, createCountTokensHandler(config, registry), { firstMemberOnly: true }),
  );

  // Routes — Mistral-only (FIM, embeddings, OCR, audio), relayed as is
  post("/v1/fim/completions", createMistralExtraHandler("fim", config, registry));
  post("/v1/embeddings", createMistralExtraHandler("embeddings", config, registry));
  post("/v1/ocr", createMistralExtraHandler("ocr", config, registry));
  post(
    "/v1/audio/transcriptions",
    express.raw({ type: "multipart/form-data", limit: config["body-limit"] }),
    createMistralExtraHandler("transcriptions", config, registry),
  );
  post("/v1/audio/speech", createMistralExtraHandler("speech", config, registry));

  app.use(jsonErrorHandler);

  return app;
}
