import { test } from "node:test";
import assert from "node:assert/strict";
import express from "express";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import type { AddressInfo } from "node:net";
import { AccountManager } from "../src/accounts/manager";
import type { TokenData } from "../src/auth/types";
import { proxyWithRetry, REQUEST_ERROR_HEADER } from "../src/utils/http";
import { tagStatsModel } from "../src/stats/recorder";
import {
  ComboTable,
  comboFallbackKind,
  deferToNextComboMember,
  dropShadowingCombos,
  normalizeCombos,
  SERVED_MODEL_HEADER,
  withCombos,
} from "../src/utils/combo";

// ── configuration ──────────────────────────────────────────

test("normalizeCombos: lists or comma strings, aliases resolved, duplicates merged", () => {
  const warnings: string[] = [];
  const out = normalizeCombos(
    { chain: ["gemini-x", "claude-gpt", "gemini-x"], csv: "a, b ,c" },
    { "claude-gpt": "gpt-5.5" },
    (m) => warnings.push(m),
  );
  assert.deepEqual(out, { chain: ["gemini-x", "gpt-5.5"], csv: ["a", "b", "c"] });
  assert.deepEqual(warnings, []);
});

test("normalizeCombos: refuses nested combos, alias names, wrong sizes and bad values", () => {
  const warnings: string[] = [];
  const out = normalizeCombos(
    {
      outer: ["inner", "m1"],
      inner: ["m1", "m2"],
      alias: ["m1", "m2"],
      one: ["m1", "m1"],
      six: ["a", "b", "c", "d", "e", "f"],
      bad: 42,
    },
    { alias: "m3" },
    (m) => warnings.push(m),
  );
  assert.deepEqual(out, { inner: ["m1", "m2"] });
  assert.equal(warnings.length, 5);
  assert.match(warnings.join("\n"), /contains combo "inner"/);
  assert.match(warnings.join("\n"), /also a model alias/);
  assert.equal(Object.keys(normalizeCombos(null, {})).length, 0);
  assert.equal(Object.keys(normalizeCombos(["a"], {})).length, 0);
});

test("dropShadowingCombos disables a combo named like a real model", () => {
  const combos: ComboTable = new Map([
    ["gpt-5.5", ["a", "b"]],
    ["free", ["a", "b"]],
  ]);
  const logs: string[] = [];
  dropShadowingCombos(combos, ["gpt-5.5", "a"], (m) => logs.push(m));
  assert.deepEqual([...combos.keys()], ["free"]);
  assert.equal(logs.length, 1);
});

test("comboFallbackKind: account and provider failures fall back, request errors do not", () => {
  assert.equal(comboFallbackKind(429, ""), "rate_limit");
  assert.equal(comboFallbackKind(429, '{"error":{"status":"RESOURCE_EXHAUSTED"}}'), "rate_limit");
  assert.equal(comboFallbackKind(500, ""), "server");
  assert.equal(comboFallbackKind(503, ""), "server");
  assert.equal(comboFallbackKind(401, ""), "auth");
  assert.equal(comboFallbackKind(403, '{"message":"model not enabled"}'), "forbidden");
  assert.equal(
    comboFallbackKind(400, '{"detail":"The \'gpt-6\' model is not supported when using Codex with a ChatGPT account."}'),
    "codex_version_gate",
  );
  assert.equal(
    comboFallbackKind(400, '{"error":{"message":"cursor: x","code":"ERROR_RATE_LIMITED_CHANGEABLE"}}'),
    "model_refused",
  );
  for (const status of [400, 404, 413, 422]) {
    assert.equal(comboFallbackKind(status, '{"error":{"message":"bad request"}}'), null, String(status));
  }
  assert.equal(comboFallbackKind(400, '{"error":{"message":"prompt is too long: 250000 tokens > 200000"}}'), null);
  assert.equal(comboFallbackKind(502, "{}", "empty_output"), null);
});

// ── request replay through proxyWithRetry ──────────────────

const MODELS = ["m1", "m2", "m3"];
const config = { debug: "off" } as any;

function makeManager(dir: string, model: string): AccountManager {
  const m = new AccountManager(path.join(dir, model), {
    provider: "codex",
    refresh: async (): Promise<TokenData> => {
      throw new Error("no refresh in this test");
    },
  });
  m.addAccount({
    accessToken: "a",
    refreshToken: "r",
    email: `${model}@example.test`,
    expiresAt: new Date(Date.now() + 3600_000).toISOString(),
    accountUuid: "u",
    provider: "codex",
  });
  return m;
}

interface Harness {
  url: string;
  calls: string[];
  seen: any[];
  stats: any[];
  logs: string[];
  managers: Record<string, AccountManager>;
}

async function withHarness(
  upstreams: Record<string, () => Response>,
  run: (h: Harness) => Promise<void>,
  opts: { firstMemberOnly?: boolean; combos?: ComboTable } = {},
): Promise<void> {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "oauth2api-combo-"));
  const managers = Object.fromEntries(MODELS.map((m) => [m, makeManager(dir, m)]));
  const h: Harness = { url: "", calls: [], seen: [], stats: [], logs: [], managers };
  const combos: ComboTable = opts.combos ?? new Map([["chain", ["m1", "m2", "m3"]]]);
  const handler = async (req: express.Request, resp: express.Response) => {
    const model = req.body.model;
    h.seen.push(structuredClone(req.body));
    req.body.system = "CLOAKED"; // handlers and cloaking modify the body in place
    tagStatsModel(resp, model, "codex");
    await proxyWithRetry("Test", resp, config, {
      manager: managers[model],
      maxRetries: 1,
      upstream: async () => {
        h.calls.push(model);
        return upstreams[model]();
      },
      success: async (upstream) => {
        resp.json({ model, answer: await upstream.text() });
      },
    });
  };
  const app = express();
  app.use(express.json());
  app.use((_req, res, next) => {
    res.locals.stats = { model: null, accountEmail: null, usage: null, failureKind: null };
    res.on("finish", () => h.stats.push({ ...res.locals.stats, comboTried: [...(res.locals.stats.comboTried ?? [])] }));
    next();
  });
  app.post(
    "/v1/x",
    withCombos(combos, handler, { firstMemberOnly: opts.firstMemberOnly, log: (m) => h.logs.push(m) }),
  );
  const server = app.listen(0, "127.0.0.1");
  await new Promise((r) => server.once("listening", r));
  h.url = `http://127.0.0.1:${(server.address() as AddressInfo).port}/v1/x`;
  try {
    await run(h);
  } finally {
    server.close();
    fs.rmSync(dir, { recursive: true, force: true });
  }
}

const post = (url: string, body: any) =>
  fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
const ok = () => new Response("served", { status: 200 });
const fail = (status: number, body = '{"error":{"message":"upstream"}}', headers: Record<string, string> = {}) =>
  () => new Response(body, { status, headers: { "Content-Type": "application/json", ...headers } });

test("combo: 429 on the first member, the second serves; one call each, fresh body, combo name echoed", async () => {
  await withHarness({ m1: fail(429), m2: ok, m3: ok }, async (h) => {
    const r = await post(h.url, { model: "chain", messages: [{ role: "user", content: "hi" }] });
    assert.equal(r.status, 200);
    assert.equal(r.headers.get(SERVED_MODEL_HEADER), "m2");
    assert.deepEqual(await r.json(), { model: "chain", answer: "served" });
    assert.deepEqual(h.calls, ["m1", "m2"]);
    assert.equal(h.seen[1].system, undefined, "the first member's cloaking must not reach the second");
    assert.equal(h.seen[1].model, "m2");
    assert.equal(h.stats.length, 1);
    assert.equal(h.stats[0].model, "m2");
    assert.equal(h.stats[0].combo, "chain");
    assert.equal(h.stats[0].accountEmail, "m2@example.test");
    assert.equal(h.stats[0].failureKind, null);
    assert.deepEqual(h.stats[0].comboTried, [{ model: "m1", status: 429, kind: "rate_limit" }]);
    assert.deepEqual(h.logs, ["[combo] chain: m1 429 rate_limit -> m2"]);
  });
});

test("combo: a member whose accounts are all paused is skipped without any upstream call", async () => {
  await withHarness({ m1: ok, m2: fail(503), m3: ok }, async (h) => {
    h.managers.m1.recordFailure("m1@example.test", "rate_limit", undefined, Date.now() + 86_400_000);
    const r = await post(h.url, { model: "chain", messages: [] });
    assert.equal(r.status, 200);
    assert.equal(r.headers.get(SERVED_MODEL_HEADER), "m3");
    assert.deepEqual(h.calls, ["m2", "m3"]);
    assert.deepEqual(
      h.stats[0].comboTried.map((t: any) => [t.model, t.kind]),
      [["m1", "rate_limit"], ["m2", "server"]],
    );
    assert.equal(r.headers.get("retry-after"), null, "a skipped member's Retry-After must not leak");
  });
});

test("combo: request errors are returned as is (no fallback)", async () => {
  for (const status of [400, 404, 413, 422]) {
    await withHarness({ m1: fail(status), m2: ok, m3: ok }, async (h) => {
      const r = await post(h.url, { model: "chain" });
      assert.equal(r.status, status);
      assert.deepEqual(h.calls, ["m1"]);
      assert.deepEqual(h.stats[0].comboTried, []);
    });
  }
  await withHarness(
    { m1: fail(502, '{"error":{"message":"empty"}}', { [REQUEST_ERROR_HEADER]: "empty_output" }), m2: ok, m3: ok },
    async (h) => {
      const r = await post(h.url, { model: "chain" });
      assert.equal(r.status, 502);
      assert.deepEqual(h.calls, ["m1"]);
    },
  );
});

test("combo: model refusals recognised in the body fall back; Codex version gate logged as a warning", async () => {
  const gate = '{"detail":"The \'m1\' model is not supported when using Codex with a ChatGPT account."}';
  await withHarness(
    { m1: fail(400, gate), m2: fail(400, '{"error":{"code":"ERROR_RATE_LIMITED_CHANGEABLE"}}'), m3: ok },
    async (h) => {
      const r = await post(h.url, { model: "chain" });
      assert.equal(r.status, 200);
      assert.deepEqual(h.calls, ["m1", "m2", "m3"]);
      assert.match(h.logs[0], /^WARNING: \[combo\] chain: m1 400 codex_version_gate -> m2/);
      assert.match(h.logs[1], /^\[combo\] chain: m2 400 model_refused -> m3$/);
    },
  );
});

test("combo: when every member fails, the last member's error reaches the client", async () => {
  await withHarness({ m1: fail(429), m2: fail(500), m3: fail(429, '{"error":{"message":"last"}}') }, async (h) => {
    const r = await post(h.url, { model: "chain" });
    assert.equal(r.status, 429);
    assert.deepEqual(await r.json(), { error: { message: "last" } });
    assert.deepEqual(h.calls, ["m1", "m2", "m3"]);
    assert.equal(h.stats[0].model, "m3");
    assert.equal(h.stats[0].comboTried.length, 2);
  });
});

test("combo: count_tokens style wrapper uses the first member only", async () => {
  await withHarness(
    { m1: fail(429), m2: ok, m3: ok },
    async (h) => {
      const r = await post(h.url, { model: "chain" });
      assert.equal(r.status, 429);
      assert.deepEqual(h.calls, ["m1"]);
      assert.equal(r.headers.get(SERVED_MODEL_HEADER), "m1");
    },
    { firstMemberOnly: true },
  );
});

test("combo: a model that is not a combo goes straight to the handler", async () => {
  await withHarness({ m1: ok, m2: ok, m3: ok }, async (h) => {
    const r = await post(h.url, { model: "m2" });
    assert.equal(r.status, 200);
    // Since jeeai-v1 every request tells the model it sent upstream, combo or not.
    assert.equal(r.headers.get(SERVED_MODEL_HEADER), "m2");
    assert.deepEqual(await r.json(), { model: "m2", answer: "served" });
    assert.equal(h.stats[0].combo, undefined);
  });
});

test("withCombos returns the handler itself when no combo is configured", () => {
  const handler = async () => {};
  assert.equal(withCombos(new Map(), handler), handler);
});

test("deferToNextComboMember refuses once the response has started or on the last member", () => {
  const ctx = { name: "c", members: ["a", "b"], index: 0, tried: [], deferred: null };
  const res: any = { locals: { combo: ctx }, headersSent: true, writableEnded: false, destroyed: false };
  assert.equal(deferToNextComboMember(res, 429, "rate_limit"), false);
  res.headersSent = false;
  ctx.index = 1;
  assert.equal(deferToNextComboMember(res, 429, "rate_limit"), false);
  ctx.index = 0;
  assert.equal(deferToNextComboMember(res, 429, "rate_limit"), true);
  assert.deepEqual(ctx.deferred, { model: "a", status: 429, kind: "rate_limit" });
  assert.equal(deferToNextComboMember({ locals: {} } as any, 429, "rate_limit"), false);
});
