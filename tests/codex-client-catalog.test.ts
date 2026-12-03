// Codex CLI pointed at /v1 fetches `/v1/models?client_version=...` and reads `models`:
// it must get the Codex backend's own cards (filtered like /v1/models, aliases added).
import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { buildRegistry } from "../src/providers/registry";
import { createServer } from "../src/server";
import { TokenData } from "../src/auth/types";
import { saveToken } from "../src/auth/token-storage";
import { __resetCodexModelsCache } from "../src/upstream/codex-models";

const token = (email: string): TokenData => ({
  accessToken: "a-" + email,
  refreshToken: "r-" + email,
  email,
  expiresAt: new Date(Date.now() + 3600_000).toISOString(),
  accountUuid: "u",
  provider: "codex",
});

const CARDS = [
  { slug: "gpt-6-luna", display_name: "GPT-6 Luna", context_window: 400000, supported_reasoning_levels: [{ effort: "xhigh" }] },
  { slug: "gpt-5.6-luna", display_name: "GPT-5.6 Luna", context_window: 272000 },
  { slug: "codex-auto-review", display_name: "Auto review", context_window: 272000 },
];

async function withProxy(
  withAccount: boolean,
  fn: (base: string, upstreamUrls: string[]) => Promise<void>,
): Promise<void> {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "oauth2api-catalog-"));
  if (withAccount) saveToken(dir, token("c@x"));
  const registry = buildRegistry(dir);
  for (const p of registry.all()) p.manager.load();
  const app = createServer(
    {
      host: "",
      port: 0,
      "auth-dir": dir,
      "api-keys": new Set(["sk-test"]),
      "body-limit": "1mb",
      cloaking: {},
      timeouts: { "messages-ms": 5000, "stream-messages-ms": 5000, "count-tokens-ms": 1000 },
      stats: { enabled: false },
      debug: "off",
      "expose-models": ["*", "!codex-auto-review"],
      "model-aliases": { "my-codex": "gpt-6-luna" },
    } as any,
    registry,
  );
  const upstreamUrls: string[] = [];
  const orig = globalThis.fetch;
  globalThis.fetch = (async (input: any, init?: any) => {
    const url = String(input?.url ?? input);
    if (url.startsWith("http://127.0.0.1")) return orig(input, init);
    upstreamUrls.push(url);
    if (url.includes("/codex/models")) {
      return new Response(JSON.stringify({ models: CARDS }), { status: 200, headers: { "content-type": "application/json" } });
    }
    return new Response("{}", { status: 500 });
  }) as typeof fetch;
  __resetCodexModelsCache();
  const log = console.log;
  console.log = () => {};
  const server = app.listen(0, "127.0.0.1");
  await new Promise<void>((r) => server.once("listening", () => r()));
  try {
    await fn(`http://127.0.0.1:${(server.address() as any).port}`, upstreamUrls);
  } finally {
    globalThis.fetch = orig;
    console.log = log;
    __resetCodexModelsCache();
    await new Promise<void>((r) => server.close(() => r()));
    fs.rmSync(dir, { recursive: true, force: true });
  }
}

const get = async (url: string) => {
  const r = await fetch(url, { headers: { Authorization: "Bearer sk-test" } });
  assert.equal(r.status, 200);
  return (await r.json()) as any;
};

test("codex catalog: client_version gets the backend cards, filtered, with aliases", () =>
  withProxy(true, async (base) => {
    const body = await get(`${base}/v1/models?client_version=0.153.4`);
    assert.ok(Array.isArray(body.data), "OpenAI list kept for other clients");
    const slugs = body.models.map((m: any) => m.slug);
    assert.deepEqual(slugs, ["gpt-6-luna", "gpt-5.6-luna", "my-codex"]);
    assert.equal(body.models[0].context_window, 400000, "real card, untouched");
    assert.deepEqual(body.models[0].supported_reasoning_levels, [{ effort: "xhigh" }]);
    assert.equal(body.models[2].context_window, 400000, "alias carries its target's card");
  }));

test("codex catalog: plain /v1/models is unchanged", () =>
  withProxy(true, async (base) => {
    const body = await get(`${base}/v1/models`);
    assert.equal(body.models, undefined);
    assert.ok(body.data.some((m: any) => m.id === "gpt-6-luna"));
  }));

test("codex catalog: without a Codex account no `models` and no upstream call", () =>
  withProxy(false, async (base, urls) => {
    const body = await get(`${base}/v1/models?client_version=0.153.4`);
    assert.equal(body.models, undefined);
    assert.ok(!urls.some((u) => u.includes("/codex/models")));
  }));
