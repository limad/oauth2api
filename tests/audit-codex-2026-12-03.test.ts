// Regression tests for the Codex (gpt-6-luna) audit of v0.9.50, 2026-12-03:
// N1/N2 live in gemini-native.test.ts, M5 stream cases in stream-terminal.test.ts.
import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import http from "node:http";
import express from "express";
import { createServer } from "../src/server";
import { buildRegistry } from "../src/providers/registry";
import { openaiToAnthropic } from "../src/upstream/translator";
import { argValue } from "../src/utils/cli-args";
import { waitForCallback } from "../src/auth/callback-server";
import { makeModelsCache } from "../src/utils/models-cache";

async function withProxy(fn: (base: string) => Promise<void>): Promise<void> {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "oauth2api-codex-audit-"));
  try {
    const app: express.Application = createServer(
      {
        host: "",
        port: 0,
        "auth-dir": dir,
        "api-keys": new Set(["sk-test", "sk-other"]),
        "body-limit": "1kb",
        cloaking: {},
        timeouts: { "messages-ms": 5000, "stream-messages-ms": 5000, "count-tokens-ms": 1000 },
        stats: { enabled: false },
        debug: "off",
      } as any,
      buildRegistry(dir),
    );
    const server = app.listen(0, "127.0.0.1");
    await new Promise<void>((r) => server.once("listening", () => r()));
    try {
      await fn(`http://127.0.0.1:${(server.address() as any).port}`);
    } finally {
      await new Promise<void>((r) => server.close(() => r()));
    }
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
}

test("M4: parallel Chat tool results share one user turn toward Anthropic", () => {
  const out = openaiToAnthropic({
    model: "claude-sonnet-4-6",
    messages: [
      { role: "user", content: "read both" },
      {
        role: "assistant",
        content: null,
        tool_calls: [
          { id: "c1", type: "function", function: { name: "read", arguments: '{"p":"a"}' } },
          { id: "c2", type: "function", function: { name: "read", arguments: '{"p":"b"}' } },
        ],
      },
      { role: "tool", tool_call_id: "c1", content: "A" },
      { role: "tool", tool_call_id: "c2", content: "B" },
      { role: "user", content: "thanks" },
    ],
  });
  assert.deepEqual(out.messages.map((m: any) => m.role), ["user", "assistant", "user", "user"]);
  assert.deepEqual(out.messages[2].content.map((b: any) => b.tool_use_id), ["c1", "c2"]);
  assert.equal(out.messages[3].content, "thanks");
});

test("B1: --name=value keeps a value that contains '='", () => {
  assert.equal(argValue(["--config=/a/b=c.yaml"], "--config"), "/a/b=c.yaml");
  assert.equal(argValue(["--configx=1"], "--config"), undefined);
  assert.equal(argValue(["--config="], "--config"), "");
});

test("B2: callback ignores a foreign state and reports a busy port", async () => {
  const port = 40000 + Math.floor(Math.random() * 20000);
  const wait = waitForCallback({ port, timeoutMs: 5000, expectedState: "good" });
  await new Promise((r) => setTimeout(r, 100));
  const get = (q: string) =>
    new Promise<number>((resolve, reject) => {
      http.get(`http://127.0.0.1:${port}/callback?${q}`, (res) => {
        res.resume();
        resolve(res.statusCode || 0);
      }).on("error", reject);
    });
  assert.equal(await get("error=access_denied&state=bad"), 400, "stray error does not end the login");
  assert.equal(await get("code=x&state=bad"), 400);
  assert.equal(await get("code=x&state=good"), 200);
  assert.deepEqual(await wait, { code: "x", state: "good" });

  const blocker = http.createServer().listen(port, "127.0.0.1");
  await new Promise<void>((r) => blocker.once("listening", () => r()));
  try {
    await assert.rejects(waitForCallback({ port, timeoutMs: 5000 }), /already in use/);
  } finally {
    blocker.close();
  }
});

test("B3: model list cache shares one cold load and skips fallbacks", async () => {
  const get = makeModelsCache(60_000);
  const manager: any = {};
  let loads = 0;
  const load = async () => {
    loads++;
    await new Promise((r) => setTimeout(r, 20));
    return [{ id: "m", owned_by: "x" }];
  };
  const fb = () => [{ id: "fallback", owned_by: "x" }];
  const [a, b] = await Promise.all([get(manager, load, fb), get(manager, load, fb)]);
  assert.equal(loads, 1);
  assert.deepEqual(a, b);
  await get(manager, load, fb);
  assert.equal(loads, 1, "served from cache");

  const other: any = {};
  let failing = 0;
  const fail = async () => {
    failing++;
    return null;
  };
  assert.deepEqual(await get(other, fail, fb), fb());
  await get(other, fail, fb);
  assert.equal(failing, 2, "a fallback is not cached");
});

test("M1/B3: every configured key works, no X-Powered-By, Vary: Origin", async () => {
  await withProxy(async (base) => {
    for (const key of ["sk-test", "sk-other"]) {
      const r = await fetch(`${base}/v1/models`, { headers: { authorization: `Bearer ${key}` } });
      assert.equal(r.status, 200, key);
      assert.equal(r.headers.get("x-powered-by"), null);
      assert.match(r.headers.get("vary") || "", /Origin/);
      await r.arrayBuffer();
    }
    const bad = await fetch(`${base}/v1/models`, { headers: { authorization: "Bearer sk-tes" } });
    assert.equal(bad.status, 403);
  });
});

test("H3: /backend-api/codex is rate-limited like /v1", async () => {
  await withProxy(async (base) => {
    let last = 0;
    for (let i = 0; i < 61; i++) {
      const r = await fetch(`${base}/backend-api/codex/models`, { headers: { authorization: "Bearer sk-test" } });
      await r.arrayBuffer();
      last = r.status;
    }
    assert.equal(last, 429);
  });
});
