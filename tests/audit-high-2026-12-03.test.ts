// Regression tests for the "high" findings of the 2026-12-03 audit (H1, H2, H5, H6).
import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import express from "express";
import { buildRegistry } from "../src/providers/registry";
import { createServer } from "../src/server";
import { AccountManager } from "../src/accounts/manager";
import { TokenData } from "../src/auth/types";
import { loadAllTokens, saveToken } from "../src/auth/token-storage";
import { asyncRoute, jsonErrorHandler } from "../src/utils/async-route";
import { refreshTokens } from "../src/auth/oauth";
import { refreshCursorTokensWithRetry } from "../src/auth/cursor/oauth";
import { RefreshTokenExhaustedError } from "../src/auth/refresh-errors";

async function withApp(
  app: express.Application,
  fn: (base: string) => Promise<void>,
): Promise<void> {
  const server = app.listen(0, "127.0.0.1");
  await new Promise<void>((r) => server.once("listening", () => r()));
  try {
    await fn(`http://127.0.0.1:${(server.address() as any).port}`);
  } finally {
    await new Promise<void>((r) => server.close(() => r()));
  }
}

async function withProxy(fn: (base: string) => Promise<void>): Promise<void> {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "oauth2api-audit-"));
  try {
    const app = createServer(
      {
        host: "",
        port: 0,
        "auth-dir": dir,
        "api-keys": new Set(["sk-test"]),
        "body-limit": "1kb",
        cloaking: {},
        timeouts: { "messages-ms": 5000, "stream-messages-ms": 5000, "count-tokens-ms": 1000 },
        stats: { enabled: false },
        debug: "off",
      } as any,
      buildRegistry(dir),
    );
    await withApp(app, fn);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
}

const token = (over: Partial<TokenData> = {}): TokenData => ({
  accessToken: "a",
  refreshToken: "r",
  email: "me@example.com",
  expiresAt: new Date(Date.now() + 3600_000).toISOString(),
  accountUuid: "u",
  provider: "gemini",
  ...over,
});

test("H1: the body is not read before the API key is checked", async () => {
  await withProxy(async (base) => {
    // Malformed JSON without a key: refused by auth (401), not by the JSON parser (400).
    let r = await fetch(`${base}/v1/chat/completions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: "{",
    });
    assert.equal(r.status, 401);
    // Oversized body without a key: 401, never buffered up to the limit (413).
    r = await fetch(`${base}/v1/messages`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ pad: "x".repeat(10_000) }),
    });
    assert.equal(r.status, 401);
    // With the key, the limit still applies, answered in JSON.
    r = await fetch(`${base}/v1/messages`, {
      method: "POST",
      headers: { "Content-Type": "application/json", Authorization: "Bearer sk-test" },
      body: JSON.stringify({ pad: "x".repeat(10_000) }),
    });
    assert.equal(r.status, 413);
    assert.ok((await r.json()).error);
  });
});

test("H2: a malformed Gemini model name answers 400 and the server stays up", async () => {
  await withProxy(async (base) => {
    const r = await fetch(`${base}/v1beta/models/%E0%A4%A:generateContent`, {
      method: "POST",
      headers: { "Content-Type": "application/json", Authorization: "Bearer sk-test" },
      body: "{}",
    });
    assert.equal(r.status, 400);
    const h = await fetch(`${base}/health`);
    assert.equal(h.status, 200);
  });
});

test("H2: asyncRoute turns a rejected handler into a JSON 500 without the stack", async () => {
  const app = express();
  app.get("/boom", asyncRoute(async () => {
    throw new Error("secret internals");
  }));
  app.use(jsonErrorHandler);
  const origError = console.error;
  console.error = () => {};
  try {
    await withApp(app, async (base) => {
      const r = await fetch(`${base}/boom`);
      assert.equal(r.status, 500);
      const body = await r.text();
      assert.ok(!body.includes("secret internals"));
      assert.deepEqual(JSON.parse(body), { error: { message: "Internal server error" } });
    });
  } finally {
    console.error = origError;
  }
});

test('H5: a refresh answering email "unknown" keeps the account and its file', async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "oauth2api-audit-"));
  try {
    const m = new AccountManager(dir, {
      provider: "gemini",
      refresh: async (): Promise<TokenData> =>
        token({ accessToken: "new", email: "unknown", accountUuid: "", idToken: undefined }),
    });
    m.addAccount(token({ idToken: "keep-me" }));
    assert.equal(await m.refreshAccount("me@example.com"), true);
    // A second refresh still finds the account (it used to be keyed by a stale email).
    assert.equal(await m.refreshAccount("me@example.com"), true);
    const files = fs.readdirSync(dir).sort();
    assert.deepEqual(files, ["gemini-me@example.com.json"]);
    const [saved] = loadAllTokens(dir, "gemini");
    assert.equal(saved.email, "me@example.com");
    assert.equal(saved.accessToken, "new");
    assert.equal(saved.accountUuid, "u");
    assert.equal(saved.idToken, "keep-me");
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test("H5: saveToken replaces the file atomically and leaves no temp file", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "oauth2api-audit-"));
  try {
    saveToken(dir, token({ refreshToken: "r1" }));
    saveToken(dir, token({ refreshToken: "r2" }));
    assert.deepEqual(fs.readdirSync(dir), ["gemini-me@example.com.json"]);
    assert.equal(loadAllTokens(dir, "gemini")[0].refreshToken, "r2");
    assert.equal(fs.statSync(path.join(dir, "gemini-me@example.com.json")).mode & 0o777, 0o600);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test("H6: OAuth refresh calls carry a timeout signal", async () => {
  const orig = globalThis.fetch;
  let signal: unknown;
  globalThis.fetch = (async (_url: any, init?: any) => {
    signal = init?.signal;
    return new Response(
      JSON.stringify({ access_token: "a", refresh_token: "r", expires_in: 3600, account: { email_address: "x@y.z" } }),
      { status: 200, headers: { "Content-Type": "application/json" } },
    );
  }) as typeof fetch;
  try {
    await refreshTokens("rt");
    assert.ok(signal instanceof AbortSignal);
  } finally {
    globalThis.fetch = orig;
  }
});

test("H6: a Cursor shouldLogout is terminal and not retried", async () => {
  const orig = globalThis.fetch;
  let calls = 0;
  globalThis.fetch = (async () => {
    calls++;
    return new Response(JSON.stringify({ shouldLogout: true }), {
      status: 200,
      headers: { "Content-Type": "application/json" },
    });
  }) as typeof fetch;
  try {
    await assert.rejects(
      refreshCursorTokensWithRetry("rt", { accessToken: "at", email: "c@d.e" }),
      RefreshTokenExhaustedError,
    );
    assert.equal(calls, 1);
  } finally {
    globalThis.fetch = orig;
  }
});
