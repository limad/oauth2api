// Regression tests for audit findings M7.1 (`at/` prefix over HTTP) and B3.3
// (/admin/reload drops an account whose token file was deleted).
import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { buildRegistry } from "../src/providers/registry";
import { createServer } from "../src/server";
import { AccountManager } from "../src/accounts/manager";
import { TokenData } from "../src/auth/types";
import { saveToken, tokenFilePath } from "../src/auth/token-storage";

const tmp = () => fs.mkdtempSync(path.join(os.tmpdir(), "oauth2api-route-"));

const token = (email: string, over: Partial<TokenData> = {}): TokenData => ({
  accessToken: "a-" + email,
  refreshToken: "r-" + email,
  email,
  expiresAt: new Date(Date.now() + 3600_000).toISOString(),
  accountUuid: "u",
  provider: "codex",
  ...over,
});

function quiet<T>(fn: () => Promise<T>): Promise<T> {
  const log = console.log;
  const error = console.error;
  console.log = () => {};
  console.error = () => {};
  return fn().finally(() => {
    console.log = log;
    console.error = error;
  });
}

test("M7.1: `at/` forces Anthropic on the HTTP routes, never another backend", () =>
  quiet(async () => {
    const dir = tmp();
    // Only a Codex account: an `at/gpt-*` request used to be routed to Codex.
    saveToken(dir, token("c@x"));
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
      } as any,
      registry,
    );
    const upstreamHosts: string[] = [];
    const orig = globalThis.fetch;
    globalThis.fetch = (async (input: any, init?: any) => {
      const url = String(input?.url ?? input);
      if (url.startsWith("http://127.0.0.1")) return orig(input, init);
      upstreamHosts.push(new URL(url).host);
      return new Response("{}", { status: 500 });
    }) as typeof fetch;
    const server = app.listen(0, "127.0.0.1");
    await new Promise<void>((r) => server.once("listening", () => r()));
    try {
      const base = `http://127.0.0.1:${(server.address() as any).port}`;
      for (const [route, body] of [
        ["/v1/chat/completions", { model: "at/gpt-5.5", messages: [{ role: "user", content: "hi" }] }],
        ["/v1/messages", { model: "at/gpt-5.5", max_tokens: 10, messages: [{ role: "user", content: "hi" }] }],
        ["/v1/responses", { model: "at/gpt-5.5", input: "hi" }],
      ] as const) {
        const r = await fetch(`${base}${route}`, {
          method: "POST",
          headers: { "Content-Type": "application/json", Authorization: "Bearer sk-test" },
          body: JSON.stringify(body),
        });
        assert.notEqual(r.status, 200, route);
      }
      assert.ok(!upstreamHosts.includes("chatgpt.com"), `routed to Codex: ${upstreamHosts}`);
    } finally {
      globalThis.fetch = orig;
      await new Promise<void>((r) => server.close(() => r()));
      fs.rmSync(dir, { recursive: true, force: true });
    }
  }));

function manager(dir: string): AccountManager {
  return new AccountManager(dir, {
    provider: "codex",
    refresh: async (): Promise<TokenData> => {
      throw new Error("no refresh in this test");
    },
  });
}

test("B3.3: reload drops an account whose token file was deleted, keeps the others", () =>
  quiet(async () => {
    const dir = tmp();
    try {
      for (const e of ["a@x", "b@x"]) saveToken(dir, token(e));
      const m = manager(dir);
      m.load();
      fs.unlinkSync(tokenFilePath(dir, "codex", "a@x"));
      const stats = await m.reload();
      assert.deepEqual(stats.removed, ["a@x"]);
      assert.deepEqual(stats.unchanged, ["b@x"]);
      assert.equal(m.accountCount, 1);
      for (let i = 0; i < 3; i++) assert.equal(m.getNextAccount().account?.token.email, "b@x");
      // The file is not written back: the account is gone for good.
      assert.ok(!fs.existsSync(tokenFilePath(dir, "codex", "a@x")));
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  }));

test("B3.3: deleting the sticky account resets the cursor without crashing", () =>
  quiet(async () => {
    const dir = tmp();
    try {
      for (const e of ["a@x", "b@x", "c@x"]) saveToken(dir, token(e));
      const m = manager(dir);
      m.load();
      m.setStrategy("sticky");
      const first = m.getNextAccount().account!.token.email;
      fs.unlinkSync(tokenFilePath(dir, "codex", first));
      await m.reload();
      const next = m.getNextAccount().account?.token.email;
      assert.ok(next && next !== first, `got ${next}`);
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  }));

test("B3.3: an unreadable token file does not drop the account", () =>
  quiet(async () => {
    const dir = tmp();
    try {
      saveToken(dir, token("a@x"));
      const m = manager(dir);
      m.load();
      fs.writeFileSync(tokenFilePath(dir, "codex", "a@x"), "{ not json");
      const stats = await m.reload();
      assert.deepEqual(stats.removed, []);
      assert.equal(m.accountCount, 1);
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  }));
