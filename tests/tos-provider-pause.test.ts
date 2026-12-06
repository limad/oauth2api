// A Google 403 TOS_VIOLATION stops the request on the flagged account and
// pauses every account of the provider (persisted in the auth dir), instead of
// failing over to the next account (2026-12-06, after a real suspension where
// the failover would have exposed the remaining accounts).
import { test } from "node:test";
import assert from "node:assert/strict";
import { EventEmitter } from "node:events";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { AccountManager, MAX_RESET_HINT_MS, PROVIDER_SUSPENDED_ERROR } from "../src/accounts/manager";
import { TokenData } from "../src/auth/types";
import { proxyWithRetry } from "../src/utils/http";

const tosBody = JSON.stringify({
  error: {
    code: 403,
    message: "This service has been disabled in this account for violation of Terms of Service.",
    status: "PERMISSION_DENIED",
    details: [{ "@type": "type.googleapis.com/google.rpc.ErrorInfo", reason: "TOS_VIOLATION", domain: "cloudcode-pa.googleapis.com" }],
  },
});
const plain403 = JSON.stringify({ error: { code: 403, status: "PERMISSION_DENIED", message: "nope" } });

function token(email: string, access = "a-" + email): TokenData {
  return {
    accessToken: access,
    refreshToken: "r-" + access,
    email,
    expiresAt: new Date(Date.now() + 3600_000).toISOString(),
    accountUuid: "u",
    provider: "gemini",
  };
}

function newManager(dir: string): AccountManager {
  return new AccountManager(dir, {
    provider: "gemini",
    refresh: async (): Promise<TokenData> => {
      throw new Error("no refresh in this test");
    },
  });
}

async function withDir(fn: (dir: string) => Promise<void>): Promise<void> {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "oauth2api-tos-"));
  try {
    await fn(dir);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
}

function mockResponse(): any {
  const r = new EventEmitter() as any;
  Object.assign(r, { headers: {}, locals: { stats: {} }, headersSent: false, destroyed: false, writableEnded: false });
  r.setHeader = (k: string, v: string) => ((r.headers[k.toLowerCase()] = v), r);
  r.status = (c: number) => ((r.statusCode = c), r);
  r.json = (b: any) => ((r.body = b), (r.headersSent = true), r);
  return r;
}

const suspensionFile = (dir: string) => path.join(dir, ".suspended-gemini.json");

async function hitTos(m: AccountManager, flagged: string): Promise<{ calls: string[]; resp: any }> {
  const calls: string[] = [];
  const resp = mockResponse();
  await proxyWithRetry("T", resp, { debug: "off" } as any, {
    manager: m,
    upstream: async (account) => {
      calls.push(account.token.email);
      return new Response(account.token.email === flagged ? tosBody : JSON.stringify({ ok: true }), {
        status: account.token.email === flagged ? 403 : 200,
      });
    },
    success: async () => assert.fail("must not reach another account"),
  });
  return { calls, resp };
}

test("TOS_VIOLATION: one attempt, no failover, every account of the provider paused and persisted", () =>
  withDir(async (dir) => {
    const m = newManager(dir);
    for (const e of ["a@x", "b@x", "c@x"]) m.addAccount(token(e));
    // fill-first: a@x is always picked first.
    m.setStrategy("fill-first");
    const before = Date.now();
    const { calls, resp } = await hitTos(m, "a@x");
    assert.deepEqual(calls, ["a@x"], "no other account tried");
    assert.equal(resp.statusCode, 403);
    assert.match(JSON.stringify(resp.body), /Terms of Service/, "the upstream reason reaches the client");
    const snaps = m.getSnapshots();
    for (const s of snaps) {
      assert.equal(s.available, false, s.email + " paused");
      assert.ok(s.cooldownUntil - before >= MAX_RESET_HINT_MS - 5_000, s.email + " paused for the long hint");
    }
    assert.equal(snaps.find((s) => s.email === "a@x")!.lastError, "forbidden: TOS_VIOLATION");
    assert.equal(snaps.find((s) => s.email === "b@x")!.lastError, PROVIDER_SUSPENDED_ERROR);
    assert.ok(m.getSuspension(), "suspension visible");
    const saved = JSON.parse(fs.readFileSync(suspensionFile(dir), "utf-8"));
    assert.equal(saved.email, "a@x");
    assert.equal(fs.statSync(suspensionFile(dir)).mode & 0o777, 0o600);
    assert.equal(m.hasAvailableAccount(), false, "nothing left to serve the provider");
  }));

test("TOS_VIOLATION: the pause survives a restart (load), the dot file is never read as a token", () =>
  withDir(async (dir) => {
    const m = newManager(dir);
    for (const e of ["a@x", "b@x"]) m.addAccount(token(e));
    m.suspendProvider("a@x", Date.now() + MAX_RESET_HINT_MS);
    const restarted = newManager(dir);
    restarted.load();
    const snaps = restarted.getSnapshots();
    assert.equal(snaps.length, 2, "two token files, the suspension file is not an account");
    assert.ok(snaps.every((s) => !s.available), "all still paused after restart");
    assert.equal(restarted.getNextAccount().account, null);
  }));

test("TOS_VIOLATION: a re-login of the flagged account lifts the provider pause; another account's re-login does not", () =>
  withDir(async (dir) => {
    const m = newManager(dir);
    for (const e of ["a@x", "b@x", "c@x"]) m.addAccount(token(e));
    m.suspendProvider("a@x", Date.now() + MAX_RESET_HINT_MS);
    m.addAccount(token("b@x", "new-b"));
    assert.ok(m.getSuspension(), "b@x re-login: provider still paused");
    assert.equal(m.getSnapshots().find((s) => s.email === "c@x")!.available, false);
    m.addAccount(token("a@x", "new-a"));
    assert.equal(m.getSuspension(), null);
    assert.ok(m.getSnapshots().every((s) => s.available), "all accounts usable again");
    assert.equal(fs.existsSync(suspensionFile(dir)), false, "file removed");
  }));

test("TOS_VIOLATION: a new token on disk for the flagged account (reload) lifts the pause", () =>
  withDir(async (dir) => {
    const m = newManager(dir);
    for (const e of ["a@x", "b@x"]) m.addAccount(token(e));
    m.suspendProvider("a@x", Date.now() + MAX_RESET_HINT_MS);
    // `--login` in another process rewrote a@x's token file.
    const other = newManager(dir);
    other.addAccount(token("a@x", "relogged"));
    await m.reload();
    assert.equal(m.getSuspension(), null);
    assert.ok(m.getSnapshots().every((s) => s.available));
  }));

test("TOS_VIOLATION: an expired suspension file is removed at load and pauses nothing", () =>
  withDir(async (dir) => {
    const m = newManager(dir);
    for (const e of ["a@x", "b@x"]) m.addAccount(token(e));
    fs.writeFileSync(suspensionFile(dir), JSON.stringify({ email: "a@x", at: "", until: Date.now() - 1000 }));
    const restarted = newManager(dir);
    restarted.load();
    assert.ok(restarted.getSnapshots().every((s) => s.available));
    assert.equal(fs.existsSync(suspensionFile(dir)), false);
  }));

test("plain 403 (no TOS_VIOLATION) keeps the H4 failover and pauses only that account", () =>
  withDir(async (dir) => {
    const m = newManager(dir);
    for (const e of ["a@x", "b@x"]) m.addAccount(token(e));
    m.setStrategy("fill-first");
    const calls: string[] = [];
    let served = "";
    const resp = mockResponse();
    await proxyWithRetry("T", resp, { debug: "off" } as any, {
      manager: m,
      upstream: async (account) => {
        calls.push(account.token.email);
        return account.token.email === "a@x"
          ? new Response(plain403, { status: 403 })
          : new Response("{}", { status: 200 });
      },
      success: async (_u, account) => {
        served = account.token.email;
      },
    });
    assert.deepEqual(calls, ["a@x", "b@x"]);
    assert.equal(served, "b@x");
    assert.equal(m.getSuspension(), null, "no provider pause");
    assert.equal(fs.existsSync(suspensionFile(dir)), false);
  }));
