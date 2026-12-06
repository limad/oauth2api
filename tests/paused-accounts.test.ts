// Operator pause, per account: `<auth-dir>/.paused-<provider>.json` lists the
// emails that must not be used. A paused account is never chosen (not even
// through x-oauth2api-profile), never refreshed, and its token is kept so a
// resume needs no re-login (2026-12-06, after the Antigravity suspension).
import { test } from "node:test";
import assert from "node:assert/strict";
import { EventEmitter } from "node:events";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { AccountManager } from "../src/accounts/manager";
import { TokenData } from "../src/auth/types";
import { proxyWithRetry } from "../src/utils/http";

function token(email: string, expiresInMs = 3600_000): TokenData {
  return {
    accessToken: "a-" + email,
    refreshToken: "r-" + email,
    email,
    expiresAt: new Date(Date.now() + expiresInMs).toISOString(),
    accountUuid: "u",
    provider: "gemini",
  };
}

function newManager(dir: string, refreshed: string[] = []): AccountManager {
  return new AccountManager(dir, {
    provider: "gemini",
    refresh: async (refreshToken: string): Promise<TokenData> => {
      refreshed.push(refreshToken);
      throw new Error("no refresh in this test");
    },
  });
}

async function withDir(fn: (dir: string) => Promise<void>): Promise<void> {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "oauth2api-paused-"));
  try {
    await fn(dir);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
}

const pausedFile = (dir: string) => path.join(dir, ".paused-gemini.json");
const pause = (dir: string, emails: string[]) =>
  fs.writeFileSync(pausedFile(dir), JSON.stringify({ emails }));

function mockResponse(): any {
  const r = new EventEmitter() as any;
  Object.assign(r, { headers: {}, locals: { stats: {} }, headersSent: false, destroyed: false, writableEnded: false });
  r.setHeader = (k: string, v: string) => ((r.headers[k.toLowerCase()] = v), r);
  r.status = (c: number) => ((r.statusCode = c), r);
  r.json = (b: any) => ((r.body = b), (r.headersSent = true), r);
  return r;
}

async function loaded(dir: string, emails: string[], refreshed: string[] = []): Promise<AccountManager> {
  const seed = newManager(dir);
  for (const e of emails) seed.addAccount(token(e));
  const m = newManager(dir, refreshed);
  m.load();
  return m;
}

test("paused account: skipped by both strategies, shown as paused, the others still serve", () =>
  withDir(async (dir) => {
    pause(dir, ["a@x"]);
    const m = await loaded(dir, ["a@x", "b@x"]);
    for (const strategy of ["fill-first", "sticky"] as const) {
      m.setStrategy(strategy);
      for (let i = 0; i < 4; i++) {
        assert.equal(m.getNextAccount().account?.token.email, "b@x", `${strategy} never hands out a@x`);
      }
    }
    const a = m.getSnapshots().find((s) => s.email === "a@x")!;
    assert.equal(a.paused, true);
    assert.equal(a.available, false);
    assert.equal(m.getSnapshots().find((s) => s.email === "b@x")!.paused, false);
    assert.equal(m.hasAvailableAccount(), true);
  }));

test("every account paused: 503 'paused', no upstream call, no Retry-After", () =>
  withDir(async (dir) => {
    pause(dir, ["a@x", "b@x"]);
    const m = await loaded(dir, ["a@x", "b@x"]);
    const r = m.getNextAccount();
    assert.equal(r.account, null);
    assert.equal((r as any).failureKind, "paused");
    assert.equal(m.hasAvailableAccount(), false);
    const calls: string[] = [];
    const resp = mockResponse();
    await proxyWithRetry("T", resp, { debug: "off" } as any, {
      manager: m,
      upstream: async (account) => {
        calls.push(account.token.email);
        return new Response("{}", { status: 200 });
      },
      success: async () => assert.fail("no account may serve"),
    });
    assert.deepEqual(calls, []);
    assert.equal(resp.statusCode, 503);
    assert.match(JSON.stringify(resp.body), /paused by the operator/);
    assert.equal(resp.headers["retry-after"], undefined);
  }));

test("a filter matching only a paused account does not fall back to it", () =>
  withDir(async (dir) => {
    pause(dir, ["a@x"]);
    const m = await loaded(dir, ["a@x", "b@x"]);
    const r = m.getNextAccount((e) => e === "a@x");
    assert.equal(r.account, null);
    assert.equal((r as any).failureKind, "paused");
  }));

test("x-oauth2api-profile on a paused account is refused", () =>
  withDir(async (dir) => {
    pause(dir, ["a@x"]);
    const m = await loaded(dir, ["a@x", "b@x"]);
    const profile = m.getSnapshots().length && (m as any).profileIdForEmail("a@x");
    const r = m.getAccountByProfileId(profile);
    assert.equal(r.account, null);
    assert.equal((r as any).failureKind, "paused");
  }));

test("pause and resume through reload, token kept (no re-login)", () =>
  withDir(async (dir) => {
    const m = await loaded(dir, ["a@x"]);
    assert.equal(m.getNextAccount().account?.token.email, "a@x");
    pause(dir, ["a@x"]);
    await m.reload();
    assert.equal(m.getNextAccount().account, null, "paused after reload");
    fs.unlinkSync(pausedFile(dir));
    await m.reload();
    const back = m.getNextAccount().account;
    assert.equal(back?.token.email, "a@x", "resumed after reload");
    assert.equal(back?.token.accessToken, "a-a@x", "same token");
  }));

test("an unreadable pause file keeps the previous pauses", () =>
  withDir(async (dir) => {
    pause(dir, ["a@x"]);
    const m = await loaded(dir, ["a@x", "b@x"]);
    fs.writeFileSync(pausedFile(dir), "{not json");
    await m.reload();
    assert.equal(m.isPaused("a@x"), true);
    assert.equal(m.getSnapshots().length, 2, "the dot file is never read as a token");
  }));

test("a paused account with an expiring token is not refreshed", () =>
  withDir(async (dir) => {
    const seed = newManager(dir);
    seed.addAccount(token("a@x", 60_000));
    pause(dir, ["a@x"]);
    const refreshed: string[] = [];
    const m = newManager(dir, refreshed);
    m.load();
    await (m as any).refreshAll();
    assert.deepEqual(refreshed, [], "no refresh call for a paused account");
    fs.unlinkSync(pausedFile(dir));
    await m.reload();
    await (m as any).refreshAll();
    assert.deepEqual(refreshed, ["r-a@x"], "refreshed once resumed");
  }));
