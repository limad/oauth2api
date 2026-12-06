// Per-request retry policy `jeeai-v1` (X-Oauth2Api-Policy), exit criterion T1 of
// JeeAi: for each upstream answer, the accounts called and the number of calls
// are exactly the ones the policy allows. Plus the telemetry headers.
import { test } from "node:test";
import assert from "node:assert/strict";
import { EventEmitter } from "node:events";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { AccountManager } from "../src/accounts/manager";
import { TokenData } from "../src/auth/types";
import { proxyWithRetry } from "../src/utils/http";
import { initRequestPolicy, parsePolicy, parseRunId, RequestPolicy } from "../src/utils/request-policy";

const tosBody = JSON.stringify({
  error: {
    code: 403,
    status: "PERMISSION_DENIED",
    details: [{ "@type": "type.googleapis.com/google.rpc.ErrorInfo", reason: "TOS_VIOLATION" }],
  },
});
const quota429 = JSON.stringify({
  error: {
    code: 429,
    status: "RESOURCE_EXHAUSTED",
    details: [{ "@type": "type.googleapis.com/google.rpc.ErrorInfo", reason: "QUOTA_EXHAUSTED" }],
  },
});
const ambiguous429 = JSON.stringify({ error: { code: 429, status: "RESOURCE_EXHAUSTED", message: "x" } });

function token(email: string, access = "a-" + email): TokenData {
  return {
    accessToken: access,
    refreshToken: "r-" + email,
    email,
    expiresAt: new Date(Date.now() + 3600_000).toISOString(),
    accountUuid: "u",
    provider: "gemini",
  };
}

async function withManager(
  fn: (m: AccountManager) => Promise<void>,
  refresh: (rt: string) => Promise<TokenData> = async () => {
    throw new Error("no refresh");
  },
): Promise<void> {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "oauth2api-jeeai-"));
  try {
    const m = new AccountManager(dir, { provider: "gemini", refresh });
    for (const e of ["a@x", "b@x", "c@x"]) m.addAccount(token(e));
    m.setStrategy("fill-first");
    await fn(m);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
}

function mockResponse(policy: RequestPolicy): any {
  const r = new EventEmitter() as any;
  Object.assign(r, { headers: {}, locals: { stats: {} }, headersSent: false, destroyed: false, writableEnded: false });
  r.setHeader = (k: string, v: string) => ((r.headers[k.toLowerCase()] = v), r);
  r.status = (c: number) => ((r.statusCode = c), r);
  r.json = (b: any) => ((r.body = b), (r.headersSent = true), r);
  initRequestPolicy(r, policy, null);
  return r;
}

type Answer = { status: number; body?: string } | "throw";

/** Plays one request; `answers` gives the upstream answer per call (the last one repeats). */
async function play(
  m: AccountManager,
  answers: Answer[],
  opts: { policy?: RequestPolicy; profile?: string } = {},
): Promise<{ calls: { email: string; access: string }[]; resp: any; served: boolean }> {
  const calls: { email: string; access: string }[] = [];
  const resp = mockResponse(opts.policy ?? "jeeai-v1");
  let served = false;
  await proxyWithRetry("T", resp, { debug: "off" } as any, {
    manager: m,
    profile: opts.profile,
    upstream: async (account) => {
      calls.push({ email: account.token.email, access: account.token.accessToken });
      const a = answers[Math.min(calls.length - 1, answers.length - 1)];
      if (a === "throw") throw new Error("socket hang up");
      return new Response(a.body ?? JSON.stringify({ ok: a.status < 400 }), { status: a.status });
    },
    success: async () => {
      served = true;
      resp.status(200).json({ ok: true });
    },
  });
  return { calls, resp, served };
}

const emails = (calls: { email: string }[]) => calls.map((c) => c.email);

test("jeeai-v1 400: one call, the refusal is returned, account untouched", () =>
  withManager(async (m) => {
    const { calls, resp } = await play(m, [{ status: 400, body: JSON.stringify({ error: { message: "bad param" } }) }]);
    assert.deepEqual(emails(calls), ["a@x"]);
    assert.equal(resp.statusCode, 400);
    assert.match(JSON.stringify(resp.body), /bad param/);
    assert.equal(resp.headers["x-oauth2api-attempts"], "1");
    assert.equal(resp.headers["x-oauth2api-request-error"], "client_error");
    assert.ok(m.getSnapshots().every((s) => s.available));
  }));

test("jeeai-v1 401: one refresh of the same account, the next call counts, no failover", () => {
  let refreshes = 0;
  return withManager(
    async (m) => {
      const { calls, resp } = await play(m, [{ status: 401 }, { status: 401 }]);
      assert.deepEqual(emails(calls), ["a@x", "a@x"], "same account twice, never b@x");
      assert.equal(calls[1].access, "fresh-a@x", "second call with the refreshed token");
      assert.equal(refreshes, 1);
      assert.equal(resp.statusCode, 401);
      assert.equal(resp.headers["x-oauth2api-attempts"], "2");
    },
    async () => {
      refreshes++;
      return token("a@x", "fresh-a@x");
    },
  );
});

test("jeeai-v1 401 then 200 after the refresh: served by the same account", () =>
  withManager(
    async (m) => {
      const { calls, served } = await play(m, [{ status: 401 }, { status: 200 }]);
      assert.deepEqual(emails(calls), ["a@x", "a@x"]);
      assert.ok(served);
    },
    async () => token("a@x", "fresh-a@x"),
  ));

test("jeeai-v1 403: one call, no failover, no retry", () =>
  withManager(async (m) => {
    const { calls, resp } = await play(m, [{ status: 403, body: JSON.stringify({ error: { message: "denied" } }) }]);
    assert.deepEqual(emails(calls), ["a@x"]);
    assert.equal(resp.statusCode, 403);
    assert.equal(resp.headers["x-oauth2api-request-error"], "forbidden");
  }));

test("default policy 403: still fails over (unchanged behaviour)", () =>
  withManager(async (m) => {
    const { calls, served } = await play(m, [{ status: 403 }, { status: 200 }], { policy: "default" });
    assert.deepEqual(emails(calls), ["a@x", "b@x"]);
    assert.ok(served);
  }));

test("jeeai-v1 TOS_VIOLATION: one call, provider paused, reported as tos_violation", () =>
  withManager(async (m) => {
    const { calls, resp } = await play(m, [{ status: 403, body: tosBody }]);
    assert.deepEqual(emails(calls), ["a@x"]);
    assert.equal(resp.headers["x-oauth2api-request-error"], "tos_violation");
    assert.ok(m.getSuspension());
    assert.equal(m.hasAvailableAccount(), false);
  }));

test("jeeai-v1 quota 429: one rotation to another account, then stop", () =>
  withManager(async (m) => {
    const { calls, resp } = await play(m, [{ status: 429, body: quota429 }]);
    assert.deepEqual(emails(calls), ["a@x", "b@x"], "one rotation, c@x never called");
    assert.equal(resp.statusCode, 429);
    assert.equal(resp.headers["x-oauth2api-attempts"], "2");
  }));

test("jeeai-v1 quota 429 then 200: served by the second account", () =>
  withManager(async (m) => {
    const { calls, served, resp } = await play(m, [{ status: 429, body: quota429 }, { status: 200 }]);
    assert.deepEqual(emails(calls), ["a@x", "b@x"]);
    assert.ok(served);
    assert.equal(resp.headers["x-oauth2api-account-id"], m.profileIdForEmail("b@x"));
  }));

test("jeeai-v1 quota 429 with a profile: no rotation", () =>
  withManager(async (m) => {
    const { calls } = await play(m, [{ status: 429, body: quota429 }], { profile: m.profileIdForEmail("b@x") });
    assert.deepEqual(emails(calls), ["b@x"]);
  }));

test("jeeai-v1 quota 429 and no other account available: stop after one call", () =>
  withManager(async (m) => {
    m.recordFailure("b@x", "rate_limit");
    m.recordFailure("c@x", "rate_limit");
    const { calls, resp } = await play(m, [{ status: 429, body: quota429 }]);
    assert.deepEqual(emails(calls), ["a@x"]);
    assert.equal(resp.statusCode, 429);
  }));

test("jeeai-v1 ambiguous 429: stop, no rotation, no cooldown", () =>
  withManager(async (m) => {
    const { calls, resp } = await play(m, [{ status: 429, body: ambiguous429 }]);
    assert.deepEqual(emails(calls), ["a@x"]);
    assert.equal(resp.statusCode, 429);
    assert.equal(resp.headers["x-oauth2api-request-error"], "request_rejected");
    assert.ok(m.getSnapshots().every((s) => s.available), "no account paused");
  }));

test("jeeai-v1 5xx: one retry on the same account, then the error", () =>
  withManager(async (m) => {
    const { calls, resp } = await play(m, [{ status: 503 }]);
    assert.deepEqual(emails(calls), ["a@x", "a@x"]);
    assert.equal(resp.statusCode, 503);
    assert.equal(resp.headers["x-oauth2api-attempts"], "2");
  }));

test("jeeai-v1 5xx then 200: served on the same account", () =>
  withManager(async (m) => {
    const { calls, served } = await play(m, [{ status: 500 }, { status: 200 }]);
    assert.deepEqual(emails(calls), ["a@x", "a@x"]);
    assert.ok(served);
  }));

test("jeeai-v1 network error or timeout: one retry on the same account, then 502", () =>
  withManager(async (m) => {
    const { calls, resp } = await play(m, ["throw"]);
    assert.deepEqual(emails(calls), ["a@x", "a@x"]);
    assert.equal(resp.statusCode, 502);
    assert.equal(resp.headers["x-oauth2api-request-error"], "network");
  }));

test("telemetry headers: request id, policy, account id (pseudonymous), attempts", () =>
  withManager(async (m) => {
    const { resp } = await play(m, [{ status: 200 }]);
    assert.match(resp.headers["x-oauth2api-request-id"], /^[0-9a-f-]{36}$/);
    assert.equal(resp.headers["x-oauth2api-policy"], "jeeai-v1");
    assert.equal(resp.headers["x-oauth2api-attempts"], "1");
    const id = resp.headers["x-oauth2api-account-id"];
    assert.equal(id, m.profileIdForEmail("a@x"));
    assert.ok(!id.includes("a@x"), "no email in the header");
  }));

test("policy and run id parsing", () => {
  assert.equal(parsePolicy(undefined), "default");
  assert.equal(parsePolicy(""), "default");
  assert.equal(parsePolicy("JeeAi-V1"), "jeeai-v1");
  assert.equal(parsePolicy("jeeai-v2"), null, "unknown policy refused, never served as default");
  assert.equal(parseRunId("run_01J9:abc-1.2"), "run_01J9:abc-1.2");
  assert.equal(parseRunId("bad id\r\nx"), null);
  assert.equal(parseRunId("x".repeat(65)), null);
});
