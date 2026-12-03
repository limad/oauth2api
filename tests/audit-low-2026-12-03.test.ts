// Regression tests for the remaining low findings of the 2026-12-03 audit
// (M4.2, M7.2, M5.1, B3.2a, M7.3).
import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { EventEmitter } from "node:events";
import { responsesToAnthropic } from "../src/upstream/translator";
import { anthropicToChatRequest } from "../src/upstream/chat-adapter";
import { AccountManager } from "../src/accounts/manager";
import { TokenData } from "../src/auth/types";
import { handleStreamingResponse } from "../src/upstream/streaming";
import { listCopilotModels } from "../src/upstream/copilot-api";
import { multipartField, replaceMultipartField } from "../src/upstream/mistral-api";

test("M4.2: parallel Responses function calls share one assistant turn down to Chat", () => {
  const anth = responsesToAnthropic({
    model: "claude-sonnet-4-6",
    input: [
      { role: "user", content: "read both" },
      { type: "function_call", call_id: "c1", name: "read", arguments: '{"p":"a"}' },
      { type: "function_call", call_id: "c2", name: "read", arguments: '{"p":"b"}' },
      { type: "function_call_output", call_id: "c1", output: "A" },
      { type: "function_call_output", call_id: "c2", output: "B" },
      { role: "user", content: "thanks" },
    ],
  });
  assert.deepEqual(anth.messages.map((m: any) => m.role), ["user", "assistant", "user", "user"]);
  assert.deepEqual(anth.messages[1].content.map((b: any) => b.id), ["c1", "c2"]);
  assert.deepEqual(anth.messages[2].content.map((b: any) => b.tool_use_id), ["c1", "c2"]);
  // The user's text is not merged behind the tool results.
  assert.equal(anth.messages[3].content, "thanks");

  const chat = anthropicToChatRequest(anth);
  const roles = chat.messages.map((m: any) => m.role);
  assert.deepEqual(roles, ["user", "assistant", "tool", "tool", "user"]);
  assert.deepEqual(chat.messages[1].tool_calls.map((t: any) => t.id), ["c1", "c2"]);
});

const token = (email: string): TokenData => ({
  accessToken: "a",
  refreshToken: "r",
  email,
  expiresAt: new Date(Date.now() + 3600_000).toISOString(),
  accountUuid: "u",
  provider: "gemini",
});

test("M7.2: with every eligible account paused, the reason comes from those accounts", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "oauth2api-low-"));
  const log = console.log;
  console.log = () => {};
  try {
    const m = new AccountManager(dir, {
      provider: "gemini",
      refresh: async () => {
        throw new Error("no refresh");
      },
    });
    for (const e of ["eligible@x", "other@x"]) m.addAccount(token(e));
    m.recordFailure("eligible@x", "forbidden", "nope");
    m.recordFailure("other@x", "rate_limit", "slow down", Date.now() + 60_000);
    const r = m.getNextAccount((e) => e === "eligible@x");
    assert.equal(r.account, null);
    // Used to report the other account's rate_limit (best priority) and its Retry-After.
    assert.equal(r.failureKind, "forbidden");
    assert.equal(r.retryAfterMs, null);
  } finally {
    console.log = log;
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

function mockResponse(): any {
  const r = new EventEmitter() as any;
  Object.assign(r, { headers: {}, chunks: [], locals: {}, headersSent: false, destroyed: false });
  r.setHeader = (k: string, v: string) => ((r.headers[k.toLowerCase()] = v), r);
  r.status = (c: number) => ((r.statusCode = c), r);
  r.flushHeaders = () => (r.headersSent = true);
  r.write = (c: any) => (r.chunks.push(c), true);
  r.end = () => ((r.ended = true), r);
  return r;
}

test("M5.1: Anthropic stream input tokens come from message_start when message_delta omits them", async () => {
  const sse =
    'event: message_start\ndata: {"type":"message_start","message":{"usage":{"input_tokens":42,"cache_read_input_tokens":7,"output_tokens":1}}}\n\n' +
    'event: message_delta\ndata: {"type":"message_delta","usage":{"output_tokens":9}}\n\n';
  const upstream = new Response(new TextEncoder().encode(sse));
  const result = await handleStreamingResponse(upstream, mockResponse());
  assert.equal(result.usage.inputTokens, 42);
  assert.equal(result.usage.cacheReadInputTokens, 7);
  assert.equal(result.usage.outputTokens, 9);
});

test("B3.2a: the Copilot model list is fetched once, then served from cache", async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "oauth2api-low-"));
  const orig = globalThis.fetch;
  let calls = 0;
  globalThis.fetch = (async () => {
    calls++;
    return new Response(JSON.stringify({ data: [{ id: "gpt-x" }] }), { status: 200 });
  }) as typeof fetch;
  try {
    const m = new AccountManager(dir, {
      provider: "copilot",
      refresh: async () => {
        throw new Error("no refresh");
      },
    });
    m.addAccount({ ...token("gh"), provider: "copilot" });
    const a = await listCopilotModels(m);
    const b = await listCopilotModels(m);
    assert.deepEqual(a, [{ id: "copilot-gpt-x", owned_by: "github-copilot" }]);
    assert.deepEqual(b, a);
    assert.equal(calls, 1);
  } finally {
    globalThis.fetch = orig;
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

const part = (headers: string, value: string) => `--XYZ\r\n${headers}\r\n\r\n${value}\r\n`;

test("M7.3: multipart fields are matched on the part name, not on any `name=\"…\"` text", () => {
  const body = Buffer.from(
    part('Content-Disposition: form-data; name="file"; filename="model"\r\nContent-Type: audio/wav', 'RIFF name="model" data') +
      part('Content-Disposition: form-data; name="model"', "mistral/voxtral-mini") +
      part('Content-Disposition: form-data; name="stream"', "true") +
      "--XYZ--\r\n",
  );
  assert.equal(multipartField(body, "model"), "mistral/voxtral-mini");
  assert.equal(multipartField(body, "stream"), "true");
  assert.equal(multipartField(body, "absent"), null);
  const out = replaceMultipartField(body, "model", "voxtral-mini");
  assert.equal(multipartField(out, "model"), "voxtral-mini");
  // The audio part is untouched.
  assert.ok(out.toString("latin1").includes('RIFF name="model" data'));
  assert.equal(out.length, body.length - "mistral/".length);
});
