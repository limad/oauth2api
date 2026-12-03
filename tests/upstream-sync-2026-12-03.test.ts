// Fixes ported from upstream (CLIProxyAPI) on 2026-12-03, one block per fix.
import { test } from "node:test";
import assert from "node:assert/strict";
import {
  openaiToAnthropic,
  responsesToAnthropic,
  createStreamState,
  anthropicSSEToChat,
  makeResponsesState,
  anthropicSSEToResponses,
  toolArgsObject,
} from "../src/upstream/translator";
import { anthropicToGeminiContents, resolveGeminiModel } from "../src/upstream/gemini-translator";
import { callGeminiMessages, isGoogleInputTokenExceeded } from "../src/upstream/gemini-api";
import { REQUEST_ERROR_HEADER, profileHeader } from "../src/utils/http";
import { resolveAuthDir } from "../src/config";
import fs from "fs";
import os from "os";
import path from "path";

const parse = (chunk: string): any => JSON.parse(chunk.replace(/^data: /, "").trim());
const event = (chunk: string): any => JSON.parse(chunk.split("\n").find((l) => l.startsWith("data: "))!.slice(6));
const usage: any = { inputTokens: 0, outputTokens: 0, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 };

// ── 1. Claude `event: error` mid-stream (CPA 7075ec9e, 36c837c6) ──

const overloaded = { type: "error", error: { type: "overloaded_error", message: "Overloaded" } };

test("chat stream: Claude error event -> error chunk then [DONE]", () => {
  const state = createStreamState("sonnet", true);
  anthropicSSEToChat("message_start", { message: {} }, state);
  const out = anthropicSSEToChat("error", overloaded, state);
  assert.equal(out.length, 2);
  assert.deepEqual(parse(out[0]), { error: { message: "Overloaded", type: "overloaded_error" } });
  assert.equal(out[1], "data: [DONE]\n\n");
});

test("responses stream: Claude error event -> response.failed", () => {
  const state = makeResponsesState();
  const out = anthropicSSEToResponses("error", overloaded, state, "sonnet", usage);
  assert.equal(out.length, 1);
  assert.match(out[0], /^event: response\.failed\n/);
  const e = event(out[0]);
  assert.equal(e.type, "response.failed");
  assert.equal(e.response.status, "failed");
  assert.deepEqual(e.response.error, { code: "overloaded_error", message: "Overloaded" });
});

// ── 2. tool_choice allowed_tools / flat Responses function (CPA 7075ec9e, 9cc3ad8f) ──

const tools = [{ type: "function", function: { name: "a", parameters: { type: "object" } } }];
const chat = (tool_choice: any, extra: any = {}) =>
  openaiToAnthropic({ model: "claude-haiku-5-5", messages: [{ role: "user", content: "hi" }], tools, tool_choice, ...extra });
const responses = (tool_choice: any) =>
  responsesToAnthropic({
    model: "claude-haiku-5-5",
    input: "hi",
    tools: [{ type: "function", name: "a", parameters: { type: "object" } }],
    tool_choice,
  });

test("tool_choice: allowed_tools (Chat nested, Responses flat) maps to auto/any/none", () => {
  assert.deepEqual(chat({ type: "allowed_tools", allowed_tools: { mode: "required", tools: [] } }).tool_choice, { type: "any" });
  assert.deepEqual(chat({ type: "allowed_tools", allowed_tools: { mode: "auto", tools: [] } }).tool_choice, { type: "auto" });
  assert.deepEqual(responses({ type: "allowed_tools", mode: "required", tools: [] }).tool_choice, { type: "any" });
  assert.deepEqual(responses({ type: "allowed_tools", mode: "none", tools: [] }).tool_choice, { type: "none" });
});

test("tool_choice: flat Responses {type:function,name} -> tool; unknown shape dropped; tools kept whole", () => {
  assert.deepEqual(responses({ type: "function", name: "a" }).tool_choice, { type: "tool", name: "a" });
  assert.deepEqual(chat({ type: "function", function: { name: "a" } }).tool_choice, { type: "tool", name: "a" });
  const unknown = chat({ type: "web_search_preview" }, { parallel_tool_calls: false });
  assert.equal(unknown.tool_choice, undefined);
  assert.equal(unknown.tools.length, 1);
});

// ── 3. Parallel tool calls in one Gemini turn, responses in call order (CPA 13e06420, 6d4e9057, de472050) ──

const fcNames = (c: any) => c.parts.filter((p: any) => p.functionCall).map((p: any) => p.functionCall.name);
const frNames = (c: any) => c.parts.filter((p: any) => p.functionResponse).map((p: any) => p.functionResponse.name);

test("gemini: Chat parallel tool results -> one user turn, in call order", () => {
  const body = openaiToAnthropic({
    model: "gemini-4-argon",
    messages: [
      { role: "user", content: "go" },
      {
        role: "assistant",
        content: null,
        tool_calls: [
          { id: "c1", type: "function", function: { name: "f1", arguments: "{}" } },
          { id: "c2", type: "function", function: { name: "f2", arguments: "{}" } },
        ],
      },
      { role: "tool", tool_call_id: "c2", content: "r2" },
      { role: "tool", tool_call_id: "c1", content: "r1" },
    ],
  });
  const { contents } = anthropicToGeminiContents(body);
  assert.deepEqual(contents.map((c) => c.role), ["user", "model", "user"]);
  assert.deepEqual(fcNames(contents[1]), ["f1", "f2"]);
  assert.deepEqual(frNames(contents[2]), ["f1", "f2"]);
});

test("gemini: Responses parallel calls -> one model turn with both calls, one user turn", () => {
  const body = responsesToAnthropic({
    model: "gemini-4-argon",
    input: [
      { role: "user", content: "go" },
      { type: "function_call", call_id: "c1", name: "f1", arguments: "{}" },
      { type: "function_call", call_id: "c2", name: "f2", arguments: "{}" },
      { type: "function_call_output", call_id: "c1", output: "r1" },
      { type: "function_call_output", call_id: "c2", output: "r2" },
    ],
  });
  const { contents } = anthropicToGeminiContents(body);
  assert.deepEqual(contents.map((c) => c.role), ["user", "model", "user"]);
  assert.deepEqual(fcNames(contents[1]), ["f1", "f2"]);
  assert.deepEqual(frNames(contents[2]), ["f1", "f2"]);
});

test("gemini: responses with an unmatched id keep their order", () => {
  const { contents } = anthropicToGeminiContents({
    model: "gemini-4-argon",
    messages: [
      { role: "user", content: "go" },
      { role: "assistant", content: [
        { type: "tool_use", id: "c1", name: "f", input: {} },
        { type: "tool_use", id: "c2", name: "f", input: {} },
      ] },
      { role: "user", content: [
        { type: "tool_result", tool_use_id: "x2", content: "b" },
        { type: "tool_result", tool_use_id: "x1", content: "a" },
      ] },
    ],
  });
  assert.deepEqual(contents[2].parts.map((p: any) => p.functionResponse.id), ["x2", "x1"]);
});

// ── 4. Empty / null enum members (CPA 54ed2ba2) ──

const schemaOf = (parameters: any) =>
  anthropicToGeminiContents({
    model: "gemini-4-argon",
    messages: [{ role: "user", content: "hi" }],
    tools: [{ name: "t", description: "d", input_schema: parameters }],
  }).tools![0].functionDeclarations[0].parameters;

test("gemini schema: empty and null enum members dropped, hint and nullable added", () => {
  const p = schemaOf({
    type: "object",
    properties: {
      mode: { type: "string", enum: ["", "llm", null], description: "Mode" },
      only: { type: "string", enum: [" "] },
      ok: { type: "string", enum: ["a", "b"] },
    },
  });
  assert.deepEqual(p.properties.mode.enum, ["llm"]);
  assert.equal(p.properties.mode.nullable, true);
  assert.equal(p.properties.mode.description, 'Mode (Empty string "" allowed)');
  assert.equal(p.properties.only.enum, undefined);
  assert.equal(p.properties.only.description, 'Allowed: ""');
  assert.deepEqual(p.properties.ok, { type: "string", enum: ["a", "b"] });
});

// ── 5. Claude via Antigravity: thinking budget >= 1024 or none (CPA b11aacdd) ──

const thinkingOf = (model: string, max_tokens: number) =>
  anthropicToGeminiContents({
    model,
    max_tokens,
    thinking: { type: "adaptive" },
    output_config: { effort: "high" },
    messages: [{ role: "user", content: "hi" }],
  }).generationConfig.thinkingConfig;

test("ag/claude adaptive: budget under 1024 -> no thinkingConfig; enough room -> kept", () => {
  assert.equal(thinkingOf("ag/claude-opus-5-5-low", 1500), undefined);
  assert.equal(thinkingOf("ag/claude-opus-5-5-low", 4096).thinkingBudget, 2048);
  assert.equal(thinkingOf("gemini-4-argon", 1500).thinkingBudget, 750);
});

test("ag/claude enabled: budget >= max_tokens lowered under it; disabled left alone", () => {
  const gc = (thinking: any) =>
    anthropicToGeminiContents({ model: "ag/claude-sonnet-5-5-medium", max_tokens: 4000, thinking, messages: [{ role: "user", content: "hi" }] })
      .generationConfig.thinkingConfig;
  assert.equal(gc({ type: "enabled", budget_tokens: 8000 }).thinkingBudget, 3999);
  assert.deepEqual(gc({ type: "disabled" }), { thinkingBudget: 0 });
});

// ── 6. Google context overflow -> "prompt is too long" (CPA ff9339fe) ──

const account: any = { token: { accessToken: "t", geminiProjectId: "p", email: "g@x" } };
const config: any = { timeouts: { "messages-ms": 5000, "stream-messages-ms": 5000 } };
const request = (body: any): any => ({ headers: { authorization: "Bearer k" }, body });

async function withFetch(reply: () => Response, fn: () => Promise<void>): Promise<void> {
  const real = globalThis.fetch;
  globalThis.fetch = (async () => reply()) as any;
  try {
    await fn();
  } finally {
    globalThis.fetch = real;
  }
}

const googleError = (message: string) =>
  new Response(JSON.stringify({ error: { code: 400, message, status: "INVALID_ARGUMENT" } }), {
    status: 400,
    headers: { "Content-Type": "application/json" },
  });
const hi = (stream = false) => request({ model: "gemini-4-argon", stream, messages: [{ role: "user", content: "hi" }] });

test("gemini 400 input token count -> Anthropic error prefixed with prompt is too long", () =>
  withFetch(
    () => googleError("The input token count (1200000) exceeds the maximum number of tokens allowed (1048576)."),
    async () => {
      const r = await callGeminiMessages({ request: hi(), account, config });
      assert.equal(r.status, 400);
      const body = await r.json();
      assert.equal(body.error.type, "invalid_request_error");
      assert.match(body.error.message, /^prompt is too long: The input token count \(1200000\) exceeds/);
    },
  ));

test("gemini 400: other messages untouched; matcher idempotent and ignores output limits", () =>
  withFetch(
    () => googleError("Invalid JSON payload received."),
    async () => {
      const r = await callGeminiMessages({ request: hi(), account, config });
      assert.equal(r.status, 400);
      assert.equal((await r.json()).error.message, "Invalid JSON payload received.");
      assert.equal(isGoogleInputTokenExceeded("input token count exceeds the maximum"), true);
      assert.equal(isGoogleInputTokenExceeded("The output token count exceeds the maximum"), false);
    },
  ));

// ── 7. 200 stream with no event at all -> 502 (CPA 20be744e) ──

test("gemini stream: empty or HTML 200 body -> 502 flagged as request error", async () => {
  for (const bodyText of ["", "<html><body>Bad gateway</body></html>"]) {
    await withFetch(
      () => new Response(bodyText, { status: 200, headers: { "Content-Type": "text/event-stream" } }),
      async () => {
        const r = await callGeminiMessages({ request: hi(true), account, config });
        assert.equal(r.status, 502, JSON.stringify(bodyText));
        assert.equal(r.headers.get(REQUEST_ERROR_HEADER), "empty_output");
      },
    );
  }
});

test("gemini stream: a normal stream still answers 200", () =>
  withFetch(
    () =>
      new Response(
        `data: ${JSON.stringify({ response: { candidates: [{ content: { parts: [{ text: "ok" }] }, finishReason: "STOP" }] } })}\n\n`,
        { status: 200, headers: { "Content-Type": "text/event-stream" } },
      ),
    async () => {
      const r = await callGeminiMessages({ request: hi(true), account, config });
      assert.equal(r.status, 200);
      assert.match(await r.text(), /"text":"ok"/);
    },
  ));

// ── 8. Non-object tool arguments (CPA c975104f, f7137853) ──

test("tool args: object kept, empty/null/broken -> {}, array/scalar -> {params}", () => {
  assert.deepEqual(toolArgsObject('{"a":1}'), { a: 1 });
  assert.deepEqual(toolArgsObject({ a: 1 }), { a: 1 });
  for (const v of ["", "  ", "null", null, undefined]) assert.deepEqual(toolArgsObject(v), {}, String(v));
  assert.deepEqual(toolArgsObject("[1]"), { params: "[1]" });
  assert.deepEqual(toolArgsObject("42"), { params: "42" });
  assert.deepEqual(toolArgsObject('{"a":'), {});
});

test("tool args: Chat tool call with array arguments reaches Claude as an object", () => {
  const body = openaiToAnthropic({
    model: "claude-haiku-5-5",
    messages: [
      { role: "user", content: "go" },
      { role: "assistant", content: null, tool_calls: [{ id: "c1", type: "function", function: { name: "f", arguments: "[1,2]" } }] },
      { role: "tool", tool_call_id: "c1", content: "ok" },
    ],
  });
  assert.deepEqual(body.messages[1].content[0].input, { params: "[1,2]" });
});

// ── 9. Antigravity public names neon / carbon (CPA 99bc0001 catalogue) ──

test("gemini aliases: gemini-4-neon and gemini-4-carbon -> -medium", () => {
  assert.equal(resolveGeminiModel("gemini-4-neon"), "gemini-4-neon-medium");
  assert.equal(resolveGeminiModel("gemini-4-carbon"), "gemini-4-carbon-medium");
  assert.equal(resolveGeminiModel("gemini-4-neon-high"), "gemini-4-neon-high");
});

// ── Rename auth2api -> oauth2api, with compatibility ──

test("rename: x-oauth2api-profile read first, former x-auth2api-profile still honoured", () => {
  const req = (h: Record<string, string>) => ({ header: (n: string) => h[n.toLowerCase()] });
  assert.equal(profileHeader(req({ "x-oauth2api-profile": "a" })), "a");
  assert.equal(profileHeader(req({ "x-auth2api-profile": "b" })), "b");
  assert.equal(profileHeader(req({ "x-oauth2api-profile": "a", "x-auth2api-profile": "b" })), "a");
  assert.equal(profileHeader(req({})), undefined);
});

test("rename: default ~/.oauth2api falls back to an existing ~/.auth2api only", () => {
  const home = fs.mkdtempSync(path.join(os.tmpdir(), "oauth2api-home-"));
  const saved = process.env.HOME;
  process.env.HOME = home;
  try {
    assert.equal(resolveAuthDir("~/.oauth2api"), path.join(home, ".oauth2api"));
    fs.mkdirSync(path.join(home, ".auth2api"));
    assert.equal(resolveAuthDir("~/.oauth2api"), path.join(home, ".auth2api"));
    fs.mkdirSync(path.join(home, ".oauth2api"));
    assert.equal(resolveAuthDir("~/.oauth2api"), path.join(home, ".oauth2api"));
  } finally {
    process.env.HOME = saved;
    fs.rmSync(home, { recursive: true, force: true });
  }
});
