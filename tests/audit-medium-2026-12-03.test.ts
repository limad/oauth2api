// Regression tests for the medium/low findings of the 2026-12-03 audit confirmed in the code.
import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { replayStatsEvents } from "../src/stats/storage";
import { anthropicToResponsesRequest, chatToResponsesRequest } from "../src/upstream/responses-translator";
import { responsesToAnthropic } from "../src/upstream/translator";
import { buildIpAllowList, logUrl } from "../src/server";
import { loadConfig } from "../src/config";

const tmp = () => fs.mkdtempSync(path.join(os.tmpdir(), "oauth2api-medium-"));

test("M3.1: stats lines of every provider survive a replay", () => {
  const dir = tmp();
  try {
    const file = path.join(dir, "stats.jsonl");
    const providers = ["anthropic", "codex", "copilot", "cursor", "gemini", "mistral"];
    fs.writeFileSync(
      file,
      providers
        .map((provider) =>
          JSON.stringify({
            v: 1,
            ts: "2026-12-03T00:00:00.000Z",
            apiKeyHash: "h",
            ip: "127.0.0.1",
            ua: "t",
            endpoint: "POST /v1/messages",
            model: "m",
            provider,
            accountEmail: "a@b.c",
            status: "success",
            failureKind: null,
            statusCode: 200,
            latencyMs: 1,
            usage: null,
          }),
        )
        .join("\n") + "\n",
    );
    const seen: string[] = [];
    const r = replayStatsEvents(file, (e) => seen.push(e.provider as string));
    assert.deepEqual(r, { lines: 6, skipped: 0 });
    assert.deepEqual(seen, providers);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test("M4.4: a named tool_choice reaches the Responses API in its flat shape", () => {
  const fromChat = chatToResponsesRequest({
    model: "gpt-5.5",
    messages: [{ role: "user", content: "hi" }],
    tools: [{ type: "function", function: { name: "read", parameters: {} } }],
    tool_choice: { type: "function", function: { name: "read" } },
  });
  assert.deepEqual(fromChat.tool_choice, { type: "function", name: "read" });
  // Already flat or a string: passed through.
  assert.equal(chatToResponsesRequest({ messages: [], tool_choice: "required" }).tool_choice, "required");
  const fromAnthropic = anthropicToResponsesRequest({
    model: "gpt-5.5",
    messages: [{ role: "user", content: "hi" }],
    tool_choice: { type: "tool", name: "read" },
  });
  assert.deepEqual(fromAnthropic.tool_choice, { type: "function", name: "read" });
});

test("M4.3: Responses instructions keep the json_object hint and developer items", () => {
  const out = responsesToAnthropic({
    model: "claude-sonnet-4-6",
    instructions: "Be brief.",
    text: { format: { type: "json_object" } },
    input: [
      { role: "developer", content: "Answer in French." },
      { role: "user", content: "hi" },
    ],
  });
  const system = out.system.map((p: any) => p.text);
  assert.equal(system[0], "Be brief.");
  assert.ok(system.some((t: string) => t.includes("valid JSON")), "json_object hint kept");
  assert.ok(system.includes("Answer in French."), "developer item kept");
  assert.deepEqual(out.messages.map((m: any) => m.role), ["user"]);
});

test("M4.1: input_image with image_url as a plain string is kept", () => {
  const out = responsesToAnthropic({
    model: "claude-sonnet-4-6",
    input: [
      {
        role: "user",
        content: [
          { type: "input_text", text: "what is it?" },
          { type: "input_image", image_url: "data:image/png;base64,AAA" },
        ],
      },
    ],
  });
  assert.deepEqual(out.messages[0].content.map((b: any) => b.type), ["text", "image"]);
});

test("B1.3: an invalid CIDR prefix is skipped instead of stopping the daemon", () => {
  const origError = console.error;
  console.error = () => {};
  try {
    const allow = buildIpAllowList(["192.168.1.0/33", "10.0.0.0/abc", "172.16.0.0/", "192.168.1.0/24"])!;
    assert.equal(allow("192.168.1.50", ""), true);
    assert.equal(allow("10.0.0.1", ""), false);
  } finally {
    console.error = origError;
  }
});

test("B1.2: an empty or comments-only config file loads the defaults", () => {
  const dir = tmp();
  try {
    for (const content of ["", "# only a comment\n"]) {
      const file = path.join(dir, "config.yaml");
      fs.writeFileSync(file, content);
      const origLog = console.log;
      console.log = () => {};
      try {
        const cfg = loadConfig(file);
        assert.equal(cfg["body-limit"], "200mb");
      } finally {
        console.log = origLog;
      }
    }
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test("M1.2: an API key passed as ?key= is masked in logged URLs", () => {
  assert.equal(
    logUrl("/v1beta/models/x:generateContent?alt=sse&key=sk-secret&b=1"),
    "/v1beta/models/x:generateContent?alt=sse&key=***&b=1",
  );
  assert.equal(logUrl("/v1beta/models?KEY=abc"), "/v1beta/models?KEY=***");
  assert.equal(logUrl("/v1/models"), "/v1/models");
});
