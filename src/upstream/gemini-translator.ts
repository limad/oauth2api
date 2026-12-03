/**
 * Anthropic Messages ↔ Gemini Code Assist (`cloudcode-pa.googleapis.com`
 * `v1internal`) translation.
 *
 * This is NOT the public `generativelanguage.googleapis.com` wire format —
 * request/response shapes here were taken from google-gemini/gemini-cli's
 * `packages/core/src/code_assist/converter.ts`, which wraps the ordinary
 * Gemini `contents`/`parts` payload inside a `{model, project, request}`
 * envelope (see gemini-api.ts). The inner `request.contents[].parts[]`
 * shape matches the public Gemini API, so the content-block translation
 * below (text/image/functionCall/functionResponse) is the same either way.
 */
import { v4 as uuidv4 } from "uuid";

function compactUuid(): string {
  return uuidv4().replace(/-/g, "");
}

// The Code Assist v1internal backend does NOT accept the public Gemini API
// model names (e.g. "gemini-3.1-pro") — it 404s ("Requested entity was not
// found") because its real model ids embed the thinking tier directly
// (e.g. "gemini-3.1-pro-high"/"-low"). Verified against
// Draculabo/AntigravityManager's ModelMapping.ts (CLAUDE_TO_GEMINI +
// GEMINI_MODEL_ALIASES), which Antigravity's own model picker corroborates
// (its "Gemini 3.1 Pro / Low" entry is displayed for the real id
// "gemini-3.1-pro-low"). Real backend ids not listed here (already-correct
// ids, or ones Google adds later) pass through unchanged.
const GEMINI_MODEL_ALIASES: Record<string, string> = {
  "gemini-3.1-pro": "gemini-pro-agent",
  "gemini-3.1-pro-preview": "gemini-pro-agent",
  "gemini-3.0-pro": "gemini-pro-agent",
  "gemini-3-pro": "gemini-3-pro-preview",
  "gemini-3-pro-high": "gemini-pro-agent",
  "gemini-2.5-pro": "gemini-pro-agent",
  "gemini-2.5-flash": "gemini-3-flash",
  "gemini-2.5-flash-lite": "gemini-3-flash",
  "gemini-2.0-flash": "gemini-3-flash",
  "gemini-2.0-flash-online": "gemini-3-flash",
  "gemini-3-flash-preview": "gemini-3-flash",
  "gemini-4-argon": "gemini-4-argon-medium",
  "gemini-4-argon-preview": "gemini-4-argon-medium",
  // Public names 404 on the backend, which only lists -low/-medium/-high(/-xhigh)
  // (fetchAvailableModels, 2026-11-15); medium is Antigravity's default tier.
  "gemini-4-hydrogen": "gemini-4-hydrogen-medium",
  // Same for neon and carbon (backend enums -low/-medium/-high, CLIProxyAPI
  // 99bc0001 catalogue): their public names answered 404.
  "gemini-4-neon": "gemini-4-neon-medium",
  "gemini-4-carbon": "gemini-4-carbon-medium",
  "gemini-3.8-flash": "gemini-3.8-flash-medium",
  "gemini-3-pro-image-preview": "gemini-3-pro-image",
  "gemini-3-flash-image": "gemini-3.1-flash-image",
  "gemini-3.1-flash-image-preview": "gemini-3.1-flash-image",
};

export function resolveGeminiModel(model: string): string {
  return GEMINI_MODEL_ALIASES[model] ?? model;
}

// Gemini 3.x rejects a functionCall part with no thought_signature when
// thinking is enabled (HTTP 400: "Function call is missing a
// thought_signature..."). The real signature Gemini issued alongside the
// original functionCall is captured and threaded back on tool_use blocks
// (see `signature` field below) for the common case where the client
// round-trips it verbatim. When it's missing — client stripped the unknown
// field, or the tool_use never came from Gemini — this sentinel from
// Draculabo/AntigravityManager (2k+ stars, dedicated
// thought-signature-compatibility test suite) satisfies the validator
// without one: ClaudeRequestMapper.ts, PLACEHOLDER_SIGNATURE.
const PLACEHOLDER_THOUGHT_SIGNATURE = "skip_thought_signature_validator";

// ── Shared: reasoning effort (Anthropic thinking) → Gemini thinkingConfig ──

// Claude adaptive thinking effort → Gemini thinkingBudget (same scale as the
// chat translator's reasoning_effort budgets). No effort = Claude's default, high.
const ADAPTIVE_EFFORT_TO_BUDGET: Record<string, number> = {
  minimal: 512,
  low: 1024,
  medium: 8192,
  high: 24576,
  xhigh: 32768,
  max: 32768,
};

function applyThinkingConfig(generationConfig: any, thinking: any, effort?: unknown): void {
  if (!thinking) return;
  if (thinking.type === "disabled") {
    generationConfig.thinkingConfig = { thinkingBudget: 0 };
    return;
  }
  if (thinking.type === "enabled") {
    generationConfig.thinkingConfig = {
      thinkingBudget: thinking.budget_tokens || 8192,
      includeThoughts: true,
    };
    return;
  }
  // Claude 5.x clients (Claude Code on an alias such as haiku → Gemini) send
  // `thinking: {type: "adaptive"}` + `output_config.effort`; it used to be
  // ignored, leaving Gemini's default thinking and no thoughts returned
  // (CLIProxyAPI gemini_claude_request.go). The budget stays under half of
  // maxOutputTokens, which Gemini thinking tokens count against; below 512 the
  // request keeps Gemini's default, as before.
  if (thinking.type === "adaptive" || thinking.type === "auto") {
    const key = typeof effort === "string" ? effort.trim().toLowerCase() : "";
    let budget = ADAPTIVE_EFFORT_TO_BUDGET[key] ?? ADAPTIVE_EFFORT_TO_BUDGET.high;
    const max = generationConfig.maxOutputTokens;
    if (typeof max === "number" && max > 0) {
      const cap = Math.floor(max / 2);
      if (cap < 512) return;
      budget = Math.min(budget, cap);
    }
    generationConfig.thinkingConfig = {
      thinkingBudget: budget,
      includeThoughts: thinking.display !== "omitted",
    };
  }
}

// ── Anthropic tool_choice → Gemini toolConfig ──

function convertToolConfig(toolChoice: any): any {
  if (!toolChoice) return undefined;
  if (toolChoice.type === "auto") {
    return { functionCallingConfig: { mode: "AUTO" } };
  }
  if (toolChoice.type === "any") {
    return { functionCallingConfig: { mode: "ANY" } };
  }
  if (toolChoice.type === "none") {
    return { functionCallingConfig: { mode: "NONE" } };
  }
  if (toolChoice.type === "tool" && toolChoice.name) {
    return {
      functionCallingConfig: {
        mode: "ANY",
        allowedFunctionNames: [toolChoice.name],
      },
    };
  }
  return undefined;
}

// ── Anthropic tools[] → Gemini tools[] ──

function convertTools(tools: any[]): any[] {
  return [
    {
      functionDeclarations: tools.map((t: any) => ({
        name: t.name,
        description: t.description || "",
        parameters: sanitizeSchema(
          t.input_schema || { type: "object", properties: {} },
        ),
      })),
    },
  ];
}

// Gemini's function-declaration schema is a strict subset of JSON Schema —
// it rejects unknown keywords like `additionalProperties`/`$schema` that
// Anthropic tool schemas (and most JSON Schema generators) routinely
// include. Strip them recursively rather than let the upstream 400.
const UNSUPPORTED_SCHEMA_KEYS = new Set([
  "additionalProperties",
  "$schema",
  "unevaluatedProperties",
  "const",
  "propertyNames",
  "patternProperties",
  "exclusiveMinimum",
  "exclusiveMaximum",
  // Annotations some tool generators emit (zod `~optional`, OpenAPI, VS Code):
  // no meaning for the model, rejected as "Unknown name" (9router cdcd09cc, #4283).
  "optional",
  "~optional",
  "deprecated",
  "readOnly",
  "writeOnly",
  "errorMessage",
  "markdownDescription",
]);

/** Vendor extensions (`x-*`) are annotations too. */
function isUnsupportedSchemaKey(key: string): boolean {
  return UNSUPPORTED_SCHEMA_KEYS.has(key) || key.startsWith("x-");
}

function sanitizeSchema(schema: any): any {
  if (Array.isArray(schema)) return schema.map(sanitizeSchema);
  if (!schema || typeof schema !== "object") return schema;
  const out: any = {};
  for (const [key, value] of Object.entries(schema)) {
    if (isUnsupportedSchemaKey(key)) continue;
    // `properties` maps property names to schemas: the names themselves are
    // free text (a property may be called "const"), only the values are schemas.
    if (key === "properties" && value && typeof value === "object" && !Array.isArray(value)) {
      out.properties = Object.fromEntries(
        Object.entries(value).map(([name, sub]) => [name, sanitizeSchema(sub)]),
      );
      continue;
    }
    out[key] = sanitizeSchema(value);
  }
  if (Array.isArray(out.type)) normalizeTypeArray(out);
  repairForGemini(out);
  return out;
}

// Shapes Gemini refuses with a 400 although JSON Schema allows them (seen with
// MCP and agent tool schemas): an array without `items`, `items` on a
// non-array, `properties`/`required` on a non-object, `required` naming a
// property that does not exist, tuple `items` (a list). Only schema nodes are
// touched: a property *named* "items" or "properties" is never affected,
// since `properties` maps are walked separately.
function repairForGemini(out: any): void {
  stripEmptyEnumValues(out);
  const type = typeof out.type === "string" ? out.type.toLowerCase() : undefined;
  if (Array.isArray(out.items)) out.items = out.items[0] ?? { type: "string" };
  else if (out.items === true) out.items = {};
  if (type === "array" && (out.items === undefined || out.items === null)) {
    out.items = { type: "string" };
  }
  if (type && type !== "array") delete out.items;
  if (type && type !== "object") {
    delete out.properties;
    delete out.required;
  }
  if (Array.isArray(out.required)) {
    const props = out.properties && typeof out.properties === "object" ? out.properties : {};
    const kept = out.required.filter((n: any) => typeof n === "string" && n in props);
    if (kept.length) out.required = kept;
    else delete out.required;
  }
}

// Google's Schema validator refuses an empty, whitespace-only or null enum
// member with 400 "enum[N]: cannot be empty" (MCP schemas such as
// `enum: ["", "llm"]`). Those members are dropped; a dropped "" is noted in
// the description so the model still knows it may send it, a dropped null
// becomes `nullable` (CLIProxyAPI 54ed2ba2).
function stripEmptyEnumValues(out: any): void {
  if (!Array.isArray(out.enum)) return;
  let sawEmpty = false;
  let sawNull = false;
  const kept = out.enum.filter((v: any) => {
    if (v === null) {
      sawNull = true;
      return false;
    }
    if (typeof v === "string" && !v.trim()) {
      sawEmpty = true;
      return false;
    }
    return true;
  });
  if (!sawEmpty && !sawNull) return;
  if (kept.length) out.enum = kept;
  else delete out.enum;
  if (sawNull) out.nullable = true;
  if (sawEmpty) {
    const hint = kept.length ? 'Empty string "" allowed' : 'Allowed: ""';
    out.description =
      typeof out.description === "string" && out.description
        ? `${out.description} (${hint})`
        : hint;
  }
}

// Gemini's `type` is a single enum, not a list: `"type": ["string", "null"]`
// gets a 400 "Proto field is not repeating, cannot start list". "null" becomes
// `nullable: true`; several remaining types become an `anyOf`, with the
// array/object keywords moved into the branch they belong to.
function normalizeTypeArray(out: any): void {
  const all: string[] = out.type;
  const types = [...new Set(all.filter((t) => t !== "null"))];
  if (types.length < all.length) out.nullable = true;
  if (types.length === 0) {
    delete out.type;
    return;
  }
  if (types.length === 1) {
    out.type = types[0];
    return;
  }
  delete out.type;
  const branches = types.map((type) => {
    const branch: any = { type };
    if (type === "array" && out.items !== undefined) branch.items = out.items;
    if (type === "object") {
      if (out.properties !== undefined) branch.properties = out.properties;
      if (out.required !== undefined) branch.required = out.required;
    }
    return branch;
  });
  delete out.items;
  delete out.properties;
  delete out.required;
  out.anyOf = out.anyOf ? [...out.anyOf, ...branches] : branches;
}

// ── Anthropic content block → Gemini part ──

/**
 * Raised when a turn carries only content Gemini cannot receive (url images,
 * non-base64 documents, unknown block types). Forwarding it would send an
 * empty turn and the model would answer as if nothing was attached, so the
 * caller turns this into a 400 instead. Text beside the part still travels.
 */
export class UnsupportedContentError extends Error {
  constructor(public readonly partType: string) {
    super(`unsupported content part: ${partType}`);
    this.name = "UnsupportedContentError";
  }
}

function convertImageBlock(block: any): any | null {
  if (block.source?.type === "base64" && block.source.data) {
    return {
      inlineData: {
        mimeType: block.source.media_type || "image/png",
        data: block.source.data,
      },
    };
  }
  return null; // Gemini Code Assist has no url-fetch image part; drop silently.
}

function anthropicContentToParts(
  content: any,
  role: string,
  toolIdToName: Map<string, string>,
  dropped: string[] = [],
): any[] {
  if (typeof content === "string") return [{ text: content }];
  if (!Array.isArray(content)) return [];
  const parts: any[] = [];
  for (const block of content) {
    if (block?.type === "text") {
      parts.push({ text: block.text || "" });
    } else if (block?.type === "image") {
      const part = convertImageBlock(block);
      if (part) parts.push(part);
      else dropped.push(block.source?.type === "url" ? "image (url)" : "image");
    } else if (block?.type === "document") {
      // Base64 documents (PDF...) travel as inlineData like images; url and
      // text-source documents have no Gemini equivalent and are dropped.
      if (block.source?.type === "base64" && block.source.data) {
        parts.push({
          inlineData: {
            mimeType: block.source.media_type || "application/pdf",
            data: block.source.data,
          },
        });
      } else {
        dropped.push(`document (${block.source?.type || "unknown"} source)`);
      }
    } else if (block?.type === "tool_use" && role === "assistant") {
      const signature = block.signature || PLACEHOLDER_THOUGHT_SIGNATURE;
      // `id` ties the call to its response: Claude models served by
      // Antigravity refuse a call without it ("tool_use.id: Field required").
      parts.push({
        functionCall: { ...(block.id ? { id: block.id } : {}), name: block.name, args: block.input || {} },
        thoughtSignature: signature,
        thought_signature: signature,
      });
    } else if (block?.type === "tool_result") {
      const raw = block.content;
      // Images and PDFs returned by a tool travel as inlineData inside the
      // functionResponse (multimodal function response), not as base64 JSON
      // text: that cost thousands of tokens per image and the model could
      // not see it. Gemini's convention is `output` for a result, `error`
      // for a failure.
      const media: any[] = [];
      let text = "";
      if (typeof raw === "string") {
        text = raw;
      } else if (Array.isArray(raw)) {
        for (const c of raw) {
          if (c?.type === "text") text += c.text || "";
          else if ((c?.type === "image" || c?.type === "document") && c.source?.type === "base64" && c.source.data) {
            media.push({ inlineData: { mimeType: c.source.media_type || (c.type === "image" ? "image/png" : "application/pdf"), data: c.source.data } });
          } else if (c?.source?.type === "url" && c.source.url) {
            text += `[${c.type}: ${c.source.url}]`;
          } else if (c) {
            text += JSON.stringify(c);
          }
        }
      } else {
        text = JSON.stringify(raw ?? "");
      }
      const response: any = block.is_error ? { error: text } : { output: text };
      // Gemini's functionResponse.name must be the ORIGINAL FUNCTION NAME
      // (e.g. "todo_write"), not the tool_use call id — Google correlates
      // by name, not id. Verified against Draculabo/AntigravityManager's
      // ClaudeRequestMapper.ts (`toolIdToName.get(block.tool_use_id)`).
      const name = toolIdToName.get(block.tool_use_id) || block.tool_use_id;
      parts.push({
        functionResponse: {
          ...(block.tool_use_id ? { id: block.tool_use_id } : {}),
          name,
          response,
          ...(media.length ? { parts: media } : {}),
        },
      });
    } else if (
      block?.type &&
      block.type !== "thinking" &&
      block.type !== "redacted_thinking" &&
      block.type !== "tool_use"
    ) {
      dropped.push(String(block.type));
    }
    // "thinking" blocks from prior assistant turns are intentionally
    // dropped — Gemini regenerates its own thought parts and does not
    // accept replayed thoughts as input.
  }
  return parts;
}

// ── Anthropic Messages request → Gemini `request` (inner envelope) ──

export function anthropicToGeminiContents(body: any): {
  contents: any[];
  systemInstruction?: any;
  tools?: any[];
  toolConfig?: any;
  generationConfig: any;
} {
  const messages: any[] = body.messages || [];

  // tool_result blocks only carry the call id — build the id→name map from
  // every tool_use block up front so a tool_result can be translated
  // regardless of which earlier message its matching tool_use lives in.
  const toolIdToName = new Map<string, string>();
  for (const msg of messages) {
    if (!Array.isArray(msg.content)) continue;
    for (const block of msg.content) {
      if (block?.type === "tool_use" && block.id && block.name) {
        toolIdToName.set(block.id, block.name);
      }
    }
  }

  const contents: any[] = [];
  const lastIndex = messages.length - 1;
  for (const [i, msg] of messages.entries()) {
    const role = msg.role === "assistant" ? "model" : "user";
    const dropped: string[] = [];
    const parts = anthropicContentToParts(
      msg.content,
      msg.role,
      toolIdToName,
      dropped,
    );
    // A part lost in the user turn being sent would cost a call for an
    // answer about missing content (e.g. OpenAI `input_audio`), so refuse it.
    // Older turns stay tolerant so one old url image doesn't block a thread.
    const isCurrentUserTurn = i === lastIndex && msg.role === "user";
    if (dropped.length && (isCurrentUserTurn || !parts.length)) {
      throw new UnsupportedContentError(dropped[0]);
    }
    if (parts.length) contents.push({ role, parts });
  }
  mergeSameRoleTurns(contents);

  let systemInstruction: any;
  if (body.system) {
    const text =
      typeof body.system === "string"
        ? body.system
        : Array.isArray(body.system)
          ? body.system
              .map((p: any) => (typeof p === "string" ? p : p?.text || ""))
              .join("\n\n")
          : "";
    if (text) systemInstruction = { role: "user", parts: [{ text }] };
  }

  const generationConfig: any = {};
  if (body.max_tokens !== undefined)
    generationConfig.maxOutputTokens = body.max_tokens;
  if (body.temperature !== undefined)
    generationConfig.temperature = body.temperature;
  if (body.top_p !== undefined) generationConfig.topP = body.top_p;
  if (body.top_k !== undefined) generationConfig.topK = body.top_k;
  if (body.stop_sequences?.length)
    generationConfig.stopSequences = body.stop_sequences;
  applyThinkingConfig(generationConfig, body.thinking, body.output_config?.effort);
  if (typeof body.model === "string" && /(^|\/)claude-/i.test(body.model)) {
    capClaudeThinkingBudget(generationConfig);
  }

  const tools =
    Array.isArray(body.tools) && body.tools.length
      ? convertTools(body.tools)
      : undefined;
  const toolConfig = convertToolConfig(body.tool_choice);

  return { contents, systemInstruction, tools, toolConfig, generationConfig };
}

// Parallel tool calls arrive as one message per call (Responses items) and
// one per result (Chat `tool` messages), i.e. several consecutive turns of the
// same role. Gemini wants every functionResponse of a call turn in the single
// turn that follows it, in call order, and answers 400 "number of function
// response parts ... equal to the number of function call parts" otherwise.
// Consecutive same-role turns are merged, then the responses of each user turn
// are put back in the order of the previous model turn's calls, only when
// each response matches exactly one call (CLIProxyAPI 13e06420, 6d4e9057,
// de472050). Text parts keep their place.
function mergeSameRoleTurns(contents: any[]): void {
  for (let i = contents.length - 1; i > 0; i--) {
    if (contents[i].role === contents[i - 1].role) {
      contents[i - 1].parts.push(...contents[i].parts);
      contents.splice(i, 1);
    }
  }
  for (let i = 1; i < contents.length; i++) {
    if (contents[i].role !== "user" || contents[i - 1].role !== "model") continue;
    alignFunctionResponses(contents[i - 1].parts, contents[i].parts);
  }
}

function alignFunctionResponses(callParts: any[], userParts: any[]): void {
  const calls = callParts.filter((p) => p?.functionCall).map((p) => p.functionCall);
  const slots: number[] = [];
  userParts.forEach((p, i) => {
    if (p?.functionResponse) slots.push(i);
  });
  if (slots.length < 2 || calls.length !== slots.length) return;
  const used = new Set<number>();
  const order: number[] = [];
  for (const slot of slots) {
    const fr = userParts[slot].functionResponse;
    let idx = fr.id ? calls.findIndex((c, k) => !used.has(k) && c.id === fr.id) : -1;
    if (idx < 0) {
      const byName = calls
        .map((c, k) => (!used.has(k) && c.name === fr.name ? k : -1))
        .filter((k) => k >= 0);
      if (byName.length !== 1) return;
      idx = byName[0];
    }
    used.add(idx);
    order.push(idx);
  }
  const sorted = slots
    .map((slot, n) => ({ part: userParts[slot], rank: order[n] }))
    .sort((a, b) => a.rank - b.rank);
  slots.forEach((slot, n) => {
    userParts[slot] = sorted[n].part;
  });
}

// Claude reached through Antigravity refuses a thinking budget under 1024 and
// one that is not below max_tokens. A numeric budget is lowered under
// maxOutputTokens; if that leaves it under 1024 (e.g. adaptive thinking with
// max_tokens 1500 → 750), thinkingConfig is not sent at all, as upstream does
// (CLIProxyAPI b11aacdd). A budget of 0 (thinking disabled) is left as is.
const CLAUDE_MIN_THINKING_BUDGET = 1024;

function capClaudeThinkingBudget(generationConfig: any): void {
  const tc = generationConfig.thinkingConfig;
  if (!tc || typeof tc.thinkingBudget !== "number" || tc.thinkingBudget <= 0) return;
  let budget = tc.thinkingBudget;
  const max = generationConfig.maxOutputTokens;
  if (typeof max === "number" && max > 0 && budget >= max) budget = max - 1;
  if (budget < CLAUDE_MIN_THINKING_BUDGET) {
    delete generationConfig.thinkingConfig;
    return;
  }
  tc.thinkingBudget = budget;
}

// ── Abnormal end with no output (CLIProxyAPI cf07c78a) ──

// Gemini ends some failed generations with one of these reasons and no part a
// client can use: relayed as a 200, the client saw an empty answer.
const ZERO_OUTPUT_ABNORMAL_REASONS = new Set([
  "MALFORMED_FUNCTION_CALL",
  "UNEXPECTED_TOOL_CALL",
  "MALFORMED_RESPONSE",
]);

export function isZeroOutputAbnormalFinish(reason: unknown): boolean {
  return (
    typeof reason === "string" &&
    ZERO_OUTPUT_ABNORMAL_REASONS.has(reason.trim().toUpperCase())
  );
}

/** True when an Anthropic message built from Gemini carries no text and no tool call. */
export function hasNoVisibleOutput(message: any): boolean {
  return !(message?.content || []).some(
    (b: any) =>
      b?.type === "tool_use" ||
      (b?.type === "text" && typeof b.text === "string" && b.text.trim() !== ""),
  );
}

// ── Gemini finishReason → Anthropic stop_reason ──

function mapFinishReason(reason: string | undefined, sawToolUse: boolean): string {
  if (sawToolUse) return "tool_use";
  if (reason === "MAX_TOKENS") return "max_tokens";
  if (reason === "STOP" || !reason) return "end_turn";
  // SAFETY / RECITATION / OTHER / PROHIBITED_CONTENT / …
  return "end_turn";
}

function usageFromMetadata(usage: any): {
  input_tokens: number;
  output_tokens: number;
  cache_read_input_tokens: number;
} {
  // Gemini's promptTokenCount already includes the cached part, while
  // Anthropic's input_tokens is the uncached part only (callers add
  // cache_read back for OpenAI prompt_tokens). Thinking tokens are reported
  // apart from candidatesTokenCount; Anthropic counts them as output.
  const cached = usage?.cachedContentTokenCount || 0;
  return {
    input_tokens: Math.max(0, (usage?.promptTokenCount || 0) - cached),
    output_tokens:
      (usage?.candidatesTokenCount || 0) + (usage?.thoughtsTokenCount || 0),
    cache_read_input_tokens: cached,
  };
}

// ── Non-streaming: Gemini CaGenerateContentResponse → Anthropic message ──

export function geminiResponseToAnthropic(caResp: any, model: string): any {
  const response = caResp?.response ?? caResp;
  const candidate = response?.candidates?.[0];
  const content: any[] = [];
  let sawToolUse = false;

  for (const part of candidate?.content?.parts || []) {
    if (part.thought) {
      if (part.text) content.push({ type: "thinking", thinking: part.text });
    } else if (typeof part.text === "string") {
      content.push({ type: "text", text: part.text });
    } else if (part.functionCall) {
      sawToolUse = true;
      const signature = part.thoughtSignature ?? part.thought_signature;
      const block: any = {
        type: "tool_use",
        id: `call_${compactUuid()}`,
        name: part.functionCall.name,
        input: part.functionCall.args || {},
      };
      // Extra field, not native Anthropic schema — round-trips only if the
      // client preserves unknown JSON keys on replay. anthropicContentToParts
      // falls back to a placeholder sentinel when it's absent, so this is a
      // best-effort optimization, not a correctness requirement.
      if (signature) block.signature = signature;
      content.push(block);
    }
  }

  return {
    id: `msg_${compactUuid()}`,
    type: "message",
    role: "assistant",
    model,
    content,
    stop_reason: mapFinishReason(candidate?.finishReason, sawToolUse),
    stop_sequence: null,
    usage: usageFromMetadata(response?.usageMetadata),
  };
}

// ── Streaming: Gemini chunk stream → Anthropic Messages SSE ──

export interface GeminiStreamState {
  messageId: string;
  model: string;
  messageStartSent: boolean;
  textOpen: boolean;
  textIndex: number;
  thinkingOpen: boolean;
  thinkingIndex: number;
  nextBlockIndex: number;
  sawToolUse: boolean;
  finishReason?: string;
  usage: any;
}

export function makeGeminiStreamState(model: string): GeminiStreamState {
  return {
    messageId: `msg_${compactUuid()}`,
    model,
    messageStartSent: false,
    textOpen: false,
    textIndex: -1,
    thinkingOpen: false,
    thinkingIndex: -1,
    nextBlockIndex: 0,
    sawToolUse: false,
    usage: null,
  };
}

function sseEvent(event: string, payload: unknown): string {
  return `event: ${event}\ndata: ${JSON.stringify(payload)}\n\n`;
}

function ensureMessageStart(state: GeminiStreamState): string[] {
  if (state.messageStartSent) return [];
  state.messageStartSent = true;
  return [
    sseEvent("message_start", {
      type: "message_start",
      message: {
        id: state.messageId,
        type: "message",
        role: "assistant",
        content: [],
        model: state.model,
        stop_reason: null,
        stop_sequence: null,
        usage: { input_tokens: 0, output_tokens: 0 },
      },
    }),
  ];
}

function closeThinking(state: GeminiStreamState): string[] {
  if (!state.thinkingOpen) return [];
  state.thinkingOpen = false;
  return [
    sseEvent("content_block_stop", {
      type: "content_block_stop",
      index: state.thinkingIndex,
    }),
  ];
}

function closeText(state: GeminiStreamState): string[] {
  if (!state.textOpen) return [];
  state.textOpen = false;
  return [
    sseEvent("content_block_stop", {
      type: "content_block_stop",
      index: state.textIndex,
    }),
  ];
}

/**
 * Feed one decoded Gemini streamGenerateContent chunk (the parsed
 * `CaGenerateContentResponse` — same shape as the non-streaming response)
 * and get back zero or more Anthropic Messages SSE lines.
 *
 * Each chunk's `candidates[0].content.parts` carries the INCREMENTAL text
 * produced since the previous chunk (standard Gemini streaming behaviour),
 * except `functionCall` parts which always arrive whole in a single chunk.
 */
export function geminiChunkToAnthropicSSE(
  chunk: any,
  state: GeminiStreamState,
): string[] {
  const response = chunk?.response ?? chunk;
  const candidate = response?.candidates?.[0];
  const out: string[] = [];

  if (response?.usageMetadata) {
    state.usage = usageFromMetadata(response.usageMetadata);
  }
  if (candidate?.finishReason) {
    state.finishReason = candidate.finishReason;
  }

  for (const part of candidate?.content?.parts || []) {
    if (part.thought) {
      if (!part.text) continue;
      out.push(...ensureMessageStart(state));
      out.push(...closeText(state));
      if (!state.thinkingOpen) {
        state.thinkingIndex = state.nextBlockIndex++;
        state.thinkingOpen = true;
        out.push(
          sseEvent("content_block_start", {
            type: "content_block_start",
            index: state.thinkingIndex,
            content_block: { type: "thinking", thinking: "" },
          }),
        );
      }
      out.push(
        sseEvent("content_block_delta", {
          type: "content_block_delta",
          index: state.thinkingIndex,
          delta: { type: "thinking_delta", thinking: part.text },
        }),
      );
      continue;
    }

    if (typeof part.text === "string") {
      out.push(...ensureMessageStart(state));
      out.push(...closeThinking(state));
      if (!state.textOpen) {
        state.textIndex = state.nextBlockIndex++;
        state.textOpen = true;
        out.push(
          sseEvent("content_block_start", {
            type: "content_block_start",
            index: state.textIndex,
            content_block: { type: "text", text: "" },
          }),
        );
      }
      out.push(
        sseEvent("content_block_delta", {
          type: "content_block_delta",
          index: state.textIndex,
          delta: { type: "text_delta", text: part.text },
        }),
      );
      continue;
    }

    if (part.functionCall) {
      state.sawToolUse = true;
      out.push(...ensureMessageStart(state));
      out.push(...closeThinking(state));
      out.push(...closeText(state));
      const idx = state.nextBlockIndex++;
      const id = `call_${compactUuid()}`;
      const args = JSON.stringify(part.functionCall.args || {});
      const signature = part.thoughtSignature ?? part.thought_signature;
      out.push(
        sseEvent("content_block_start", {
          type: "content_block_start",
          index: idx,
          content_block: {
            type: "tool_use",
            id,
            name: part.functionCall.name,
            input: {},
            // Best-effort round-trip — see geminiResponseToAnthropic's
            // comment; anthropicContentToParts falls back to a placeholder
            // sentinel when the client doesn't preserve this field.
            ...(signature ? { signature } : {}),
          },
        }),
        sseEvent("content_block_delta", {
          type: "content_block_delta",
          index: idx,
          delta: { type: "input_json_delta", partial_json: args },
        }),
        sseEvent("content_block_stop", { type: "content_block_stop", index: idx }),
      );
    }
  }

  return out;
}

/**
 * Call once after the upstream stream ends to emit the closing events.
 *
 * NOTE: the full usage object (input/output/cache tokens) is attached to
 * `message_delta` here rather than split across `message_start`/`message_delta`
 * the way the real Anthropic API does — `streaming.ts`'s `extractUsageFromSSE`
 * (shared by every provider in this codebase) only reads usage off the
 * `message_delta` event, so this matches what downstream consumers expect.
 */
export function finishGeminiStream(state: GeminiStreamState): string[] {
  const out = ensureMessageStart(state);
  out.push(...closeThinking(state));
  out.push(...closeText(state));
  out.push(
    sseEvent("message_delta", {
      type: "message_delta",
      delta: {
        stop_reason: mapFinishReason(state.finishReason, state.sawToolUse),
        stop_sequence: null,
      },
      usage: {
        input_tokens: state.usage?.input_tokens || 0,
        output_tokens: state.usage?.output_tokens || 0,
        cache_creation_input_tokens: 0,
        cache_read_input_tokens: state.usage?.cache_read_input_tokens || 0,
      },
    }),
    sseEvent("message_stop", { type: "message_stop" }),
  );
  return out;
}
