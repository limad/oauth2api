import { v4 as uuidv4 } from "uuid";
import { UsageData } from "../accounts/manager";

function compactUuid(): string {
  return uuidv4().replace(/-/g, "");
}

// Anthropic reports uncached input_tokens plus separate cache_read / cache_creation
// counters; OpenAI's prompt_tokens / input_tokens is the whole prompt, cached part
// included (cached_tokens is a subset of it). Fold the cache counters back in so
// clients see the real prompt size instead of only its uncached tail.
function anthropicPromptTokens(
  inputTokens: number,
  cacheReadTokens: number,
  cacheCreationTokens: number,
): number {
  return inputTokens + cacheReadTokens + cacheCreationTokens;
}

function formatChatUsage(
  inputTokens: number,
  outputTokens: number,
  cachedTokens: number,
  cacheCreationTokens = 0,
): any {
  const promptTokens = anthropicPromptTokens(
    inputTokens,
    cachedTokens,
    cacheCreationTokens,
  );
  return {
    prompt_tokens: promptTokens,
    completion_tokens: outputTokens,
    total_tokens: promptTokens + outputTokens,
    prompt_tokens_details: { cached_tokens: cachedTokens },
    completion_tokens_details: { reasoning_tokens: 0 },
  };
}

function formatResponsesUsage(
  inputTokens: number,
  outputTokens: number,
  cachedTokens: number,
  cacheCreationTokens = 0,
): any {
  const promptTokens = anthropicPromptTokens(
    inputTokens,
    cachedTokens,
    cacheCreationTokens,
  );
  return {
    input_tokens: promptTokens,
    output_tokens: outputTokens,
    total_tokens: promptTokens + outputTokens,
    input_tokens_details: { cached_tokens: cachedTokens },
    output_tokens_details: { reasoning_tokens: 0 },
  };
}

// ── Model alias resolution ──

const MODEL_ALIASES: Record<string, string> = {
  opus: "claude-opus-5-5",
  sonnet: "claude-sonnet-5-5",
  haiku: "claude-haiku-5-5",
  fable: "claude-fable-5-1",
  mythos: "claude-mythos-preview",
  "claude-haiku-5-5": "claude-haiku-5-5",
  "claude-sonnet-5-5": "claude-sonnet-5-5",
  "claude-opus-5-5": "claude-opus-5-5",
  "claude-fable-5-2": "claude-fable-5-2",
  "claude-fable-5-1": "claude-fable-5-1",
  "claude-opus-5": "claude-opus-5",
  "claude-sonnet-5": "claude-sonnet-5",
  "claude-fable-5": "claude-fable-5",
  "claude-mythos-preview": "claude-mythos-preview",
  "anthropic.claude-mythos-preview": "claude-mythos-preview",
  "bedrock/anthropic.claude-mythos-preview": "claude-mythos-preview",
  "claude-opus-4-7": "claude-opus-4-7",
  "claude-opus-4-8": "claude-opus-4-8",
  "claude-opus-4-6": "claude-opus-4-6",
  "claude-sonnet-4-6": "claude-sonnet-4-6",
  "claude-haiku-4-5": "claude-haiku-4-5-20251001",
};

/** Explicit routing prefixes: `at/<id>` forces Anthropic, `ag/<id>` forces Antigravity (Code Assist). */
export const ANTHROPIC_PREFIX = "at/";
export const ANTIGRAVITY_PREFIX = "ag/";

export function resolveModel(model: string): string {
  if (model.startsWith(ANTHROPIC_PREFIX)) model = model.slice(ANTHROPIC_PREFIX.length);
  return MODEL_ALIASES[model] ?? model;
}

// ── Shared: reasoning effort → Anthropic thinking ──

const EFFORT_TO_BUDGET: Record<string, number> = {
  none: 0,
  minimal: 512,
  low: 1024,
  medium: 8192,
  high: 24576,
  xhigh: 32768,
};

/**
 * Claude 5.x ids only take adaptive thinking (`thinking.type: "adaptive"` plus
 * `output_config.effort`): the Claude API answers 400 "thinking.type.enabled is
 * not supported" on claude-haiku-5-5. Antigravity ids (`ag/claude-*`) keep the
 * budget shape, which the Gemini translator maps to a thinkingBudget.
 */
const ADAPTIVE_THINKING_RE = /^claude-(opus|sonnet|haiku|fable)-5(-|$)/;
/** Always-thinking models: they refuse `thinking.type: "disabled"`. */
const THINKING_ALWAYS_ON_RE = /^claude-(opus-5-5|fable-5)(-|$)/;
/**
 * Models whose "off" switch is `between_tools` (no thinking before answering,
 * short updates between tool calls): `disabled` is refused with a 400 telling
 * to send it instead (claude-sonnet-5-5, checked 2026-11-15).
 */
const THINKING_OFF_BETWEEN_TOOLS_RE = /^claude-sonnet-5-5(-|$)/;

/** Claude ids, direct or behind a provider prefix (`ag/claude-*`). */
const CLAUDE_MODEL_RE = /(^|\/)claude-/;
/** Smallest `budget_tokens` Claude accepts. */
const CLAUDE_MIN_THINKING_BUDGET = 1024;

/** Anthropic `output_config.effort` levels (no "minimal"). */
const ADAPTIVE_EFFORTS = new Set(["low", "medium", "high", "xhigh", "max"]);

export function usesAdaptiveThinking(model: string): boolean {
  return ADAPTIVE_THINKING_RE.test(model);
}

function applyAdaptiveThinking(
  anthropicBody: any,
  effort: string,
  summary?: string,
): void {
  const alwaysOn = THINKING_ALWAYS_ON_RE.test(anthropicBody.model);
  if (effort === "none" && !alwaysOn) {
    anthropicBody.thinking = {
      type: THINKING_OFF_BETWEEN_TOOLS_RE.test(anthropicBody.model)
        ? "between_tools"
        : "disabled",
    };
    return;
  }
  const level =
    effort === "none" || effort === "minimal"
      ? "low"
      : ADAPTIVE_EFFORTS.has(effort)
        ? effort
        : "medium";
  const display = summary && summary !== "auto" ? "summarized" : undefined;
  // Always-on models take the effort alone; they still get the switch when it
  // carries a display, which defaults to "omitted" otherwise.
  if (!alwaysOn) {
    anthropicBody.thinking = { type: "adaptive", ...(display ? { display } : {}) };
  } else if (display && effort !== "none") {
    anthropicBody.thinking = { type: "adaptive", display };
  }
  anthropicBody.output_config = { ...anthropicBody.output_config, effort: level };
}

function applyThinking(
  anthropicBody: any,
  effort: string,
  summary?: string,
): void {
  if (usesAdaptiveThinking(anthropicBody.model)) {
    applyAdaptiveThinking(anthropicBody, effort, summary);
    return;
  }
  if (effort === "none") {
    anthropicBody.thinking = { type: "disabled" };
    return;
  }
  let budget = EFFORT_TO_BUDGET[effort];
  // Claude refuses budget_tokens below 1024 (400), direct or via Antigravity:
  // "minimal" gets the smallest budget Claude accepts (CLIProxyAPI 75d03aea).
  if (budget && CLAUDE_MODEL_RE.test(anthropicBody.model || "")) {
    budget = Math.max(budget, CLAUDE_MIN_THINKING_BUDGET);
  }
  if (budget) {
    anthropicBody.thinking = { type: "enabled", budget_tokens: budget };
    if (anthropicBody.max_tokens <= budget) {
      anthropicBody.max_tokens = budget + 4096;
    }
  } else {
    anthropicBody.thinking = { type: "enabled", budget_tokens: 8192 };
  }
  if (summary && summary !== "auto") {
    anthropicBody.thinking.display = "summarized";
  }
}

function disableThinkingIfToolChoiceForced(anthropicBody: any): void {
  const tcType = anthropicBody.tool_choice?.type;
  if (tcType === "any" || tcType === "tool") {
    delete anthropicBody.thinking;
  }
}

// ── Shared: image conversion ──

function convertImage(url: string): any {
  if (url.startsWith("data:")) {
    const match = url.match(/^data:([^;]+);base64,(.+)$/);
    if (match) {
      return {
        type: "image",
        source: { type: "base64", media_type: match[1], data: match[2] },
      };
    }
  }
  return { type: "image", source: { type: "url", url } };
}

// ── Shared: tool_choice conversion ──

// Chat `{type:"function", function:{name}}`, the flat Responses
// `{type:"function", name}`, and `allowed_tools` (Chat nests mode/tools under
// `allowed_tools`, Responses keeps them flat) are mapped; any other shape is
// dropped instead of being relayed, since Anthropic answers 400 on an unknown
// tool_choice (CLIProxyAPI 7075ec9e, 9cc3ad8f). The tool list itself is kept
// whole so the cached prompt prefix does not change.
function convertToolChoice(tc: any): any {
  if (tc === "auto" || tc?.type === "auto") return { type: "auto" };
  if (tc === "required" || tc?.type === "required") return { type: "any" };
  if (tc === "none" || tc?.type === "none") return { type: "none" };
  if (tc?.type === "function" || tc?.type === "custom") {
    const name = tc.function?.name || tc.custom?.name || tc.name;
    return typeof name === "string" && name ? { type: "tool", name } : undefined;
  }
  if (tc?.type === "allowed_tools") {
    const mode = tc.allowed_tools?.mode ?? tc.mode;
    if (mode === "required") return { type: "any" };
    if (mode === "none") return { type: "none" };
    return { type: "auto" };
  }
  return undefined;
}

// Tool call arguments must reach Claude (`input`) and Gemini
// (`functionCall.args`) as a JSON object: both answer 400 on an array or a
// scalar. Empty, `null` or broken JSON becomes `{}` (as before); valid JSON
// that is not an object (array, scalar) is kept as text under `params`
// (CLIProxyAPI c975104f, f7137853).
export function toolArgsObject(args: unknown): Record<string, any> {
  if (args && typeof args === "object" && !Array.isArray(args)) return args as any;
  if (args === undefined || args === null) return {};
  const text = typeof args === "string" ? args : JSON.stringify(args);
  const trimmed = text.trim();
  if (!trimmed || trimmed === "null") return {};
  let parsed: unknown;
  try {
    parsed = JSON.parse(trimmed);
  } catch {
    return {};
  }
  if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) return parsed as any;
  return { params: text };
}

function parseToolArguments(args: unknown): any {
  return toolArgsObject(args);
}

// ══════════════════════════════════════════════════════════════════
// OpenAI Chat Completions ↔ Anthropic Messages
// ══════════════════════════════════════════════════════════════════

// ── OpenAI image_url → Anthropic image ──

function convertContentParts(parts: any[]): any[] {
  return parts.map((part: any) => {
    if (part.type === "image_url" && part.image_url?.url) {
      return convertImage(part.image_url.url);
    }
    return part;
  });
}

// A tool message may carry an OpenAI content array (text + image_url parts).
// Anthropic tool_result accepts text and image blocks, so convert instead of
// stringifying (which dropped the images). Strings pass through; nothing
// convertible falls back to the old JSON string.
function convertToolResultContent(content: any): any {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return JSON.stringify(content);
  const blocks: any[] = [];
  for (const part of content) {
    if (part?.type === "text" && part.text) {
      blocks.push({
        type: "text",
        text: part.text,
        ...(part.cache_control ? { cache_control: part.cache_control } : {}),
      });
    } else if (part?.type === "image_url" && part.image_url?.url) {
      blocks.push(convertImage(part.image_url.url));
    } else if (part?.type === "image" && part.source) {
      blocks.push({ type: "image", source: part.source });
    }
  }
  return blocks.length > 0 ? blocks : JSON.stringify(content);
}

// ── OpenAI tools → Anthropic tools ──

function convertChatTools(tools: any[]): any[] {
  return tools.map((t: any) => {
    if (t.type === "function" && t.function) {
      return {
        name: t.function.name,
        description: t.function.description || "",
        input_schema: t.function.parameters || {
          type: "object",
          properties: {},
        },
      };
    }
    return t;
  });
}

// ── OpenAI chat completion request → Anthropic messages request ──

export function openaiToAnthropic(body: any): any {
  const anthropicBody: any = {
    model: resolveModel(body.model || "claude-sonnet-4-6"),
    max_tokens: body.max_completion_tokens || body.max_tokens || 8192,
    stream: !!body.stream,
  };

  if (body.temperature !== undefined)
    anthropicBody.temperature = body.temperature;
  if (body.top_p !== undefined) anthropicBody.top_p = body.top_p;
  if (body.stop)
    anthropicBody.stop_sequences = Array.isArray(body.stop)
      ? body.stop
      : [body.stop];

  // Thinking / reasoning
  if (body.reasoning_effort) {
    applyThinking(anthropicBody, body.reasoning_effort);
  }

  const messages: any[] = [];
  const systemParts: any[] = [];

  // response_format → output_config or system hint. Anthropic's format takes
  // type + schema only: a `name` is refused (400 "Extra inputs are not permitted").
  if (body.response_format) {
    const fmt = body.response_format;
    if (fmt.type === "json_schema" && fmt.json_schema) {
      anthropicBody.output_config = {
        ...anthropicBody.output_config,
        format: {
          type: "json_schema",
          schema: fmt.json_schema.schema,
        },
      };
    } else if (fmt.type === "json_object") {
      // Anthropic has no native json_object mode; inject a system hint
      systemParts.push({
        type: "text",
        text: "Respond with valid JSON only. Do not include any text outside the JSON object.",
      });
    }
  }

  for (const msg of body.messages || []) {
    if (msg.role === "system" || msg.role === "developer") {
      // A client marking system parts with cache_control (OpenRouter-style)
      // keeps one block per part so the breakpoints survive; otherwise the
      // parts are joined into one block as before.
      if (
        Array.isArray(msg.content) &&
        msg.content.some((c: any) => c?.cache_control)
      ) {
        for (const c of msg.content) {
          if (typeof c?.text !== "string" || !c.text) continue;
          systemParts.push({
            type: "text",
            text: c.text,
            ...(c.cache_control ? { cache_control: c.cache_control } : {}),
          });
        }
        continue;
      }
      const text =
        typeof msg.content === "string"
          ? msg.content
          : msg.content?.map((c: any) => c.text).join("\n");
      systemParts.push({ type: "text", text });
    } else if (msg.role === "tool") {
      messages.push({
        role: "user",
        content: [
          {
            type: "tool_result",
            tool_use_id: msg.tool_call_id,
            content: convertToolResultContent(msg.content),
          },
        ],
      });
    } else if (msg.role === "assistant" && msg.tool_calls) {
      const content: any[] = [];
      if (msg.content) {
        const text =
          typeof msg.content === "string"
            ? msg.content
            : msg.content
                .filter((c: any) => c.type === "text")
                .map((c: any) => c.text)
                .join("");
        if (text) content.push({ type: "text", text });
      }
      for (const tc of msg.tool_calls) {
        content.push({
          type: "tool_use",
          id: tc.id,
          name: tc.function?.name || "",
          input: parseToolArguments(tc.function?.arguments),
        });
      }
      messages.push({ role: "assistant", content });
    } else {
      let content = msg.content;
      if (Array.isArray(content)) {
        content = convertContentParts(content);
      }
      messages.push({
        role: msg.role === "user" ? "user" : "assistant",
        content,
      });
    }
  }

  if (systemParts.length) anthropicBody.system = systemParts;
  // Parallel tool results arrive as one `tool` message each: Anthropic wants
  // them in the single user turn that follows the tool_use turn.
  anthropicBody.messages = mergeToolTurns(messages);

  if (body.tools) anthropicBody.tools = convertChatTools(body.tools);
  if (body.tool_choice) {
    const tc = convertToolChoice(body.tool_choice);
    if (tc) anthropicBody.tool_choice = tc;
  }

  // parallel_tool_calls
  if (body.parallel_tool_calls === false && anthropicBody.tool_choice) {
    anthropicBody.tool_choice.disable_parallel_tool_use = true;
  }

  if (anthropicBody.thinking && anthropicBody.tool_choice) {
    disableThinkingIfToolChoiceForced(anthropicBody);
  }

  return anthropicBody;
}

// ── Anthropic response → OpenAI chat completion (non-streaming) ──

function mapStopReason(reason: string): string {
  if (reason === "end_turn") return "stop";
  if (reason === "max_tokens") return "length";
  if (reason === "tool_use") return "tool_calls";
  return "stop";
}

export function anthropicToOpenai(anthropicResp: any, model: string): any {
  let textContent = "";
  const toolCalls: any[] = [];

  if (Array.isArray(anthropicResp.content)) {
    for (const block of anthropicResp.content) {
      if (block.type === "text") {
        textContent += block.text;
      } else if (block.type === "thinking" && block.thinking) {
        // thinking blocks not exposed in chat completions response
      } else if (block.type === "tool_use") {
        toolCalls.push({
          id: block.id,
          type: "function",
          function: {
            name: block.name,
            arguments: JSON.stringify(block.input || {}),
          },
        });
      }
    }
  }

  const message: any = { role: "assistant", content: textContent || null };
  if (toolCalls.length) message.tool_calls = toolCalls;

  const inputTokens = anthropicResp.usage?.input_tokens || 0;
  const outputTokens = anthropicResp.usage?.output_tokens || 0;

  return {
    id: `chatcmpl-${uuidv4()}`,
    object: "chat.completion",
    created: Math.floor(Date.now() / 1000),
    model,
    choices: [
      {
        index: 0,
        message,
        finish_reason: mapStopReason(anthropicResp.stop_reason),
      },
    ],
    system_fingerprint: null,
    usage: formatChatUsage(
      inputTokens,
      outputTokens,
      anthropicResp.usage?.cache_read_input_tokens || 0,
      anthropicResp.usage?.cache_creation_input_tokens || 0,
    ),
  };
}

// ── Streaming: Chat Completions ──

export interface StreamState {
  chatId: string;
  model: string;
  toolCalls: Map<
    number,
    { id: string; name: string; args: string; openaiIndex: number }
  >;
  nextToolIndex: number;
  includeUsage: boolean;
}

export function createStreamState(
  model: string,
  includeUsage: boolean,
): StreamState {
  return {
    chatId: `chatcmpl-${uuidv4()}`,
    model,
    toolCalls: new Map(),
    nextToolIndex: 0,
    includeUsage,
  };
}

function makeChunk(
  state: StreamState,
  delta: any,
  finishReason: string | null,
): string {
  return `data: ${JSON.stringify({
    id: state.chatId,
    object: "chat.completion.chunk",
    created: Math.floor(Date.now() / 1000),
    model: state.model,
    choices: [{ index: 0, delta, finish_reason: finishReason }],
  })}\n\n`;
}

type ChatSSEHandler = (
  data: any,
  state: StreamState,
  usage?: UsageData,
) => string[];

const chatSSEHandlers: Record<string, ChatSSEHandler> = {
  message_start: (_data, state) => [
    makeChunk(state, { role: "assistant", content: "" }, null),
  ],

  content_block_start: (data, state) => {
    const block = data.content_block;
    if (block?.type !== "tool_use") return [];
    const idx = state.nextToolIndex++;
    state.toolCalls.set(data.index, {
      id: block.id,
      name: block.name,
      args: "",
      openaiIndex: idx,
    });
    return [
      makeChunk(
        state,
        {
          tool_calls: [
            {
              index: idx,
              id: block.id,
              type: "function",
              function: { name: block.name, arguments: "" },
            },
          ],
        },
        null,
      ),
    ];
  },

  content_block_delta: (data, state) => {
    const deltaType = data.delta?.type;
    if (deltaType === "text_delta") {
      return [makeChunk(state, { content: data.delta.text }, null)];
    }
    if (deltaType === "thinking_delta") {
      return [
        makeChunk(state, { reasoning_content: data.delta.thinking }, null),
      ];
    }
    if (deltaType === "input_json_delta") {
      const tc = state.toolCalls.get(data.index);
      if (!tc) return [];
      tc.args += data.delta.partial_json;
      return [
        makeChunk(
          state,
          {
            tool_calls: [
              {
                index: tc.openaiIndex,
                function: { arguments: data.delta.partial_json },
              },
            ],
          },
          null,
        ),
      ];
    }
    return [];
  },

  // Claude streams a parameterless call as an empty input_json_delta: OpenAI
  // clients would get `arguments: ""`, which is not JSON. Send "{}" instead
  // (CLIProxyAPI dd866f6c / 28a00389 for the Gemini side).
  content_block_stop: (data, state) => {
    const tc = state.toolCalls.get(data.index);
    if (!tc || tc.args.trim()) return [];
    tc.args = "{}";
    return [
      makeChunk(
        state,
        { tool_calls: [{ index: tc.openaiIndex, function: { arguments: "{}" } }] },
        null,
      ),
    ];
  },

  message_delta: (data, state) => [
    makeChunk(state, {}, mapStopReason(data.delta?.stop_reason || "end_turn")),
  ],

  message_stop: (_data, state, usage) => {
    const chunks: string[] = [];
    if (state.includeUsage && usage) {
      chunks.push(
        `data: ${JSON.stringify({
          id: state.chatId,
          object: "chat.completion.chunk",
          created: Math.floor(Date.now() / 1000),
          model: state.model,
          choices: [],
          usage: formatChatUsage(
            usage.inputTokens,
            usage.outputTokens,
            usage.cacheReadInputTokens,
            usage.cacheCreationInputTokens,
          ),
        })}\n\n`,
      );
    }
    chunks.push("data: [DONE]\n\n");
    return chunks;
  },

  // Claude can fail mid-stream with `event: error` (e.g. overloaded_error)
  // and then close: without this the client got a cut stream with no
  // finish_reason, no error and no [DONE] (CLIProxyAPI 7075ec9e, 36c837c6).
  // Same shape as the Codex path's response.failed translation.
  error: (data) => [
    `data: ${JSON.stringify({ error: anthropicStreamError(data) })}\n\n`,
    "data: [DONE]\n\n",
  ],
};

function anthropicStreamError(data: any): { message: string; type: string } {
  const err = data?.error ?? data;
  return {
    message: String(err?.message || "Upstream stream error"),
    type: String(err?.type || "upstream_error"),
  };
}

export function anthropicSSEToChat(
  event: string,
  data: any,
  state: StreamState,
  usage?: UsageData,
): string[] {
  const handler = chatSSEHandlers[event];
  return handler ? handler(data, state, usage) : [];
}

// ══════════════════════════════════════════════════════════════════
// OpenAI Responses API ↔ Anthropic Messages
// ══════════════════════════════════════════════════════════════════

// ── Responses API content part → Anthropic content block ──

function extractText(content: any): string {
  if (typeof content === "string") return content;
  if (Array.isArray(content)) {
    return content.map((p: any) => p.text || "").join("\n");
  }
  return "";
}

function convertResponsesPart(part: any, role: string): any[] {
  if (!part || !part.type) return [];

  switch (part.type) {
    case "input_text":
    case "output_text":
    case "text":
      return [{ type: "text", text: part.text || "" }];

    case "image":
    case "input_image": {
      // Responses API: image_url is a plain string; Chat API: {url}.
      const url =
        (typeof part.image_url === "string" ? part.image_url : part.image_url?.url) ||
        part.url ||
        "";
      if (!url) return [];
      return [convertImage(url)];
    }

    case "tool_use":
    case "function_call": {
      if (role !== "assistant") return [];
      const input = toolArgsObject(part.arguments);
      return [
        {
          type: "tool_use",
          id: part.call_id || part.id,
          name: part.name,
          input,
        },
      ];
    }

    case "tool_result":
    case "function_call_output":
      return []; // handled separately in input loop

    default:
      return [];
  }
}

// ── OpenAI Responses API request → Anthropic messages request ──

/**
 * The Responses API accepts `input` as a plain string (one user message).
 * Every backend here expects the list form (Claude/Gemini translation
 * iterated the string, Codex answered "Input must be a list"), so expand it.
 */
export function normalizeResponsesInput(body: any): any {
  if (!body || typeof body.input !== "string") return body;
  return {
    ...body,
    input: [
      { role: "user", content: [{ type: "input_text", text: body.input }] },
    ],
  };
}

export function responsesToAnthropic(body: any): any {
  const model = resolveModel(body.model || "claude-sonnet-4-6");
  const anthropicBody: any = {
    model,
    max_tokens: body.max_output_tokens || 8192,
    stream: !!body.stream,
  };

  if (body.temperature !== undefined)
    anthropicBody.temperature = body.temperature;
  if (body.top_p !== undefined) anthropicBody.top_p = body.top_p;

  // reasoning.effort → Anthropic thinking
  const effort = body.reasoning?.effort;
  const summary = body.reasoning?.summary;
  if (effort && effort !== "none") {
    applyThinking(anthropicBody, effort, summary);
  }

  // text.format → output_config or system hint
  if (body.text?.format) {
    const fmt = body.text.format;
    if (fmt.type === "json_schema" && fmt.schema) {
      anthropicBody.output_config = {
        ...anthropicBody.output_config,
        format: {
          type: "json_schema",
          schema: fmt.schema,
        },
      };
    } else if (fmt.type === "json_object") {
      if (!anthropicBody.system) anthropicBody.system = [];
      anthropicBody.system.push({
        type: "text",
        text: "Respond with valid JSON only. Do not include any text outside the JSON object.",
      });
    }
  }

  // instructions → system
  // Prepended: it must not wipe the json_object hint pushed just above.
  if (body.instructions) {
    anthropicBody.system = [
      { type: "text", text: body.instructions },
      ...(anthropicBody.system || []),
    ];
  }

  // tools
  if (Array.isArray(body.tools)) {
    anthropicBody.tools = body.tools.map((t: any) => ({
      name: t.name,
      description: t.description || "",
      input_schema: t.parameters ||
        t.input_schema || { type: "object", properties: {} },
    }));
  }

  if (body.tool_choice) {
    const tc = convertToolChoice(body.tool_choice);
    if (tc) anthropicBody.tool_choice = tc;
  }

  // parallel_tool_calls
  if (body.parallel_tool_calls === false && anthropicBody.tool_choice) {
    anthropicBody.tool_choice.disable_parallel_tool_use = true;
  }

  if (anthropicBody.thinking && anthropicBody.tool_choice) {
    disableThinkingIfToolChoiceForced(anthropicBody);
  }

  // input[] → messages[]
  const messages: any[] = [];

  for (const item of body.input || []) {
    const role = item.role;

    // "developer" is the Responses API's name for system instructions (Codex CLI,
    // OpenAI SDKs); it used to be dropped silently.
    if (role === "system" || role === "developer") {
      const text = extractText(item.content);
      if (text) {
        if (!anthropicBody.system) anthropicBody.system = [];
        anthropicBody.system.push({ type: "text", text });
      }
      continue;
    }

    if (role === "user" || role === "assistant") {
      if (typeof item.content === "string") {
        messages.push({ role, content: item.content });
      } else if (Array.isArray(item.content)) {
        const content = item.content.flatMap((part: any) =>
          convertResponsesPart(part, role),
        );
        if (content.length) messages.push({ role, content });
      }
    }

    if (item.type === "function_call_output") {
      messages.push({
        role: "user",
        content: [
          {
            type: "tool_result",
            tool_use_id: item.call_id,
            content:
              typeof item.output === "string"
                ? item.output
                : JSON.stringify(item.output),
          },
        ],
      });
    }

    if (item.type === "function_call") {
      const input = toolArgsObject(item.arguments);
      messages.push({
        role: "assistant",
        content: [
          {
            type: "tool_use",
            id: item.call_id || item.id,
            name: item.name,
            input,
          },
        ],
      });
    }
  }

  anthropicBody.messages = mergeToolTurns(messages);
  return anthropicBody;
}

/**
 * Responses input lists parallel tool calls as separate `function_call` items
 * (and their outputs as separate `function_call_output` items). Chat APIs
 * (Copilot, Mistral via chat-adapter) refuse assistant, assistant, tool, tool:
 * the calls must share one assistant turn. Merges consecutive assistant turns,
 * and consecutive user turns made only of tool results (text is never merged
 * before a tool_result, which Anthropic requires first).
 */
export function mergeToolTurns(messages: any[]): any[] {
  const blocks = (m: any) =>
    typeof m.content === "string" ? [{ type: "text", text: m.content }] : m.content;
  const toolResultsOnly = (m: any) =>
    Array.isArray(m.content) && m.content.length > 0 &&
    m.content.every((b: any) => b?.type === "tool_result");
  const out: any[] = [];
  for (const m of messages) {
    const prev = out[out.length - 1];
    const merge =
      prev &&
      prev.role === m.role &&
      (m.role === "assistant" || (toolResultsOnly(prev) && toolResultsOnly(m)));
    if (merge) prev.content = [...blocks(prev), ...blocks(m)];
    else out.push({ ...m });
  }
  return out;
}

// ── Anthropic response → OpenAI Responses API (non-streaming) ──

export function anthropicToResponses(anthropicResp: any, model: string): any {
  const respId = `resp_${compactUuid()}`;
  const msgId = `msg_${compactUuid()}`;
  const createdAt = Math.floor(Date.now() / 1000);

  const contentParts: any[] = [];
  const toolCalls: any[] = [];

  for (const block of anthropicResp.content || []) {
    if (block.type === "text") {
      contentParts.push({
        type: "output_text",
        text: block.text,
        annotations: [],
      });
    } else if (block.type === "thinking" && block.thinking) {
      contentParts.push({
        type: "reasoning",
        summary: [{ type: "summary_text", text: block.thinking }],
      });
    } else if (block.type === "tool_use") {
      toolCalls.push({
        type: "function_call",
        id: `fc_${block.id}`,
        call_id: block.id,
        name: block.name,
        arguments: JSON.stringify(block.input || {}),
        status: "completed",
      });
    }
  }

  const output: any[] = [];
  if (contentParts.length) {
    output.push({
      type: "message",
      id: msgId,
      role: "assistant",
      status: "completed",
      content: contentParts,
    });
  }
  output.push(...toolCalls);

  const outputText = contentParts
    .filter((p) => p.type === "output_text")
    .map((p) => p.text)
    .join("");

  const stopReason = anthropicResp.stop_reason;
  const status = stopReason === "max_tokens" ? "incomplete" : "completed";
  const inputTokens = anthropicResp.usage?.input_tokens || 0;
  const outputTokens = anthropicResp.usage?.output_tokens || 0;

  return {
    id: respId,
    object: "response",
    created_at: createdAt,
    status,
    model,
    output,
    output_text: outputText || null,
    usage: formatResponsesUsage(
      inputTokens,
      outputTokens,
      anthropicResp.usage?.cache_read_input_tokens || 0,
      anthropicResp.usage?.cache_creation_input_tokens || 0,
    ),
  };
}

// ── Streaming: Responses API ──

export interface ResponsesStreamState {
  respId: string;
  msgId: string;
  createdAt: number;
  seq: number;
  inTextBlock: boolean;
  inThinkingBlock: boolean;
  inToolBlock: boolean;
  currentToolId: string;
  currentToolName: string;
  currentText: string;
  currentToolArgs: string;
  currentThinkingText: string;
  currentReasoningId: string;
}

export function makeResponsesState(): ResponsesStreamState {
  return {
    respId: `resp_${compactUuid()}`,
    msgId: `msg_${compactUuid()}`,
    createdAt: Math.floor(Date.now() / 1000),
    seq: 0,
    inTextBlock: false,
    inThinkingBlock: false,
    inToolBlock: false,
    currentToolId: "",
    currentToolName: "",
    currentText: "",
    currentToolArgs: "",
    currentThinkingText: "",
    currentReasoningId: "",
  };
}

function formatSSE(data: { type: string; [key: string]: any }): string {
  return `event: ${data.type}\ndata: ${JSON.stringify(data)}\n\n`;
}

type ResponsesSSEHandler = (
  data: any,
  state: ResponsesStreamState,
  model: string,
  usage: UsageData,
) => string[];

const responsesSSEHandlers: Record<string, ResponsesSSEHandler> = {
  message_start: (_data, state, model) => {
    const nextSeq = () => ++state.seq;
    const response = {
      id: state.respId,
      object: "response",
      created_at: state.createdAt,
      status: "in_progress",
      model,
      output: [],
    };
    return [
      formatSSE({
        type: "response.created",
        sequence_number: nextSeq(),
        response,
      }),
      formatSSE({
        type: "response.in_progress",
        sequence_number: nextSeq(),
        response: { ...response },
      }),
    ];
  },

  content_block_start: (data, state) => {
    const nextSeq = () => ++state.seq;
    const block = data.content_block;
    const idx = data.index;

    if (block?.type === "text") {
      state.inTextBlock = true;
      state.currentText = "";
      return [
        formatSSE({
          type: "response.output_item.added",
          sequence_number: nextSeq(),
          output_index: idx,
          item: {
            id: state.msgId,
            type: "message",
            status: "in_progress",
            role: "assistant",
            content: [],
          },
        }),
        formatSSE({
          type: "response.content_part.added",
          sequence_number: nextSeq(),
          item_id: state.msgId,
          output_index: idx,
          content_index: 0,
          part: { type: "output_text", text: "", annotations: [] },
        }),
      ];
    }

    if (block?.type === "thinking") {
      state.inThinkingBlock = true;
      state.currentThinkingText = "";
      state.currentReasoningId = `rs_${compactUuid()}`;
      return [
        formatSSE({
          type: "response.output_item.added",
          sequence_number: nextSeq(),
          output_index: idx,
          item: {
            id: state.currentReasoningId,
            type: "reasoning",
            status: "in_progress",
            summary: [],
          },
        }),
        formatSSE({
          type: "response.reasoning_summary_part.added",
          sequence_number: nextSeq(),
          item_id: state.currentReasoningId,
          output_index: idx,
          summary_index: 0,
          part: { type: "summary_text", text: "" },
        }),
      ];
    }

    if (block?.type === "tool_use") {
      state.inToolBlock = true;
      state.currentToolId = block.id;
      state.currentToolName = block.name;
      state.currentToolArgs = "";
      return [
        formatSSE({
          type: "response.output_item.added",
          sequence_number: nextSeq(),
          output_index: idx,
          item: {
            id: `fc_${block.id}`,
            type: "function_call",
            status: "in_progress",
            call_id: block.id,
            name: block.name,
            arguments: "",
          },
        }),
      ];
    }

    return [];
  },

  content_block_delta: (data, state) => {
    const nextSeq = () => ++state.seq;
    const deltaType = data.delta?.type;
    const idx = data.index;

    if (deltaType === "text_delta") {
      state.currentText += data.delta.text;
      return [
        formatSSE({
          type: "response.output_text.delta",
          sequence_number: nextSeq(),
          item_id: state.msgId,
          output_index: idx,
          content_index: 0,
          delta: data.delta.text,
        }),
      ];
    }

    if (deltaType === "thinking_delta") {
      state.currentThinkingText += data.delta.thinking;
      return [
        formatSSE({
          type: "response.reasoning_summary_text.delta",
          sequence_number: nextSeq(),
          item_id: state.currentReasoningId,
          output_index: idx,
          summary_index: 0,
          delta: data.delta.thinking,
        }),
      ];
    }

    if (deltaType === "input_json_delta") {
      state.currentToolArgs += data.delta.partial_json;
      return [
        formatSSE({
          type: "response.function_call_arguments.delta",
          sequence_number: nextSeq(),
          item_id: `fc_${state.currentToolId}`,
          output_index: idx,
          delta: data.delta.partial_json,
        }),
      ];
    }

    return [];
  },

  content_block_stop: (data, state) => {
    const nextSeq = () => ++state.seq;
    const idx = data.index;
    const out: string[] = [];

    if (state.inTextBlock) {
      out.push(
        formatSSE({
          type: "response.output_text.done",
          sequence_number: nextSeq(),
          item_id: state.msgId,
          output_index: idx,
          content_index: 0,
          text: state.currentText,
        }),
        formatSSE({
          type: "response.content_part.done",
          sequence_number: nextSeq(),
          item_id: state.msgId,
          output_index: idx,
          content_index: 0,
          part: {
            type: "output_text",
            text: state.currentText,
            annotations: [],
          },
        }),
        formatSSE({
          type: "response.output_item.done",
          sequence_number: nextSeq(),
          output_index: idx,
          item: {
            id: state.msgId,
            type: "message",
            status: "completed",
            role: "assistant",
            content: [],
          },
        }),
      );
      state.inTextBlock = false;
      state.currentText = "";
    } else if (state.inThinkingBlock) {
      out.push(
        formatSSE({
          type: "response.reasoning_summary_text.done",
          sequence_number: nextSeq(),
          item_id: state.currentReasoningId,
          output_index: idx,
          summary_index: 0,
          text: state.currentThinkingText,
        }),
        formatSSE({
          type: "response.reasoning_summary_part.done",
          sequence_number: nextSeq(),
          item_id: state.currentReasoningId,
          output_index: idx,
          summary_index: 0,
          part: { type: "summary_text", text: state.currentThinkingText },
        }),
        formatSSE({
          type: "response.output_item.done",
          sequence_number: nextSeq(),
          output_index: idx,
          item: {
            id: state.currentReasoningId,
            type: "reasoning",
            status: "completed",
            summary: [
              { type: "summary_text", text: state.currentThinkingText },
            ],
          },
        }),
      );
      state.inThinkingBlock = false;
      state.currentThinkingText = "";
    } else if (state.inToolBlock) {
      const fcId = `fc_${state.currentToolId}`;
      // Parameterless call (empty input_json_delta): arguments must be JSON.
      if (!state.currentToolArgs.trim()) {
        state.currentToolArgs = "{}";
        out.push(
          formatSSE({
            type: "response.function_call_arguments.delta",
            sequence_number: nextSeq(),
            item_id: fcId,
            output_index: idx,
            delta: "{}",
          }),
        );
      }
      out.push(
        formatSSE({
          type: "response.function_call_arguments.done",
          sequence_number: nextSeq(),
          item_id: fcId,
          output_index: idx,
          arguments: state.currentToolArgs,
        }),
        formatSSE({
          type: "response.output_item.done",
          sequence_number: nextSeq(),
          output_index: idx,
          item: {
            id: fcId,
            type: "function_call",
            status: "completed",
            call_id: state.currentToolId,
            name: state.currentToolName,
            arguments: state.currentToolArgs,
          },
        }),
      );
      state.inToolBlock = false;
      state.currentToolArgs = "";
    }

    return out;
  },

  message_stop: (_data, state, model, usage) => {
    const nextSeq = () => ++state.seq;
    return [
      formatSSE({
        type: "response.completed",
        sequence_number: nextSeq(),
        response: {
          id: state.respId,
          object: "response",
          created_at: state.createdAt,
          status: "completed",
          model,
          output: [],
          usage: formatResponsesUsage(
            usage.inputTokens,
            usage.outputTokens,
            usage.cacheReadInputTokens,
            usage.cacheCreationInputTokens,
          ),
        },
      }),
      formatSSE({ type: "response.done", sequence_number: nextSeq() }),
    ];
  },

  // Claude `event: error` mid-stream → `response.failed`, so a Responses
  // client (Codex CLI) sees the failure instead of a stream that just stops
  // (CLIProxyAPI 7075ec9e).
  error: (data, state, model) => {
    const err = anthropicStreamError(data);
    return [
      formatSSE({
        type: "response.failed",
        sequence_number: ++state.seq,
        response: {
          id: state.respId,
          object: "response",
          created_at: state.createdAt,
          status: "failed",
          model,
          output: [],
          error: { code: err.type, message: err.message },
        },
      }),
    ];
  },
};

export function anthropicSSEToResponses(
  event: string,
  data: any,
  state: ResponsesStreamState,
  model: string,
  usage: UsageData,
): string[] {
  const handler = responsesSSEHandlers[event];
  return handler ? handler(data, state, model, usage) : [];
}
