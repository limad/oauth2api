import { Response as ExpressResponse } from "express";
import {
  UsageData,
  applyCacheCreationSplit,
  chatCompletionsUsage,
} from "../accounts/manager";

/**
 * Read an upstream Response as a stream of SSE `(event, data)` pairs.
 *
 * Why this exists: the previous hand-rolled drain loops in handlers
 * (codex chat / codex messages / cursor chat aggregation) all had the
 * same subtle bug — `reader.read()` returning `done` would `break`
 * immediately, without:
 *   1. flushing the `TextDecoder` (multi-byte chars at a chunk boundary
 *      could be silently dropped), and
 *   2. processing any line still sitting in `buf` because the upstream's
 *      final SSE event didn't end with a trailing `\n` (some servers
 *      send `event:…\ndata:{…}` with no terminator before connection
 *      close — the last `data:` line would be lost, including
 *      `response.completed`/usage payloads).
 *
 * Centralising the reader here means the four call sites (codex chat,
 * codex messages, cursor chat, codex /v1/responses non-stream
 * aggregation) cannot drift from each other and cannot reintroduce the
 * leftover-buffer bug.
 *
 * Implementation notes:
 *   - Lines are split on `\n` and trimmed of an optional trailing `\r`
 *     so `\r\n` line endings work transparently.
 *   - A blank line resets the current `event:` (per the SSE spec a
 *     dispatch boundary), even though most providers re-state the event
 *     on every record.
 *   - `data:` payloads are JSON-parsed best-effort; on parse failure
 *     the consumer still gets `data: null` so it can decide what to do
 *     with the raw line.
 *   - The final flush calls `decoder.decode()` with no args so any
 *     buffered byte fragments are surfaced before the leftover-line
 *     scan.
 */
export async function* readSseEvents(
  upstream: Response,
): AsyncGenerator<{ event: string; data: any }> {
  const reader = upstream.body?.getReader();
  if (!reader) return;
  const decoder = new TextDecoder();
  let buf = "";
  let event = "";
  let finished = false;

  while (!finished) {
    const r = await reader.read();
    if (r.done) {
      buf += decoder.decode();
      finished = true;
    } else {
      buf += decoder.decode(r.value, { stream: true });
    }
    const lines = buf.split("\n");
    // Hold the trailing partial line back unless this is the final
    // flush, in which case any leftover (un-terminated) line is
    // consumed too.
    buf = finished ? "" : (lines.pop() ?? "");
    for (const raw of lines) {
      const line = raw.endsWith("\r") ? raw.slice(0, -1) : raw;
      if (!line) {
        event = "";
        continue;
      }
      if (line.startsWith("event:")) {
        event = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        const payload = line.slice(5).trim();
        if (!payload) continue;
        let parsed: any = null;
        try {
          parsed = JSON.parse(payload);
        } catch {
          /* leave parsed as null; pass-through for callers that want raw */
        }
        yield { event, data: parsed };
      }
    }
  }
}

export type SSEEventHandler = (
  event: string,
  data: any,
  usage: UsageData,
) => string[];

export interface StreamOptions {
  onEvent?: SSEEventHandler;
}

export interface StreamResult {
  completed: boolean;
  clientDisconnected: boolean;
  usage: UsageData;
}

function applyAnthropicCounts(u: any, usage: UsageData): void {
  if (!u) return;
  const num = (v: unknown) => (typeof v === "number" && Number.isFinite(v) ? v : undefined);
  usage.inputTokens = num(u.input_tokens) ?? usage.inputTokens;
  usage.outputTokens = num(u.output_tokens) ?? usage.outputTokens;
  usage.cacheCreationInputTokens = num(u.cache_creation_input_tokens) ?? usage.cacheCreationInputTokens;
  usage.cacheReadInputTokens = num(u.cache_read_input_tokens) ?? usage.cacheReadInputTokens;
}

function extractUsageFromSSE(event: string, data: any, usage: UsageData): void {
  // Anthropic Messages stream — the cache-write split (usage.cache_creation)
  // comes with message_start; message_delta may repeat it.
  // Input counts are taken from message_start too: an upstream that omits them
  // in message_delta used to leave 0 input tokens in the stats.
  if (event === "message_start") {
    applyAnthropicCounts(data?.message?.usage, usage);
    applyCacheCreationSplit(data?.message?.usage, usage);
    return;
  }
  // Anthropic Messages stream — cumulative usage arrives on message_delta;
  // only the counts it carries replace the ones seen so far.
  if (event === "message_delta") {
    const u = data?.usage;
    if (!u) return;
    applyAnthropicCounts(u, usage);
    applyCacheCreationSplit(u, usage);
    return;
  }
  // OpenAI Responses stream — usage arrives on response.completed under
  // response.usage (matches codex-rs/codex-api/src/sse/responses.rs).
  if (event === "response.completed" || event === "response.incomplete") {
    const u = data?.response?.usage;
    if (!u) return;
    usage.inputTokens = u.input_tokens || 0;
    usage.outputTokens = u.output_tokens || 0;
    usage.cacheReadInputTokens = u.input_tokens_details?.cached_tokens || 0;
    usage.reasoningOutputTokens =
      u.output_tokens_details?.reasoning_tokens || 0;
    // Codex has no cache_creation analog; leave at default.
    return;
  }
  // OpenAI Chat Completions stream (Copilot, Mistral): unnamed events, usage
  // on the last chunk(s).
  if (!event && data?.object === "chat.completion.chunk" && data.usage) {
    Object.assign(usage, chatCompletionsUsage(data.usage));
  }
}

/**
 * Upstream events after which the answer is complete. Some upstreams keep
 * the connection open after them (Codex leaves its Responses stream open
 * past `response.completed`), and clients like opencode hang up as soon as
 * they see `[DONE]`: waiting for the upstream to close turned complete
 * answers into client disconnects without usage.
 */
const TERMINAL_EVENTS = new Set([
  "response.completed", // OpenAI Responses (Codex)
  "response.incomplete", // OpenAI Responses, partial but normal end
  "message_stop", // Anthropic Messages (Claude, and adapters emitting it)
]);

/** Anthropic Messages, OpenAI Responses or Chat Completions chunk: these end with a terminal event. */
function isFramedProtocol(event: string, data: any): boolean {
  const type = String(data?.type || event || "");
  return (
    type === "message_start" ||
    type.startsWith("response.") ||
    data?.object === "chat.completion.chunk"
  );
}

function isTerminalSSE(event: string, payload: string): boolean {
  // `[DONE]` is the Chat Completions end marker (Copilot, Mistral, Cursor).
  return payload === "[DONE]" || TERMINAL_EVENTS.has(event);
}

export async function handleStreamingResponse(
  upstream: Response,
  resp: ExpressResponse,
  options?: StreamOptions,
): Promise<StreamResult> {
  const usage: UsageData = {
    inputTokens: 0,
    outputTokens: 0,
    cacheCreationInputTokens: 0,
    cacheReadInputTokens: 0,
    reasoningOutputTokens: 0,
  };

  resp.setHeader("Content-Type", "text/event-stream");
  resp.setHeader("Cache-Control", "no-cache");
  resp.setHeader("Connection", "keep-alive");
  resp.setHeader("X-Accel-Buffering", "no");
  resp.flushHeaders();

  const reader = upstream.body?.getReader();
  if (!reader) {
    resp.end();
    return { completed: true, clientDisconnected: false, usage };
  }

  const decoder = new TextDecoder();

  let buffer = "";
  let currentEvent = "";
  // Set once the stream is recognised as a protocol that has a terminal event.
  let framed = false;
  let clientDisconnected = false;
  let completed = false;
  // Set once a terminal upstream event has been relayed: the answer is
  // complete, whatever the upstream connection does next.
  let terminal = false;

  const onClose = () => {
    clientDisconnected = true;
    reader.cancel().catch(() => {});
  };
  resp.on("close", onClose);

  try {
    // The `finished` flag lets us run the loop body one final time with
    // an empty chunk after `reader.read()` returns `done`. That final
    // iteration:
    //   1. flushes the TextDecoder (any pending multi-byte bytes), and
    //   2. consumes the leftover line in `buffer` even if the upstream
    //      closed without a trailing newline.
    // The previous `if (done) break;` shortcut silently dropped the
    // final SSE event in that case — for the `onEvent` transform path
    // (codex chat/messages stream) this meant clients never received
    // the `response.completed`-derived finish chunk / [DONE] /
    // message_stop, and account usage was never recorded. For the
    // raw pass-through path the bytes still reached the client (they
    // were written before parsing) but `extractUsageFromSSE` was
    // skipped, undercounting tokens.
    let finished = false;
    while (!clientDisconnected && !finished && !terminal) {
      const { done, value } = await reader.read();

      if (done) {
        buffer += decoder.decode();
        finished = true;
      } else {
        if (!options?.onEvent) {
          resp.write(value);
        }
        buffer += decoder.decode(value, { stream: true });
      }

      const lines = buffer.split("\n");
      // On the final flush, consume every line — including the
      // un-terminated trailing one. While streaming, hold the
      // partial line back until its terminator arrives.
      buffer = finished ? "" : (lines.pop() ?? "");

      for (const raw of lines) {
        if (clientDisconnected) break;
        const line = raw.endsWith("\r") ? raw.slice(0, -1) : raw;

        if (line === "") {
          // A blank line ends the SSE event: its name does not carry over.
          currentEvent = "";
        } else if (line.startsWith("event:")) {
          currentEvent = line.slice(6).trim();
        } else if (line.startsWith("data:")) {
          const payload = line.slice(5).trim();
          if (!payload) continue;
          let data: any;
          try {
            data = JSON.parse(payload);
          } catch {
            data = undefined; // `[DONE]` or a foreign line
          }
          if (data !== undefined && !framed) framed = isFramedProtocol(currentEvent, data);
          if (data !== undefined) {
            try {
              extractUsageFromSSE(currentEvent, data, usage);
              if (options?.onEvent) {
                const chunks = options.onEvent(currentEvent, data, usage);
                for (const c of chunks) {
                  if (!clientDisconnected) resp.write(c);
                }
              }
            } catch {
              /* ignore translation errors */
            }
          }
          if (isTerminalSSE(currentEvent, payload)) {
            // Everything up to this event has been written (raw bytes in
            // pass-through mode, translated chunks otherwise): stop here.
            terminal = true;
            break;
          }
        }
      }
    }
    // Anthropic, Responses and Chat streams always end with a terminal event:
    // an EOF before it is a cut answer, not a success. Other formats have no
    // such marker, so a clean EOF still counts as complete.
    completed = terminal || (!clientDisconnected && !framed);
  } catch (err) {
    if (!clientDisconnected) console.error("Stream error:", err);
  } finally {
    resp.off("close", onClose);
    // Surface stream-extracted usage to the per-request stats slot (set
    // by server.ts requireApiKey middleware) before ending the response,
    // so the stats "finish" handler sees it. Skipped on disconnect so a
    // half-streamed reply doesn't get attributed.
    if (completed) {
      const ctx = (resp.locals as any)?.stats;
      if (ctx) ctx.usage = usage;
    }
    if (!clientDisconnected) {
      resp.end();
    }
    if (terminal) {
      // Do not wait for an upstream that keeps its stream open.
      reader.cancel().catch(() => {});
    }
  }

  return { completed, clientDisconnected, usage };
}
