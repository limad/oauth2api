import crypto from "crypto";
import fs from "fs";
import path from "path";
import yaml from "js-yaml";
import type { AccountStrategy } from "./accounts/manager";
import type { ProviderId } from "./auth/types";
import { normalizeCombos } from "./utils/combo";

const STRATEGIES: readonly string[] = ["sticky", "fill-first"];
export const PROVIDER_IDS: readonly string[] = ["anthropic", "codex", "copilot", "cursor", "gemini", "mistral"];

/**
 * Cloaking configuration for request fingerprinting.
 * Controls how oauth2api mimics Claude Code CLI's request signature.
 */
export interface CloakingConfig {
  /** CLI version to impersonate in User-Agent and fingerprint (default: 2.1.321) */
  "cli-version"?: string;
  /** Entrypoint value for billing header (default: cli) */
  entrypoint?: string;
  /**
   * Codex (ChatGPT) provider — protocol-required headers, NOT identity faking.
   * Strings live here so upstream flag-name drift can ship as a YAML edit.
   */
  codex?: {
    "user-agent"?: string;
    originator?: string;
    "cli-version"?: string;
    /** Optional: only set if upstream begins requiring an OpenAI-Beta header. */
    "openai-beta"?: string;
  };
  /**
   * Cursor provider — reverse-engineered, unstable headers for personal local
   * experiments only. Cursor version-gates requests, so keep these overrideable.
   */
  cursor?: {
    /** Pin a client version. Leave unset: the current release is read from Cursor's update feed. */
    "client-version"?: string;
    /** Build commit paired with a pinned client-version (x-cursor-client-commit). */
    "client-commit"?: string;
    /** AgentService origin (default https://agent.api5.cursor.sh). */
    "agent-service-url"?: string;
    "client-type"?: string;
    /** Ignored since 0.9.32 (was the legacy ChatService host); kept so old configs still load. */
    "agent-base-url"?: string;
    /** Host of the model list (aiserver.v1.AiService/AvailableModels). */
    "api-base-url"?: string;
    "config-version"?: string;
    timezone?: string;
    "ghost-mode"?: string;
  };
}

export interface TimeoutConfig {
  "messages-ms": number;
  "stream-messages-ms": number;
  "count-tokens-ms": number;
}

export interface StatsConfig {
  /** Default true. Set false to disable per-request stats recording entirely. */
  enabled: boolean;
}

export interface PromptCacheConfig {
  /**
   * Default true. Claude requests whose client sets no cache_control get
   * automatic breakpoints (see src/upstream/auto-cache.ts). Set false to send
   * them as received (only the injected CLI prefix is cached).
   */
  auto: boolean;
  /** Lifetime of the automatic breakpoints: "auto" (default, see auto-cache.ts), "5m" or "1h". */
  ttl: "auto" | "5m" | "1h";
}

export type DebugMode = "off" | "errors" | "verbose";

export interface Config {
  host: string;
  port: number;
  "auth-dir": string;
  "api-keys": Set<string>;
  // Client IPs / IPv4-IPv6 CIDRs allowed to connect. Empty = no restriction.
  "allowed-ips": string[];
  // Ollama-compatible facade (/api/*, GET /). Off unless explicitly enabled.
  "ollama-facade"?: boolean;
  // Patterns (`*` wildcard, leading `!` = exclude) of models listed on /v1/models. Empty = all.
  "expose-models": string[];
  // Extra model ids (alias -> real id): listed on /v1/models next to their target and rewritten on requests.
  // Lets clients that only accept `claude-*` ids use other models (e.g. `claude-gpt-5.5: gpt-5.5`).
  "model-aliases": Record<string, string>;
  // Combos (name -> 2 to 5 models, aliases allowed): the request falls back to the next model when
  // one cannot serve it (see src/utils/combo.ts). Empty = feature off.
  "model-combos": Record<string, string[]>;
  // How accounts of one provider are picked: "sticky" (default, 20-60 min per account) or "fill-first".
  "account-strategy": AccountStrategy;
  // Per-provider override of `account-strategy`, e.g. { codex: "fill-first" }.
  "account-strategy-by-provider": Partial<Record<ProviderId, AccountStrategy>>;
  "body-limit": string;
  cloaking: CloakingConfig;
  timeouts: TimeoutConfig;
  stats: StatsConfig;
  "prompt-cache": PromptCacheConfig;
  debug: DebugMode;
}

// Raw config shape from YAML (api-keys is an array, not a Set)
interface RawConfig extends Omit<Config, "api-keys"> {
  "api-keys": string[];
  "allowed-ips": string[];
}

const DEFAULT_RAW: RawConfig = {
  host: "",
  port: 8317,
  "auth-dir": "~/.oauth2api",
  "api-keys": [],
  "allowed-ips": [],
  "expose-models": [],
  "model-aliases": {},
  "model-combos": {},
  "account-strategy": "sticky",
  "account-strategy-by-provider": {},
  "body-limit": "200mb",
  cloaking: {
    "cli-version": "2.1.321",
    entrypoint: "cli",
  },
  timeouts: {
    "messages-ms": 120000,
    "stream-messages-ms": 600000,
    "count-tokens-ms": 30000,
  },
  stats: {
    enabled: true,
  },
  "prompt-cache": {
    auto: true,
    ttl: "auto",
  },
  debug: "off",
};

function normalizeDebugMode(value: unknown): DebugMode {
  if (value === true) return "errors";
  if (value === false || value == null) return "off";
  if (value === "off" || value === "errors" || value === "verbose")
    return value;
  return "off";
}

export function isDebugLevel(
  debug: DebugMode,
  level: Exclude<DebugMode, "off">,
): boolean {
  if (debug === "verbose") return true;
  return debug === level;
}

const DEFAULT_AUTH_DIR = "~/.oauth2api";
const LEGACY_AUTH_DIR = "~/.auth2api";

export function resolveAuthDir(dir: string): string {
  const expand = (d: string) =>
    d.startsWith("~") ? path.join(process.env.HOME || "/root", d.slice(1)) : path.resolve(d);
  // The default directory was ~/.auth2api before the rename: keep using it when
  // it holds the accounts and the new one does not exist yet.
  if (dir === DEFAULT_AUTH_DIR) {
    const current = expand(DEFAULT_AUTH_DIR);
    const legacy = expand(LEGACY_AUTH_DIR);
    if (!fs.existsSync(current) && fs.existsSync(legacy)) return legacy;
    return current;
  }
  return expand(dir);
}

export function generateApiKey(): string {
  return "sk-" + crypto.randomBytes(32).toString("hex");
}

export function loadConfig(configPath?: string): Config {
  const filePath = configPath || "config.yaml";
  let raw: RawConfig;

  if (!fs.existsSync(filePath)) {
    console.log(`Config file not found at ${filePath}, using defaults`);
    raw = { ...DEFAULT_RAW };
  } else {
    const content = fs.readFileSync(filePath, "utf-8");
    // An empty or comments-only file loads as undefined/null: treat it as {}.
    const parsed = (yaml.load(content) || {}) as Partial<RawConfig>;
    raw = {
      ...DEFAULT_RAW,
      ...parsed,
      cloaking: { ...DEFAULT_RAW.cloaking, ...(parsed.cloaking || {}) },
      timeouts: { ...DEFAULT_RAW.timeouts, ...(parsed.timeouts || {}) },
      stats: { ...DEFAULT_RAW.stats, ...(parsed.stats || {}) },
      "prompt-cache": {
        ...DEFAULT_RAW["prompt-cache"],
        ...(parsed["prompt-cache"] || {}),
      },
    };
  }

  raw.debug = normalizeDebugMode(raw.debug);
  if (!["auto", "5m", "1h"].includes(String(raw["prompt-cache"]?.ttl))) {
    raw["prompt-cache"] = { ...raw["prompt-cache"], ttl: "auto" };
  }
  raw["ollama-facade"] = raw["ollama-facade"] === true;
  raw["expose-models"] = Array.isArray(raw["expose-models"])
    ? raw["expose-models"].map((e) => String(e).trim()).filter(Boolean)
    : [];
  raw["model-aliases"] =
    raw["model-aliases"] && typeof raw["model-aliases"] === "object" && !Array.isArray(raw["model-aliases"])
      ? Object.fromEntries(
          Object.entries(raw["model-aliases"] as Record<string, unknown>)
            .map(([k, v]) => [String(k).trim(), String(v).trim()])
            .filter(([k, v]) => k && v),
        )
      : {};
  raw["model-combos"] = normalizeCombos(raw["model-combos"], raw["model-aliases"]);
  if (!STRATEGIES.includes(String(raw["account-strategy"]))) {
    if (raw["account-strategy"] != null && String(raw["account-strategy"]) !== "sticky") {
      console.warn(`account-strategy "${raw["account-strategy"]}" unknown: using sticky`);
    }
    raw["account-strategy"] = "sticky";
  }
  const byProvider = raw["account-strategy-by-provider"];
  raw["account-strategy-by-provider"] =
    byProvider && typeof byProvider === "object" && !Array.isArray(byProvider)
      ? Object.fromEntries(
          Object.entries(byProvider as Record<string, unknown>)
            .map(([k, v]) => [String(k).trim(), String(v).trim()])
            .filter(([k, v]) => {
              const ok = PROVIDER_IDS.includes(k) && STRATEGIES.includes(v);
              if (!ok) console.warn(`account-strategy-by-provider: ignored entry ${k}: ${v}`);
              return ok;
            }),
        )
      : {};
  raw["allowed-ips"] = Array.isArray(raw["allowed-ips"])
    ? raw["allowed-ips"].map((e) => String(e).trim()).filter(Boolean)
    : [];

  // Auto-generate API key if none configured
  if (!raw["api-keys"] || raw["api-keys"].length === 0) {
    const key = generateApiKey();
    raw["api-keys"] = [key];
    fs.writeFileSync(filePath, yaml.dump(raw, { lineWidth: -1 }), {
      mode: 0o600,
    });
    // The key itself stays out of the logs: read it from the config file.
    console.log(`\nGenerated API key ${key.slice(0, 7)}… saved to ${filePath}\n`);
  }

  return { ...raw, "api-keys": new Set(raw["api-keys"]) };
}
