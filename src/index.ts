import crypto from "crypto";
import readline from "readline";
import { Config, loadConfig, resolveAuthDir } from "./config";
import { ProviderId } from "./auth/types";
import { generatePKCECodes } from "./auth/pkce";
import { generateClaudeState } from "./auth/oauth";
import { waitForCallback } from "./auth/callback-server";
import { importCursorTokenFromLocalStorage } from "./auth/cursor/storage";
import { runCursorBrowserLogin } from "./auth/cursor/browser-oauth";
import { runVibeBrowserLogin, mistralTokenFromKey } from "./auth/mistral/vibe-login";
import { applyAccountStrategies, buildRegistry, ProviderRegistry } from "./providers/registry";
import { createServer } from "./server";
import { notifyServerReload } from "./utils/notify-reload";
import { StatsRecorder } from "./stats/recorder";

function prompt(question: string): Promise<string> {
  const rl = readline.createInterface({
    input: process.stdin,
    output: process.stdout,
  });
  return new Promise((resolve) => {
    rl.question(question, (answer) => {
      rl.close();
      resolve(answer.trim());
    });
  });
}

function parseProviderArg(args: string[]): ProviderId {
  const flag = args.find((a) => a.startsWith("--provider="));
  if (!flag) return "anthropic";
  const value = flag.split("=", 2)[1];
  if (
    value === "anthropic" ||
    value === "codex" ||
    value === "cursor" ||
    value === "gemini" ||
    value === "mistral"
  )
    return value;
  throw new Error(
    `Unknown provider "${value}". Supported: anthropic, codex, cursor, gemini, mistral`,
  );
}

async function importCursorLogin(
  config: Config,
  registry: ProviderRegistry,
  storagePath?: string,
): Promise<void> {
  const provider = registry.get("cursor");
  const tokenData = importCursorTokenFromLocalStorage(storagePath);
  provider.manager.addAccount(tokenData);
  console.log("\nCursor local login imported.");
  console.log(`Account: ${tokenData.email}`);
  console.log(`Token expires: ${tokenData.expiresAt}`);
  console.log(
    "Note: Cursor provider support is experimental and uses non-public APIs.",
  );
  await notifyServerReload(config);
}

async function browserCursorLogin(
  config: Config,
  registry: ProviderRegistry,
): Promise<void> {
  const provider = registry.get("cursor");
  console.log("\nLogging in to cursor (browser flow).");
  const result = await runCursorBrowserLogin({
    pollTimeoutMs: 15 * 60 * 1000,
    onLoginUrl: (url) => {
      console.log("\nOpen this URL in your browser to authorize Cursor:\n");
      console.log(url);
      console.log(
        '\nAfter signing in, click "Yes, Log In" — oauth2api will pick up the token automatically.\n',
      );
    },
  });
  provider.manager.addAccount(result.token);
  console.log("Cursor browser login complete.");
  console.log(`Account: ${result.token.email}`);
  console.log(`Token expires: ${result.token.expiresAt}`);
  console.log(
    "Note: Cursor provider support is experimental and uses non-public APIs.",
  );
  await notifyServerReload(config);
}

/**
 * Mistral Vibe sign-in: the browser approval is exchanged for a long-lived
 * Mistral API key (no refresh token). Same "poll" contract as Cursor for
 * ai_proxy: "Logging in to" + "Open this URL" lines, exit code = result.
 */
async function vibeMistralLogin(
  config: Config,
  registry: ProviderRegistry,
): Promise<void> {
  const provider = registry.get("mistral");
  console.log("\nLogging in to mistral (Vibe browser sign-in).");
  const apiKey = await runVibeBrowserLogin({
    onLoginUrl: (url) => {
      console.log("Open this URL in your browser to login:\n");
      console.log(url);
      console.log("\nSign in to Mistral and approve Vibe — oauth2api picks up the key automatically.\n");
    },
  });
  const tokenData = await mistralTokenFromKey(apiKey);
  provider.manager.addAccount(tokenData);
  console.log("Mistral Vibe login complete.");
  console.log(`Account: ${tokenData.email}`);
  if (tokenData.planType) console.log(`Plan: ${tokenData.planType}`);
  await notifyServerReload(config);
}

async function doLogin(
  config: Config,
  registry: ProviderRegistry,
  providerId: ProviderId,
  manual: boolean,
): Promise<void> {
  const provider = registry.get(providerId);

  const pkce = generatePKCECodes();
  const state =
    providerId === "anthropic"
      ? generateClaudeState()
      : crypto.randomBytes(16).toString("hex");

  const authURL = provider.buildAuthUrl(state, pkce);
  console.log(`\nLogging in to ${provider.id}.`);
  console.log("Open this URL in your browser to login:\n");
  console.log(authURL);

  let code: string;
  let returnedState: string;

  if (manual) {
    console.log(
      "\nAfter login, your browser will redirect to a localhost URL that may fail to load.",
    );
    console.log(
      "Copy the FULL URL from your browser address bar and paste it here.\n",
    );
    const callbackURL = await prompt("Paste callback URL: ");

    const url = new URL(callbackURL);
    code = url.searchParams.get("code") || "";
    returnedState = url.searchParams.get("state") || "";

    if (!code) {
      console.error("Error: No authorization code found in URL");
      process.exit(1);
    }
    if (returnedState !== state) {
      console.error("Error: State mismatch — possible CSRF attack");
      process.exit(1);
    }
  } else {
    console.log("\nWaiting for OAuth callback...\n");
    const result = await waitForCallback({
      port: provider.oauth.callbackPort,
      callbackPath: provider.oauth.callbackPath,
    });
    code = result.code;
    returnedState = result.state;
  }

  console.log("Exchanging code for tokens...");
  const tokenData = await provider.exchangeCode(
    code,
    returnedState,
    state,
    pkce,
  );
  if (!tokenData.provider) tokenData.provider = provider.id;
  provider.manager.addAccount(tokenData);
  console.log(`\nLogin successful! Account: ${tokenData.email}`);
  console.log(`Token expires: ${tokenData.expiresAt}`);
  await notifyServerReload(config);
}

async function startServer(): Promise<void> {
  const configPath = process.argv
    .find((a) => a.startsWith("--config="))
    ?.split("=")[1];
  const config = loadConfig(configPath);
  const authDir = resolveAuthDir(config["auth-dir"]);

  const registry = buildRegistry(authDir);
  for (const p of registry.all()) p.manager.load();
  applyAccountStrategies(registry, config);

  const totalAccounts = registry
    .all()
    .reduce((sum, p) => sum + p.manager.accountCount, 0);
  if (totalAccounts === 0) {
    console.log(
      "No accounts found. Run with --login (and optionally --provider=codex) to add an account first.",
    );
    process.exit(1);
  }

  // Start unconditionally, even for a provider with 0 accounts at boot: an
  // account can be added later via /admin/reload (e.g. a `--login` done
  // while this process is already running), and startAutoRefresh/
  // startStatsLogger are both no-ops on an empty account map, so there is
  // no cost to having the timer already ticking when that happens. Gating
  // this on accountCount > 0 previously meant a provider that gained its
  // first account after boot never got a refresh timer at all, silently,
  // until the process was restarted — its OAuth token would then expire
  // with no automatic renewal despite a valid refresh_token on disk.
  for (const p of registry.all()) {
    p.manager.startAutoRefresh();
    p.manager.startStatsLogger();
  }

  let statsRecorder: StatsRecorder | undefined;
  if (config.stats.enabled) {
    statsRecorder = new StatsRecorder();
    statsRecorder.start(authDir);
  }

  const app = createServer(config, registry, statsRecorder);
  const host = config.host || "127.0.0.1";
  const port = config.port;

  app.listen(port, host, () => {
    console.log(`oauth2api running on http://${host}:${port}`);
    console.log(`Endpoints:`);
    console.log(`  POST /v1/chat/completions`);
    console.log(`  POST /v1/responses`);
    console.log(`  POST /v1/messages`);
    console.log(`  POST /v1/messages/count_tokens`);
    console.log(`  GET  /v1/models`);
    console.log(`  GET  /admin/accounts`);
    if (statsRecorder) console.log(`  GET  /admin/stats`);
    console.log(`  GET  /health`);
    const combos = Object.entries(config["model-combos"]);
    if (combos.length > 0) {
      console.log(
        `[combo] ${combos.length} combo(s): ${combos.map(([n, m]) => `${n} = ${m.join(" > ")}`).join("; ")}`,
      );
    }
  });

  // SIGTERM is what Jeedom's ai_proxy sends to stop the daemon: same clean shutdown
  // as SIGINT (stats flushed), it used to exit without it.
  const shutdown = () => {
    for (const p of registry.all()) {
      p.manager.stopAutoRefresh();
      p.manager.stopStatsLogger();
    }
    if (statsRecorder) {
      // Best-effort flush — exit even if close hangs so SIGINT stays responsive.
      statsRecorder.stop().finally(() => process.exit(0));
      setTimeout(() => process.exit(0), 1000).unref();
      return;
    }
    process.exit(0);
  };
  process.on("SIGINT", shutdown);
  process.on("SIGTERM", shutdown);
}

function assertSupportedNodeVersion(): void {
  const major = Number(process.versions.node.split(".", 1)[0]);
  if (!Number.isInteger(major) || major < 22) {
    throw new Error(
      `oauth2api requires Node.js >=22; current version is ${process.version}`,
    );
  }
}

async function main(): Promise<void> {
  assertSupportedNodeVersion();
  // Safety net: a stray rejected promise is logged instead of stopping the daemon
  // (Node's default since v15). Routes already go through asyncRoute.
  process.on("unhandledRejection", (reason: any) => {
    console.error(`[unhandledRejection] ${reason?.stack || reason}`);
  });
  const args = process.argv.slice(2);
  const configPath = args.find((a) => a.startsWith("--config="))?.split("=")[1];
  const config = loadConfig(configPath);
  const authDir = resolveAuthDir(config["auth-dir"]);

  if (args.includes("--login")) {
    const manual = args.includes("--manual");
    const providerId = parseProviderArg(args);
    const cursorStorage = args
      .find((a) => a.startsWith("--cursor-storage="))
      ?.split("=", 2)[1];
    const registry = buildRegistry(authDir);
    for (const p of registry.all()) p.manager.load();
    if (providerId === "cursor") {
      if (cursorStorage || args.includes("--cursor-import-local")) {
        await importCursorLogin(config, registry, cursorStorage);
      } else {
        await browserCursorLogin(config, registry);
      }
    } else if (providerId === "mistral") {
      await vibeMistralLogin(config, registry);
    } else {
      await doLogin(config, registry, providerId, manual);
    }
  } else {
    await startServer();
  }
}

main().catch((err) => {
  console.error("Fatal:", err.message);
  process.exit(1);
});
