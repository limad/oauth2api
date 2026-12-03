# oauth2api

`oauth2api` is the Limad fork of [AmazingAng/auth2api](https://github.com/AmazingAng/auth2api), an OAuth-to-API proxy exposing OpenAI- and Anthropic-compatible endpoints. It is the shared runtime consumed by the Jeedom plugin [`ai_proxy`](https://github.com/limad/jeedom_ai_proxy); the plugin retains ownership of daemon lifecycle, configuration, API key, and OAuth token storage.

Keep the GitHub repository private unless public release is explicitly authorized. This is not an npm package; `package.json` sets `private: true` to prevent accidental publication to npm.

## Upstream and fork policy

- `origin` is `https://github.com/limad/oauth2api.git`.
- `upstream` is `https://github.com/AmazingAng/auth2api.git`.
- Keep the five Jeedom-required changes as reviewable commits on top of an identified upstream commit: Codex refresh handling, Gemini/Copilot providers, provider timers, the optional Ollama facade, and the allowed-IPs middleware.
- The initial fork history is based on upstream commit `a34c011f9fda1013ff3f9299160694c2ab62e4db`, followed by five separate commits for the changes above. Preserve that reviewable history; do not flatten it or apply it to a different upstream revision without first reviewing/rebasing the changes.
- Before each upstream update, review upstream changes and whether each fork commit still applies or has become redundant. Rebase the fork commits onto the chosen upstream commit, resolve conflicts explicitly, run CI, and only then create a new version tag. Do not silently drop a provider or network-security patch.
- Names inherited from upstream were renamed to `oauth2api` in 0.9.47 (`x-oauth2api-profile`, `x-oauth2api-internal`, default auth dir `~/.oauth2api`, start line `oauth2api running on`). The former `x-auth2api-profile` header and an existing `~/.auth2api` directory are still honoured.

The Codex `/codex/models` request currently receives `400 Invalid client_version format` from the upstream endpoint. This is recorded as an open fork issue and is deliberately not changed by the phase-2 repository/CI deliverables.

## Model routing and prefixes

`/v1/models` lists the models of every logged-in provider. When two backends serve the
same model name, pick the backend with an explicit prefix:

| Prefix | Backend | Example |
|---|---|---|
| `ag/` | Antigravity (Google Code Assist) | `ag/claude-sonnet-5-5-medium`, `ag/gpt-oss-120b-medium` |
| `at/` | Anthropic (native OAuth) | `at/claude-sonnet-4-6` |
| `cr/` | Cursor | `cr/<model>` |

- Gemini ids work bare (`gemini-3.8-flash-medium`) or as `ag/gemini-...`; every other
  Antigravity model (Claude, gpt-oss) is advertised and routed **only** as `ag/<id>`.
  A bare `claude-*` always goes to the native Anthropic provider.
- The Antigravity catalogue is not hardcoded: it comes from `fetchAvailableModels`, per account
  (plan-dependent), cached 10 min in memory, refreshed hourly and persisted to
  `<auth-dir>/gemini-models.json`. It is empty until the first successful fetch.
- Each Antigravity entry carries `display_name`, `context_length`, `max_completion_tokens`,
  `capabilities` (vision, pdf, audioInput, videoInput, tools, reasoning, ...) and
  `quota: {remaining_fraction, reset_time}` (quota window of that model group).

## Choosing which models are listed

`expose-models` in the config limits what `/v1/models` lists (`*` wildcard, leading `!` excludes,
empty = everything). It only hides models from the list: a request that names a hidden model is
still served. `GET /admin/models` (API key required) returns the full catalogue per provider with an
`exposed` flag per model and the active patterns, so a UI can offer the choice.

```yaml
expose-models:
  - "gemini-3.8-*"
  - "ag/claude-*"
  - "!*-low"
```

`model-aliases` (alias → real id) adds extra ids to `/v1/models` (only when the target is listed) and
rewrites them to the real id on requests; responses (JSON and SSE) carry the alias the client asked for, not the real
model name. Use it for clients that only accept `claude-*` ids:

```yaml
model-aliases:
  claude-gpt-5.5: gpt-5.5
```

A change needs a restart (or a new process) to take effect.

### Model combos

`model-combos` (name → 2 to 5 models, aliases allowed) gives one model id that falls back along a chain. The request is
served by the first member that can take it; when a member cannot, the same client request (a fresh copy of its body)
is replayed with the next member, on `/v1/chat/completions`, `/v1/responses` and `/v1/messages` (and the Gemini-native
and Ollama facades that call them). `count_tokens` uses the first member only.

```yaml
model-combos: {"free-chain": ["gpt-6-luna", "gemini-4-hydrogen-medium", "mistral-medium-latest"]}
```

- Falls back on: no account available for the member (all paused or none loaded, **no upstream call**), 429, 5xx and
  network errors after the member's own retries, 401/403, and model refusals recognised in the body (Cursor
  `*_CHANGEABLE`, Codex "not supported when using Codex with a ChatGPT account", logged as a WARNING: usually a stale
  pinned client version).
- Never falls back on request errors (400, 404, 413, 422, context too long, Gemini `empty_output`), nor once anything
  has been sent to the client (a stream that started stays on its member).
- The response carries the combo name as `model` (like an alias) and the header `x-oauth2api-served-model: <member>`;
  each fallback logs one line (`[combo] free-chain: gpt-6-luna 429 rate_limit -> gemini-4-hydrogen-medium`). The stats
  line keeps the served member as `model`, plus `combo` and `comboTried` (`{model, status, kind}` of skipped members).
- `/v1/models` lists a combo when one of its members is listed. A combo that is also an alias, contains a combo, or
  is named like a catalogue model is ignored (logged). `GET /admin/combos` shows, per member, the provider and
  whether an account could serve it now (`serving` = first such member).
- Changing provider loses the prompt cache: keep chains homogeneous (same features: images, tools) and use them as a
  fallback, not for load balancing.

### Account selection

With several accounts for one provider, `account-strategy` chooses which one serves a request:
`sticky` (default) keeps an account 20 to 60 minutes, then moves to the next one; `fill-first` always takes the first
available account (sorted by email), so the others stay untouched until it is paused. Override it per provider
(`anthropic`, `codex`, `copilot`, `cursor`, `gemini`, `mistral`):

```yaml
account-strategy: sticky
account-strategy-by-provider:
  codex: fill-first
```

A failing account is paused (backoff) and skipped. On a 429 from a provider whose limits cover the whole account
(Codex, Copilot, Cursor, Mistral), the pause lasts until the reset the upstream announces (`Retry-After`, Codex
`resets_at` / `resets_in_seconds`), at most 7 days. Claude and Gemini keep the short backoff: they also limit per model.

## Node.js requirement

Node.js `>=22` (the major version installed by Jeedom core) is required (`engines.node` in `package.json`). The executable checks the running major version before loading configuration or starting OAuth/server work and exits with an explicit error on older Node.js versions. The release workflow runs on Node.js 22 and smoke-checks the built executable with a temporary, empty auth directory.

## Development

```bash
npm ci
npm test
npm run build
```

The production bundle is assembled only after `dist/` is built, using `npm ci --omit=dev`. It contains `dist/`, production `node_modules/`, `package.json`, `config.example.yaml`, and this README. The plugin supplies its own persistent config and auth directory at runtime.

## Architecture-independent release

The bundle is `oauth2api-vX.Y.Z.tar.gz` with a matching `oauth2api-vX.Y.Z.tar.gz.sha256` asset. There is no architecture suffix: the current production dependency tree has no native `.node` module. CI rejects `.node` files, `node-gyp`, `binding.gyp`, or `prebuilds/` in production dependencies. If that check ever fails, release must stop until architecture-specific bundles and plugin selection are designed.

Create a `vX.Y.Z` Git tag matching `package.json`'s version after CI passes. The GitHub Actions workflow builds the release archive and attaches both it and its SHA-256 file to the GitHub Release. Verify a downloaded archive with:

```bash
sha256sum -c oauth2api-vX.Y.Z.tar.gz.sha256
```

The Jeedom plugin must pin `OAUTH2API_VERSION` and `OAUTH2API_SHA256` in its own source, not read either value from the downloaded bundle. Phase 3 builds the URL as `oauth2api-v${OAUTH2API_VERSION}.tar.gz`; neither the archive name nor those constants contain an architecture suffix.
