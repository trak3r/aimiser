# A.I. Miser

A single-file Python 3 tool that finds the strongest **currently-free** coding models among the providers connected to OpenCode, researches their coding benchmark scores, and prints a ranked chart.

No third-party packages are needed (standard library only).

![A.I. Miser output](screenshot.png)

## Run

```bash
./aimiser.py
```

Useful options:

```bash
./aimiser.py --top 10        # show a longer chart (default 8)
./aimiser.py --refresh       # bypass cached docs/benchmark pages and refetch
./aimiser.py --offline       # no network: use cached snapshots only
./aimiser.py --json          # machine-readable output
./aimiser.py --verbose       # include providers, other models, scoring, sources, warnings
./aimiser.py --no-color      # disable ANSI colors
./aimiser.py --skip-quota-probes   # don't send live quota/billing probes or the OpenCode test message
./aimiser.py --include-exhausted   # rank quota-exhausted routes anyway (default: exclude them)
```

Suggested cron schedule (daily and mid-day, when free quotas may reset/exhaust):

```cron
0 7,12,18 * * * $HOME/personal/aimiser/aimiser.py --no-color >> "$HOME/aimiser.log" 2>&1
```

## What it checks

- **Connected providers/models**: live OpenCode API (`opencode api get /api/provider` and `/api/model`), with a sanitized cached snapshot fallback and SQLite credential metadata as a last resort. Secrets are never printed or cached by this tool.
- **Current free tiers**:
  - `opencode`: zero-cost active models + free-model notes from OpenCode Console docs.
  - `openrouter`: `:free` model routes (excludes paid auto/fusion/pareto routers) + live daily free-request quota via the OpenRouter key endpoint when available.
  - `google`: Gemini API free-tier models parsed from Google's pricing table, but only when the connected key is on the unpaid free tier. A billed key is detected with one paid-only model probe (`gemini-4-carbon`); billed Google routes are not recommended as free. OpenCode's title-bar cost counter uses catalog list prices, so a free-tier key can still show a dollar estimate even when Google bills $0. Quota checks cover only the AI Studio API-key pool (the route OpenCode uses); Antigravity's weekly agent quota and Vertex AI quota are separate pools, are not checked, and can be exhausted while this tool still (correctly, for its route) recommends a model.
  - `groq`: Free-plan model rows and RPM/RPD/TPM/TPD limits parsed from Groq rate-limit docs.
  - `github-copilot`: verifies the connected Copilot plan and quotas; on a Free plan maps OpenCode's `auto` model to Copilot's free auto route when advertised.
  - `mistral` / `ollama-cloud`: reported as no free API tier with a reason when docs say so.
  - Any other connected provider: generic zero-cost model detection with a warning to verify terms.
- **Live quota checks** (exhausted quotas are excluded from the chart and listed separately under "Exhausted today" with `--verbose`; `--include-exhausted` ranks them anyway). Shared provider pools — OpenCode free messages, OpenRouter daily free requests, Copilot Free chat — count as one exhausted quota even when they block several models. Google and Groq stay per-model, because those limits are model-specific:
  - `openrouter`: remaining daily free requests from the key-usage endpoint (account-wide pool).
  - `github-copilot`: `chat` quota snapshot governing the Free auto route (the `premium_interactions` pool reads 0/0 on Free plans and does not govern that route).
  - `google` / `groq`: these providers publish no remaining-quota API for a key, so each free route gets one minimal 1-token probe request (HTTP 200 = usable; only a *verified* exhausted signal — Groq's zero remaining-requests header or Google's per-day `quotaId` (including nested quota violations) or a per-day exhaustion message — excludes a route; any other 429 — and a Google 503 high-demand response — is "rate-limited/unavailable right now" and anything else inconclusive is kept as assumed-usable, with "quota unverified" shown in the chart). Groq probes also read its `x-ratelimit-*` headers for exact remaining daily requests. Google also sends one paid-only Carbon probe to see whether the connected key is billed. Use `--skip-quota-probes` to disable probing; `--offline` never probes.
  - `opencode`: one short test message through the local OpenCode client, sent to the cheapest free model (lowest catalog cost, then smallest context). Free models answer inside OpenCode; a raw hosted-inference API call can return `FreeUsageLimitError` even while the app still replies. An explicit free-limit refusal (the same "You've used today's free messages" message the app shows) marks every OpenCode free route exhausted. If the live check is skipped or inconclusive, a newer local OpenCode session error of that type is used instead.
  - Policy: err on the side of assuming a route is good — a route is excluded only when exhaustion is positively verified right now (explicit zero from a live usage endpoint, or a verified probe signal above). Stale cached snapshots, ambiguous 429s, and inconclusive probes never exclude a route.
  - Credentials are read only from OpenCode's local credential store, sent only as `Authorization`/`x-goog-api-key` headers (never in URLs), never printed, logged, cached, or included in `--json` output; provider error text is redacted before display.
- **Coding scores**: weighted composite of Artificial Analysis public benchmark data:
  - FrontierCode-AA 2.0 (fallback FrontierCode) — 40%
  - Terminal-Bench 4.1 (fallback 4.0) — 35%
  - SciCode — 15%
  - LiveCodeBench — 10%

  Scores are renormalized over available benchmark components and scaled by a coverage penalty so missing benchmarks are not treated as zero. Models missing from the public leaderboard are looked up on their Artificial Analysis model page when one exists. Proxy matches (e.g. a newer dated release using the nearest dated benchmark) are marked with `*` and explained. Truly unmatched models appear separately as unscored rather than being silently guessed.

## Caching & resilience

Cache location: `~/.cache/aimiser` (override with `AIMISER_CACHE_DIR`).
- Provider/model snapshot, pricing/rate-limit docs, and AA leaderboard: 12 hours.
- Individual AA model pages: 7 days.
- Live quota checks run on each online invocation and are never cached: OpenRouter/Copilot usage endpoints, 1-token probes for Google/Groq free routes, one OpenCode client test message, and one Google paid-tier check (see above; `--skip-quota-probes` opts out). A probe costs one tiny request against the route it checks and counts toward that route's free daily allowance.
- Network failures fall back to stale cache with warnings; partial provider failures do not stop the report.

Free-tier availability and quotas can change at any time. Treat the output as a research aid and verify with the provider before relying on a model for important work.

## License

MIT © 2026 Thomas Davis. See [LICENSE](LICENSE).
