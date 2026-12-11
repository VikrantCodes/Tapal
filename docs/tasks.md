# Tapal (टपाल): Tasks (do in order, commit after each)

## Foundation

- [x] T1 Scaffold: layout, pyproject.toml, requirements.txt, config.py, data/places.json, .gitignore, .env.example, Makefile, README stub
- [x] T2 geo.py + scripts/get_goa_geo.py + goa_fallback.json + mapview.py. Test: test_geo.py. Smoke check: render a static map of Goa with pins
- [x] T3 scrapers (inspect each site first, prefer RSS) + places.py + store.py. Tests on saved HTML fixtures. Run a real scrape
- [x] T4 llm.py + enrich.py (Pydantic, retry). Test: test_enrich.py with a fake LLM
- [x] T5 app.py: map, filters, side panel, "Scrape latest" button. Run on real data
- [x] T6 sqlqa.py + router.py + Ask box. Tests: test_guard.py, test_router.py
- [x] T7 index.py + brief.py + cli.py (keep minimal if short on time)
- [x] T8 Dockerfile, docker-compose.yml, README (mermaid diagram, map screenshot, example Q&A, scraping ethics note)
- [x] T9 Run pytest, git push, add topics: goa, web-scraping, rag, litellm, nvidia-nim, plotly, news-analytics

## Safety pass — no LLM prompt may reach the UI

- [x] T10 `llm.is_safe_summary()`: blocklist reasoning/prompt echoes, enforce length and structure
- [x] T11 `enrich._clean_summary()` applies the same rules at write time
- [x] T12 `store.repair_summaries()` retro-fixes leaked rows; wired into `tapal backfill`
- [x] T13 Gate every render path (feed card, briefing, ask) behind the validator

## Hook lines — one short line per story

- [x] T14 New `hooks.py`: `hook_line()` picks the safest source (summary → snippet → headline)
- [x] T15 Cap to 132 chars / 22 words; strip boilerplate and editorial fillers
- [x] T16 `brief.py` refactored onto `hooks.py`; CLI and dashboard share one implementation

## Immersive map

- [x] T17 Graded ocean built from scaled copies of the land polygon (shallow → abyssal)
- [x] T18 Land extrusion: nine offset slices reading as a raised plateau with a shadow
- [x] T19 Luminous coast: beach rim, wide glow, crisp shoreline
- [x] T20 Taluka fills tinted by dominant category; active filter glows amber
- [x] T21 Pin halos (three concentric glow rings) and √-scaled cores
- [x] T22 Declutter labels: talukas always, localities only when selected or busy
- [x] T23 Pulse animation: 22 Plotly frames + play control on the selected pin
- [x] T24 650 ms `cubic-in-out` axis transition on selection zoom

## UI design system

- [x] T25 One injected CSS block: palette, typography, spacing, panels, chips, badges
- [x] T26 Hero strip: live counters, stacked category-mix bar, top categories
- [x] T27 3D story cards: perspective, hover tilt, press reset, entrance animation
- [x] T28 Sidebar: XP panel, grouped filters, reset, source health
- [x] T29 Briefing tab as hook-line link cards grouped by category
- [x] T30 Pulse tab: hotspots, category mix, source health, 7-day activity, sentiment
- [x] T31 Escape all dynamic strings before HTML injection

## Backend

- [x] T32 New `insights.py`: overview, hotspots, category mix, timeline, sources, sentiment
- [x] T33 New `progress.py`: persisted XP, six levels, daily streak, seven badges
- [x] T34 Wire player events (pin, locality, article, category, briefing) into the UI
- [x] T35 CLI: `tapal insights`, `tapal progress`, `tapal brief --json`

## Docs and release

- [x] T36 Update `requirements.md` with FR14–FR22 and NFR6–NFR9
- [x] T37 Update `design.md` with the map layers, hook lines, safety, gamification, UI system
- [x] T38 Update `tasks.md` (this file)
- [x] T39 `.gitignore` hardened; stray files untracked
- [x] T40 Verify: syntax, imports, backend smoke tests, map render check

## Hardening pass — bugs found and fixed

- [x] T41 Dependency matrix: pin `pydantic<2.11` (ChromaDB 1.5 needs `pydantic.BaseSettings`), `litellm<1.64` (newer needs pydantic 2.11+). Mirror the pins in `requirements.txt` and `pyproject.toml`
- [x] T42 LiteLLM import made lazy; `llm_available()` lets the dashboard run without it
- [x] T43 ChromaDB import made lazy; the Ask tab degrades to SQL-only when it is missing
- [x] T44 Vector index self-heals: an unusable on-disk index is discarded and rebuilt from SQLite (cache-clear needed because Chroma caches clients per path)
- [x] T45 Chroma telemetry disabled and the Settings object made a module-level singleton (identical settings for every client)
- [x] T46 Fix `TypeError` when a stored locality is missing from `places.json` — such pins are skipped, not fatal
- [x] T47 Fix `StreamlitWidgetAlreadyInstantiatedError` — the filter reset is now an `on_click` callback
- [x] T48 Stop XP inflation: briefing and category events are idempotent per session
- [x] T49 `uirevision` now tracks the selection so the programmatic zoom is not overridden by Plotly
- [x] T50 Leak markers split into "anywhere" and "at start" so real news summaries are no longer rejected
- [x] T51 Migrate the removed `use_container_width` API to `width="stretch"`
- [x] T52 Replace `__import__("math")` with a proper import
- [x] T53 `.dockerignore` added: `.env` and local caches no longer enter the image
- [x] T54 `tapal demo` uses an absolute app path, checks the exit code and isolates the progress DB
- [x] T55 `tapal reset` also clears the progress DB; `tapal doctor` reports import availability and progress
- [x] T56 `.python-version` and a `Makefile` that uses one interpreter for every target
- [x] T57 Regression tests (`tests/test_regressions.py`) pinning each fixed defect
- [x] T58 Replace the stale README screenshots with captures of the current UI (`scripts/shoot_screenshots.py` drives the real app with Playwright)
- [x] T59 Fix broken image links: `docs/ui_taluka.png` and `docs/ui_village.png` were referenced but never committed; the orphan `docs/map_screenshot.png` was removed

## LM Studio integration, provider abstraction and Docker review

- [x] T60 Provider config: `MODEL_PROVIDER`, `MODEL_NAME`, `MODEL_BASE_URL`, `MODEL_API_KEY`, plus `OLLAMA_BASE_URL` / `OLLAMA_MODEL` aliases (read at call time)
- [x] T61 `providers.py`: `Provider` interface with `OpenAICompatibleProvider` (OpenAI SDK), `OllamaProvider` (native `/api/chat`), `LiteLLMProvider`; health checks and actionable errors
- [x] T62 Refactor `llm.py` onto the provider abstraction; the public API is unchanged so no business logic moved
- [x] T63 Refactor `tagger.py` onto the provider abstraction so Gemma can tag; verified the Ollama path returns the same labels as before
- [x] T64 Runtime JSON-Schema probe (`Provider.json_schema`) and the `tapal schema-check` command
- [x] T65 `tapal providers` command: health of every provider with the models it serves
- [x] T66 Curated ground truth: `data/bench_gold.csv` (49 articles) labelled by reading the text, with `scripts/build_bench_gold.py` as provenance
- [x] T67 `benchmark.py`: valid-JSON rate, accuracy, per-class and macro P/R/F1, locality accuracy, no-locality accuracy, summary factual consistency, median/p95 latency, tokens per second, server memory; results as JSON
- [x] T68 `tapal bench` command; the benchmark reports a recommendation and never switches the model
- [x] T69 Docker review: documented that nothing requires containerisation; the image holds one service, storage is a volume, the model server stays on the host
- [x] T70 `docker-compose.yml`: provider configuration via environment, `host.docker.internal` defaults, `extra_hosts`, named volume
- [x] T71 `Dockerfile`: non-root user, health check, data paths inside the volume
- [x] T72 `render.yaml`: persistent disk at `/app/.cache`, inference endpoint supplied through the environment, never localhost
- [x] T73 `docs/deployment.md`: Docker rationale, native macOS walkthrough, optional Docker mode, Render production setup
- [x] T74 `scripts/mock_openai_server.py`: an OpenAI-compatible mock used to test the LM Studio path without a server
- [x] T75 Regression tests (`tests/test_providers.py`) covering the provider layer, the gold set, the scoring and the deployment files

## LM Studio model brought up with google/gemma-4-e2b

- [x] T76 Start LM Studio's local server (`lms server start`) and confirm `google/gemma-4-e2b` is served at `http://localhost:1234/v1`
- [x] T77 Make LM Studio the default provider and `google/gemma-4-e2b` the default model (`.env`, `.env.example`, `config.py`)
- [x] T78 Fix the empty-answer failure: Gemma 4 is a hybrid reasoning model and spent its whole token budget on a "Thinking Process" block. Send `reasoning_effort=none` (configurable through `MODEL_REASONING_EFFORT`) and retry without it on servers that reject the parameter
- [x] T79 Make the memory metric provider-aware: report the model's weight footprint (LM Studio `/api/v1/models`, Ollama `/api/tags`) next to the server process RSS, which is far smaller for MLX models on Apple Silicon
- [x] T80 Report the trade-offs in the benchmark verdict instead of a single pass/fail
- [x] T81 Make the Ollama base URL precedence explicit and testable (`config._resolve_ollama_base_url`)
- [x] T82 Record the measured Gemma vs LFM results in the README and the design doc

## Docker removed, model picker, UI rebuilt

- [x] T83 Audit Docker: it packaged the app while its most important dependency (LM Studio / Ollama) stayed outside and could never be containerised on macOS. More moving parts, no benefit
- [x] T84 Delete `Dockerfile`, `docker-compose.yml` and `.dockerignore`; drop the `docker-up` Make target
- [x] T85 Replace the Render blueprint with Render's native Python buildpack (`runtime: python`, buildCommand, startCommand, persistent disk) and add `runtime.txt`
- [x] T86 Rewrite `docs/deployment.md` for a native-only deployment with the removal rationale
- [x] T87 Runtime model override in `providers.py` (`set_active_model` / `active_model`) so the model can change without a restart
- [x] T88 New `settings.py`: persist the user's choices in `.cache/settings.json`
- [x] T89 Model picker in the top bar: lists every model the active provider serves, switches on the spot, persists the choice
- [x] T90 `tapal models` command: list the provider's models and save the active one from the terminal
- [x] T91 The saved choice takes precedence over `MODEL_NAME`, so the dashboard and the CLI always use the same model
- [x] T92 Rebuild the UI from scratch as a dark, map-first instrument panel: design tokens, top bar with live ticker and status light, slim filter sidebar, compact progress strip, minimal story cards, hairline panels
- [x] T93 Compact the story cards: category dot, tight headline, one hook line, source and place chips, active story marker
- [x] T94 Compact relative times (`now`, `5m`, `3h`, `2d`) and the `›` breadcrumb separator; tests updated to the new contract
- [x] T95 Tests: Docker files removed, native deployment asserted, model override / persistence / CLI covered (193 pass)
