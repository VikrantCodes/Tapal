# Tapal (टपाल): Tasks (do in order, commit after each)

## Foundation

- [x] T1 Scaffold: layout, pyproject.toml, requirements.txt, config.py, data/places.json, .gitignore, .env.example, Makefile, README stub
- [x] T2 geo.py + scripts/get_goa_geo.py + goa_fallback.json + mapview.py. Test: test_geo.py. Smoke check: render a static map of Goa with pins
- [x] T3 scrapers (inspect each site first, prefer RSS) + places.py + store.py. Tests on saved HTML fixtures. Run a real scrape
- [x] T4 llm.py + enrich.py (Pydantic, retry). Test: test_enrich.py with a fake LLM
- [x] T5 app.py: map, filters, side panel, "Scrape latest" button. Run on real data
- [x] T6 sqlqa.py + router.py + Ask box. Tests: test_guard.py, test_router.py
- [x] T7 index.py + brief.py + cli.py (keep minimal if short on time)
- [x] T8 Deployment files and the README (mermaid diagram, map screenshot, example Q&A, scraping ethics note)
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

- [x] T25 One injected CSS block: palette, typography, spacing, panels, chips
- [x] T26 Hero strip: live counters, stacked category-mix bar, top categories
- [x] T27 3D story cards: perspective, hover tilt, press reset, entrance animation
- [x] T28 Sidebar: grouped filters, reset, corpus metrics
- [x] T29 Briefing tab as hook-line link cards grouped by category
- [x] T30 Pulse tab: hotspots, category mix, source health, 7-day activity, sentiment
- [x] T31 Escape all dynamic strings before HTML injection

## Backend

- [x] T32 New `insights.py`: overview, hotspots, category mix, timeline, sources, sentiment
- [x] T33 ~~`progress.py`~~ (removed in T97 - gamification was dropped)
- [x] T34 ~~Wire player events into the UI~~ (removed in T97)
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
- [x] T53 Deployment artefacts added, then removed with the deployment story
- [x] T54 `tapal demo` uses an absolute app path, checks the exit code and isolates the progress DB
- [x] T55 `tapal reset` also clears the progress DB; `tapal doctor` reports import availability and progress
- [x] T56 `.python-version` and a `Makefile` that uses one interpreter for every target
- [x] T57 Regression tests (`tests/test_regressions.py`) pinning each fixed defect
- [x] T58 Replace the stale README screenshots with captures of the current UI (`scripts/shoot_screenshots.py` drives the real app with Playwright)
- [x] T59 Fix broken image links: `docs/ui_taluka.png` and `docs/ui_village.png` were referenced but never committed; the orphan `docs/map_screenshot.png` was removed

## LM Studio integration, provider abstraction and deployment review

- [x] T60 Provider config: `MODEL_PROVIDER`, `MODEL_NAME`, `MODEL_BASE_URL`, `MODEL_API_KEY`, plus `OLLAMA_BASE_URL` / `OLLAMA_MODEL` aliases (read at call time)
- [x] T61 `providers.py`: `Provider` interface with `OpenAICompatibleProvider` (OpenAI SDK), `OllamaProvider` (native `/api/chat`), `LiteLLMProvider`; health checks and actionable errors
- [x] T62 Refactor `llm.py` onto the provider abstraction; the public API is unchanged so no business logic moved
- [x] T63 Refactor `tagger.py` onto the provider abstraction so Gemma can tag; verified the Ollama path returns the same labels as before
- [x] T64 Runtime JSON-Schema probe (`Provider.json_schema`) and the `tapal schema-check` command
- [x] T65 `tapal providers` command: health of every provider with the models it serves
- [x] T66 Curated ground truth: `data/bench_gold.csv` (49 articles) labelled by reading the text, with `scripts/build_bench_gold.py` as provenance
- [x] T67 `benchmark.py`: valid-JSON rate, accuracy, per-class and macro P/R/F1, locality accuracy, no-locality accuracy, summary factual consistency, median/p95 latency, tokens per second, server memory; results as JSON
- [x] T68 `tapal bench` command; the benchmark reports a recommendation and never switches the model
- [x] T69 Deployment review: documented that the app runs natively, with the model server on the host
- [x] T70 Deployment configuration: provider settings through the environment, local storage paths, a health check
- [x] T71 Deployment entry point: health check and fixed data paths
- [x] T72 `render.yaml`: persistent disk at `/app/.cache`, inference endpoint supplied through the environment, never localhost
- [x] T73 `docs/deployment.md`: native macOS walkthrough and the production setup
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

## LM Studio integration, provider abstraction and deployment review

- [x] T83 Audit the deployment: the app is pure Python and its model server has to stay on the host, so packaging the app added a layer and nothing else
- [x] T84 Delete the deployment artefacts and the matching Make target
- [x] T85 Replace the Render blueprint with Render's native Python buildpack (`runtime: python`, buildCommand, startCommand, persistent disk) and add `runtime.txt`
- [x] T86 Rewrite `docs/deployment.md` for a native-only deployment with the removal rationale
- [x] T87 Runtime model override in `providers.py` (`set_active_model` / `active_model`) so the model can change without a restart
- [x] T88 New `settings.py`: persist the user's choices in `.cache/settings.json`
- [x] T89 Model picker in the top bar: lists every model the active provider serves, switches on the spot, persists the choice
- [x] T90 `tapal models` command: list the provider's models and save the active one from the terminal
- [x] T91 The saved choice takes precedence over `MODEL_NAME`, so the dashboard and the CLI always use the same model
- [x] T92 Rebuild the UI from scratch as a dark, map-first instrument panel: design tokens, top bar with live ticker and status light, slim filter sidebar, compact corpus metrics, minimal story cards, hairline panels
- [x] T93 Compact the story cards: category dot, tight headline, one hook line, source and place chips, active story marker
- [x] T94 Compact relative times (`now`, `5m`, `3h`, `2d`) and the `›` breadcrumb separator; tests updated to the new contract
- [x] T95 Tests: deployment files removed, native run asserted, model override / persistence / CLI covered (193 pass)

## Pitch-black / pure-white theme, geographic map, feed-to-map sync, no gamification

- [x] T96 New `theme.py`: the two palettes as immutable tokens, shared by the CSS and the map figure
- [x] T97 Remove gamification entirely: `progress.py`, the `tapal progress` command, the XP panel, the badge shelf and every XP / level / streak reference in the app, the CLI and the docs
- [x] T98 Replace the sidebar panel with grounded corpus metrics: stories, active sources, places covered, geocoded coverage, last update
- [x] T99 Fetch and clip Maharashtra and Karnataka into `data/goa_context_states.geojson` (31 KB, from the same public source as the Goa files) via `scripts/get_context_states.py`
- [x] T100 Map overhaul: Arabian Sea base, neighbouring land, coastal shelf, district partitions, all twelve talukas, key town labels, rich hover tooltips, legend moved outside the map
- [x] T101 Theme-aware map: paper and plot backgrounds, land and context fills, borders, label colours and pin rings follow the theme
- [x] T102 Hide Streamlit's header, toolbar and decoration; restyle every input, dropdown, popover, button and dataframe for both themes
- [x] T103 Single-row header: wordmark, corpus summary, Refresh Data, theme toggle, model picker, provider health
- [x] T104 Refresh Data button wired to the real pipeline: scrape -> backfill -> enrich -> index, with a spinner and a status line
- [x] T105 Headline strip: a thin marquee of the latest stories under the header, latest one marked, no interaction weight
- [x] T106 Feed-to-map sync: a same-origin client-side bridge uses `mouseover` and `IntersectionObserver` to highlight the matching pin with `Plotly.Fx.hover`, without a Streamlit rerun
- [x] T107 Label synthetic demo records so they are never mistaken for live reporting
- [x] T108 Sync README, docs and config files with the new behaviour; no deployment or gamification strings left

## Polish pass: header, map controls, geocoding, relevance

- [x] T109 Theme preference is System / Light / Dark; System follows the OS through `st.context.theme.type`, and `.streamlit/config.toml` no longer pins the base
- [x] T110 Header cleaned: no provider badge, no model dropdown; wordmark, ticker, refresh, theme switch and a settings popover instead
- [x] T111 Settings popover and an inline provider/model selector in the Ask tab
- [x] T112 Corpus summary deduplicated - it lives in the sidebar only, with the filters and their actions above it
- [x] T113 `Refresh data` given enough width that its label is never truncated
- [x] T114 Gazetteer expanded from 25 to 67 curated places (towns, beaches, landmarks, the twelve talukas, both districts) plus the 362 villages
- [x] T115 Dateline resolves to its place when the text names no other location
- [x] T116 New `relevance.py`: off-topic wire copy detected and tagged; `is_local` / `relevance` columns added with a migration; `get_articles(local_only=True)`
- [x] T117 `tapal relevance` command to inspect the decisions
- [x] T118 Map label engine: one collision-aware pass, no place labelled twice, no overlapping labels
- [x] T119 Coincident pins spread apart so none hides another
- [x] T120 Map controls: zoom in, zoom out, reset and a single pulse toggle, all client-side
- [x] T121 Ticker edge masking so text is never clipped; the newest story marked once
- [x] T122 Story headlines are external links opening in a new tab
- [x] T123 Sidebar reordered: filters and actions first, corpus facts after
- [x] T124 New tests for relevance, the gazetteer and the label engine

## Live UI regression pass (against the running dashboard)

- [x] T125 Theme switch rebuilt as a single-row segmented control (`st.segmented_control`) with crisp icons; Streamlit's duplicate emoji glyph hidden
- [x] T126 The `expand_more` glyph removed from the settings trigger by the bridge, not merely hidden
- [x] T127 Map controls float over the canvas by absolute positioning; the bridge no longer moves any node Streamlit owns, which was losing them on every rerun
- [x] T128 The bridge is re-entrant: it is installed once on the parent window and refreshed after each rerun, so hover sync and the controls survive
- [x] T129 Header carries the corpus status instead of repeating the headline the strip already shows
- [x] T130 Ticker edges masked and the track padded, so the first headline is not clipped
- [x] T131 Labels keep clear of the pins; a blocked label is nudged aside instead of dropped
- [x] T132 Gazetteer grown to 100 curated places, including constituencies and institutions; two Panaji role aliases added
- [x] T133 Headlines cut on a word boundary
- [x] T134 Tests for the header, the theme control, the bridge and the label placement

## UI and usability pass

- [x] T135 Scroll containment: the map pane is sticky, the feed pane scrolls on its own
- [x] T136 Labels collide as boxes, not points: box-box and box-pin overlap, with a wider nudge search so nothing is dropped
- [x] T137 Ticker holds one copy of the headlines and is scrolled by script
- [x] T138 Toolbar icons drawn from scratch as inline SVG; the theme block became one icon opening a popover
- [x] T139 Two-way selection: a taluka or district click filters the feed, a pin selects it
- [x] T140 Active filter chips with per-chip clear and a "Showing X of Y dispatches" count
- [x] T141 Search: `/` to focus, `Esc` to leave or clear the selection, a clear button
- [x] T142 Compact cards toggle for scanning more dispatches per screen
- [x] T143 Empty states for a filtered feed and for an empty corpus
- [x] T144 README: the Architecture block reads everywhere, the provider defaults agree, the gazetteer count is consistent
- [x] T145 GitHub About: description, homepage and 16 topics set
- [x] T146 The bridge moved to `tapal/bridge.py` and the icons to `tapal/icons.py`

## Zoom-dependent map labels

- [x] T147 Four levels of detail: state, district, taluka, detail, each placed independently
- [x] T148 The bridge switches levels with the zoom, with no Streamlit rerun
- [x] T149 Spacing, pin clearance and the label box scale with the band the level is read at
- [x] T150 A taluka can be labelled from an interior point when its centroid is crowded, so all twelve appear
- [x] T151 A name belongs to one level only, so nothing is drawn twice
- [x] T152 Selecting a story zooms to it and the detailed names appear with it
- [x] T153 Tests for the bands, the levels and the placement (tests/test_map_levels.py)

## UI crawl: the defects it found

- [x] T154 The headline strip was reset on every refresh, so it only crept forward. One animation loop now owns the offset and reads whichever track is in the page
- [x] T155 The map pane scrolled away with the cards. Both panes are now exactly the viewport height, so the page does not scroll in the map view
- [x] T156 The chart could not be resized live without looping. The browser reports the height through a query parameter and the app builds the chart to fit
- [x] T157 The pulse animated trace 0 - the sea. It now has its own hidden trace, breathed by the bridge
- [x] T158 Plotly's pulse loop did not repeat and could not be stopped. The breath is driven by the bridge and stops cleanly
- [x] T159 The sidebar could not be reopened: the expand button lives in the toolbar, which was hidden. Only the toolbar's menu is hidden now
- [x] T160 The header and the toolbar swallowed clicks on the theme and settings buttons. They no longer intercept pointer events
- [x] T161 Primary buttons kept Streamlit's white background in dark mode: the variants are marked with a test id, not a "kind" attribute
- [x] T162 Button labels were painted muted by the blanket `.stApp p` rule. They inherit the button's colour now
- [x] T163 The category colours were unreadable on the light surface. Each theme has its own palette, and every light shade clears 4.5:1
- [x] T164 The theme popover stayed open after a choice, and opening it closed it again
- [x] T165 `scripts/audit_ui.py`: a crawler that visits every tab in both themes and reports contrast, overflow, zero-size widgets and JavaScript errors
- [x] T166 The audit's own colour parser read `rgb(0,0,0)` as transparent and produced 140 false findings
- [x] T167 The bridge is versioned by a hash of its source and replaces itself when the code changes

## Second crawl: navigation, map geometry and data integrity

- [x] T168 The Ask tab dropped the statement's parameters, so every query with a
  placeholder failed with a SQLite binding error. The parameters are passed
  through, and the LLM path binds its placeholders from the question
- [x] T169 The placeholder count is checked before the statement runs, and the
  dashboard falls back to the semantic search when the SQL cannot run
- [x] T170 The map was sized by a number carried in the URL. The browser
  updated the query string but the server never saw it, so the map stayed short
  for ever. The chart is sized by CSS now and the URL parameter is ignored
- [x] T171 Map labels were drawn twice - once as a halo and once as the text -
  so the map read "GOA GOA". The halo is a CSS stroke now
- [x] T172 "GOA" overlapped "SOUTH GOA": the levels were placed independently.
  They are placed in order now, each avoiding the ones before it
- [x] T173 "ARABIAN SEA" was cut in half at the left edge. It moved inside the
  frame and the labels are no longer clipped by the axis
- [x] T174 The districts appeared at every zoom. They join in as the map zooms,
  so a full view shows just Goa
- [x] T175 The corpus numbers were in the sidebar and the header, and did not
  agree with the feed. They now live with the feed and count the same stories
- [x] T176 The feed showed twelve cards with no way to reach the rest. A "Show
  more" button was added
- [x] T177 Statewide stories sat in a separate panel with no summary and no
  actions. They are in the feed now, with the full card shape and an explicit
  "No pin" badge
- [x] T178 A summary could end mid-sentence. A hook now stops at a sentence
  boundary where it can
- [x] T179 The theme option had no programmatic state. It carries aria-pressed
  now, and the trigger names the mode it is in
- [x] T180 The ticker cut headlines mid-character at the edges. The fade is
  wider now

## Third crawl: data integrity

- [x] T181 A missing coordinate arrives as NaN, so every statewide story looked
  pinned and offered a "Show on map" action that could not work. The check
  handles NaN, and the action is replaced by a disabled "No map pin"
- [x] T182 The card's markup was an indented markdown block, so Streamlit
  rendered the badge and the "No pin" label as literal HTML. The markup is
  assembled in Python now
- [x] T183 A synthetic record was only recognised by a "Demo:" title, so one
  row slipped through. The source is checked as well
- [x] T184 A date-only publication was stored as midnight. The date is shown
  as the date
- [x] T185 The briefing and the pulse aggregates included the off-topic wire
  copy. They are local-only now
- [x] T186 A response without a charset header was decoded as Latin-1, which
  turned curly quotes into mojibake. The fetchers ask for UTF-8
- [x] T187 The disclaimer claimed every summary was AI generated when most
  hooks are the source's own excerpt. It says which is which
- [x] T188 The category rules had no vocabulary for wildlife or trade, so a
  tiger escape was tagged crime and a trade pact politics. Both were added and
  the affected rows re-tagged
- [x] T189 The "Clear selection" button had no click handler and did nothing
- [x] T190 A place selection was counted as a filter, although it does not
  narrow the list

## Polish pass: strokes, pulse and counters

- [x] T191 The land extrusion stroked all nine slices, so the outline of Goa carried
  nine overlapping borders. The slices are fill only now, with a single 0.7 px
  hairline around the state
- [x] T192 The coastline was a solid 2 px line in the opposite theme's pure
  contrast. It is a soft glow plus a half-transparent hairline
- [x] T193 The district and taluka boundaries are hairlines, and their widths and
  colours are theme tokens so both palettes stay in step
- [x] T194 The pulse grew the halo to nearly three times the pin, which read as a
  zoom jump. It is a mild shimmer now, and it never touches the axes, so a manual
  zoom is never overridden
- [x] T195 A resize puts the ranges back, so the view survives the container
  changing size
- [x] T196 The dispatch count, the corpus line and the cards all describe the
  same filtered frame
- [x] T197 The "No map pin" indicator is a static label, not a disabled button
- [x] T198 The category key moved into the sidebar, so the region labels on the
  map are never mistaken for filter controls
- [x] T199 A hook no longer ends on a dangling preposition, cut or not
- [x] T200 The blanket ".stApp p" rule muted the headline; the primary text
  colour now wins
- [x] T201 The README, the design notes and the requirements were reconciled with
  the implementation

## Deployment artefacts removed and the dashboard audited

- [x] T191 Every mention of the removed deployment tooling is gone from the code,
  the docs and the tests
- [x] T192 The stray empty `local` file is deleted from the repository root
- [x] T193 The provider is read live rather than from the frozen imported
  constant, which made the app re-run for ever when it was changed
- [x] T194 Switching the provider no longer writes to the environment, where it
  silently changed the provider for every other session
- [x] T195 The model list is asked for directly, so it is still shown when the
  selected model is not served by the new provider
- [x] T196 The endpoint and the API key follow the provider
- [x] T197 The endpoint and the model are corrected in the run in which the
  widget is rendered, because Streamlit discards the state of a widget that was
  not rendered
- [x] T198 The dispatch list keeps its scroll position across a re-run

## Deep UI audit pass

- [x] T207 Seven functions were defined twice, so the later copy silently won
- [x] T208 The debug probe left in the settings popover is gone
- [x] T209 The settings and Ask selectors share one helper and one canonical value;
  the callback is the only writer, so the second selector cannot undo the first
- [x] T210 Streamlit calls on_change with no arguments, so the widget key is
  captured in a closure
- [x] T211 The endpoint and API key reach the provider
- [x] T212 The empty-corpus message no longer blames the filters
- [x] T213 The map panes are pinned and sized to the space left below the header, so
  the map view no longer scrolls the dashboard
- [x] T214 The main block container's bottom padding no longer makes the
  dashboard taller than the screen
- [x] T215 The map controls have accessible names, the main landmark is named and
  the decorative bridge is not a focus stop

## Component-wise crawl

- [x] T216 A byline inside the snippet stayed in every hook line: "Men's U-23
  Cricket NT Reporter Panaji Goa fell 11 runs". The byline is now removed, so
  the hook reads as a sentence
- [x] T217 Five sidebar dropdowns all had the accessible name "Open". They
  are named after the field they belong to
- [x] T218 The feed said "1 stories pinned here". Counts are pluralised
- [x] T219 The count still said "57 of 57 dispatches" when one place was
  selected and the list showed a single story. It now follows the selection
- [x] T220 A stale server was serving an old build, which made the app look
  broken during the crawl

## Briefing, Pulse and Ask follow-up

- [x] T221 `store.py` opened with a helper defined before the `__future__`
  import, so every fresh process failed with a SyntaxError while the
  already-running server kept serving the cached module. The helper sits
  below the imports now
- [x] T222 Stored snippets carried mojibake ("Womenâ€™s"). `_repair_mojibake`
  runs in `clean_snippet` for new scrapes and as a corpus pass
  (`store.repair_mojibake`, wired into `tapal backfill` and Refresh) for
  rows already stored
- [x] T223 The word-boundary clip overflowed its limit by the ellipsis when
  the window held no space. It hard-cuts instead, so the cap holds
- [x] T224 The briefing payload now carries `is_demo` and `has_pin`, so the
  briefing badges synthetic rows and marks statewide rows "No pin" instead
  of drawing a pin glyph for them, exactly like the feed cards
- [x] T225 Every Pulse aggregate — hotspots, sources, the 7-day timeline,
  the sentiment mix — is recomputed from the filtered frame. An empty
  filter shows empty panels rather than the global numbers, and a zero day
  draws no bar while a quiet day draws a stub, each with a count tooltip
- [x] T226 The Ask SQL templates count local stories only, so "how many crime
  news" agrees with the feed; "latest …" routes to SQL; the displayed SQL
  shows its bound values; and a zero-row answer says no local stories match
- [x] T227 Snippets shown through Ask are clipped on a word boundary in both
  the store and the dashboard, never mid-word
- [x] T228 The insights hotspots and timeline are local-only, matching the
  briefing and the feed
- [x] T229 The source health panel is capped and scrolls instead of growing
  without bound
- [x] T230 Regression tests for the mojibake repair, the briefing flags, the
  filtered and empty Pulse snapshots, the bar heights, the SQL display and
  the local-only templates
- [x] T231 The LLM SQL path was still ungated: the advertised schema gained
  `is_local`, and the system prompt and every few-shot example now carry the
  local predicate, so generated queries count the same stories as the feed
- [x] T232 The vector index indexed the off-topic wire copy too. Rebuild and
  the keyword fallback are local-only now, and the Ask card no longer prints
  the title twice (the indexed document opens with it)
- [x] T233 Snippets stored before the word-boundary clip still end mid-word.
  `store.repair_snippets` drops the partial final word and marks the cut
  with an ellipsis; wired into `tapal backfill` and Refresh
- [x] T234 Follow-ups from the re-audit: explicit empty states for the
  activity and sentiment panels, a row-count caption under SQL results, and
  the light palette's duplicated weather/environment colour resolved (with
  a uniqueness test for both palettes). Suite: 373 tests

## The viewport audit

- [x] T235 The map canvas was squeezed into the top half of its pane.
  Streamlit gives the chart's element container a fixed 450px flex basis
  (Plotly's default height), so the pane was 906px tall and the chart 450px,
  with a band of empty canvas below it.  The basis is dropped and the
  container takes the pane's height
- [x] T236 `constrain="domain"` on both axes letterboxed the map into a
  narrow strip.  It is gone; the scale lock (`scaleanchor="x"`) stays, so
  the shapes are still never distorted
- [x] T237 The map window framed far more sea than land.  It now follows
  the shape of the state (Goa is taller than it is wide), so the landmass
  fills the pane: the land occupies 76% of the pane's height in dark mode
  and 92% in light
- [x] T238 Plotly names an unnamed trace "trace N", and that name could
  leak onto the canvas.  Every trace is now explicitly anonymous and the
  legend stays off
- [x] T239 The counters contradicted each other: the header said "100
  stories" while the feed said "85 dispatches".  The header counts the
  local stories (the corpus total is in its tooltip) and the strip below
  only adds a line when a filter actually narrows the list
- [x] T240 A synthetic record was credited to a real newsroom ("Herald
  Goa") while the banner said the data was synthetic.  Synthetic sources
  are masked, and the banner now follows the data instead of the
  `DEMO_MODE` flag, so a server pointed at the live database never claims
  its stories are synthetic
- [x] T241 The popover triggers (theme, settings) were not `st.button`
  widgets, so the button rule never reached them: white text on a white
  background, invisible in dark mode.  They are themed now
- [x] T242 The selectbox and multiselect are rendered with react-aria in
  this Streamlit version, not baseweb, so the old selector missed them and
  a white box bled into the dark sidebar.  Both are themed now, as is the
  sidebar collapse control, which was drawn in Streamlit's own dark text
  colour on the dark sidebar
- [x] T243 The deployment controls are hidden by container and by every
  known variant, not one guessed test id
- [x] T244 The search placeholder was clipped mid-word in a narrow
  sidebar; it is "Search headlines…" now, with the "/" hint in the help
- [x] T245 The README screenshots are captured in both themes again, and
  the capture script switches the theme through the dashboard's own
  popover.  Suite: 381 tests

## The interaction audit

- [x] T246 The headline links were inert: `.tp-marquee-item` carried
  `pointer-events: none`, so a headline could not be opened at all.  The
  links work again, with a hover underline and a focus ring
- [x] T247 The strip is scrolled by script, so the CSS
  `animation-play-state: paused` never applied and the headlines moved out
  from under the pointer.  The scroll now stops while the pointer is over
  the strip, and the edge fade is 72px wide
- [x] T248 The bridge's marquee handler called `preventDefault()`, which
  swallowed the link.  Clicking a headline opens the source and brings the
  matching card into view at the same time
- [x] T249 The sidebar controls had a 1px #1A1A1A border: 1.2:1 on the
  #0A0A0A surface, so they read as flat and inactive.  The border is the
  muted token at 70% (3.9:1 dark, 3.5:1 light), the chevron is drawn in
  the text colour, and the control grows a focus ring
- [x] T250 The eleven-swatch legend sat between Category and District.
  It is at the end of the sidebar now, in two columns
- [x] T251 The fine print was muted grey over a long block.  It is drawn
  in the text colour at 78%
- [x] T252 The header carried a 19-character ISO timestamp next to the
  action buttons.  It reads "12 Dec 05:02" now, the button says "Refresh"
  and the metadata keeps a 31px gap from the controls
- [x] T253 The provider readout was passive ("Using X with Y").  It is a
  live check now: it names the backend, the model, the endpoint and
  whether that model is loaded, and says so plainly when the endpoint
  cannot be reached and the answers fall back to keyword search
- [x] T254 Timestamps are parsed in one place, so a stored value can never
  read as "05:58 :50", and a snippet that stops mid-sentence is marked
  with an ellipsis and labelled as an excerpt
- [x] T255 The pins were spread by a fixed distance in map units, which
  left the large markers overlapping.  The separation is now measured in
  pixels against each marker's own radius, and the markers are smaller, so
  no two solid pins touch (11px clearance at the tightest)
- [x] T256 The active filter state was a line of text.  It is a bordered
  bar that says how many filters are on and what is showing
- [x] T257 Two servers were bound to port 8501 at the same time, so half
  the measurements were taken against a stale build.  Only one may run
- [x] T258 Regression tests for the control border, the legend placement,
  the disclaimer, the ticker, the provider status, the timestamp parsing,
  the excerpt marking and the pin separation.  Suite: 390 tests

## The map and the sidebar, again

- [x] T259 The internal boundaries were invisible: the taluka line was
  #1A1A1A on the #0A0A0A land (1.2:1) and #EAEAEA on #F7F7F7 (1.1:1), so
  Goa read as one shaded shape.  The talukas and the districts now have
  their own, perceptible strokes
- [x] T260 Maharashtra and Karnataka were drawn but never named.  Each
  neighbouring state is now labelled at the point of its outline furthest
  from Goa, so the name never lands on the state or on a district
- [x] T261 The pulse button read the same whether it was on or off.  It
  now has an active state, and `aria-pressed` follows it
- [x] T262 A dropdown could be opened but not closed by clicking it:
  react-aria keeps the listbox open.  The state is read on pointerdown,
  before react-aria opens it, and the second click closes it
- [x] T263 A synthetic headline pointed at `example.in`, which does not
  resolve, so clicking it left the dashboard for a dead page.  It is
  marked now and selects the dispatch instead; a real headline still
  opens the source
- [x] T264 The two actions under every card were 40px high, which made
  the feed twice as long as it needed to be.  They are 30px now
- [x] T265 The sidebar overflowed by 23px, so the key and the disclaimer
  sat below the frame.  Streamlit's bottom padding and the widget gap
  are trimmed, and the fine print is shorter: the sidebar fits without
  scrolling
- [x] T266 A health check used the generation timeout (120s) and probed
  all three providers on every render, so an unreachable server held the
  page for two minutes.  It now fails in three seconds, checks only the
  active provider, and is cached for fifteen seconds
- [x] T267 Regression tests for the boundary contrast, the neighbouring
  state labels, the toggle state, the dropdown, the health check and the
  compact actions.  Suite: 396 tests
- [x] T268 Goa and the land around it were within 3/255 of each other, so
  the whole area read as one shaded polygon.  Goa is now a shape of its
  own: its land is lighter than its neighbours' in both themes, and the
  coast is a visible hairline
- [x] T269 The map had no roads at all.  The national highways through Goa
  are now a layer of their own: the public line data is clipped to the
  map window and simplified into `data/goa_highways.geojson` (16 roads,
  5 KB), drawn under the pins with the road name on hover
- [x] T270 Regression tests for the highway layer and for the contrast
  between Goa and its neighbours.  Suite: 398 tests

## The full crawl

A crawl of every surface (header, ticker, four tabs, sidebar, map, feed,
briefing, pulse, ask, settings, filters, accessibility and four viewport
sizes) ran 85 checks in live-dark, live-light and demo mode.  It found
three real defects.

- [x] T271 "Reset view" never restored anything.  The home range is kept
  in an object keyed by the figure's revision, but the reset looked it up
  with the plot element as the key, so it always found nothing
- [x] T272 The home view was captured before Plotly had widened the range
  to preserve the aspect ratio, so the reset landed on a slightly
  different frame than the opening view.  The home is now the widest
  view the map has been in
- [x] T273 A filter that came from a deep link could not be cleared: the
  URL parameter was re-applied on every run, so the emptied list was
  filled again immediately and the chip appeared to do nothing.  The
  parameter applies once, when the page is opened, and clearing a filter
  removes it from the address bar
- [x] T274 Streamlit leaves a second, empty trigger behind when a popover
  has been opened.  It was an unlabelled button in the accessibility tree;
  it is now hidden from it
- [x] T275 The pulse control had no tooltip; every other map control had
  one
- [x] T276 Regression tests for the reset, the home range, the deep link
  and the popover trigger.  Suite: 402 tests
