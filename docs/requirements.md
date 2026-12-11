# Tapal (टपाल): Requirements

## Tagline
Goa's news, dispatched on a map.

## Goal
A map-first local news tool for Goa. The user sees a self-drawn map of Goa, filters by category (crime, accident, govt scheme, tourism, civic, weather) and by area and time, and gets source-linked news with AI summaries. News comes from web scraping Goan sites. No Google services, no paid or keyed APIs, no map tile services.

## Functional requirements
- FR1 Map assets: `scripts/get_goa_geo.py` downloads a public Goa boundary GeoJSON (try DataMeet and other open GitHub datasets, taluka level if available, state outline otherwise) into `data/goa.geojson`. If the download fails, use `data/goa_fallback.json`, a hand-coded outline of about 40 lat/lon points around Goa's border and coast.
- FR2 Places: `data/places.json` with about 25 localities (name, aliases, taluka, district, lat, lon) across North and South Goa.
- FR3 Scrapers: `src/tapal/scrapers/`, one module per source: Herald Goa, The Goan, Navhind Times, TOI Goa city page, goa.gov.in news/schemes. Prefer each site's own RSS feed (feedparser); otherwise requests + BeautifulSoup. Each returns title, snippet, link, source, published. Respect robots.txt, wait 2 seconds between requests, send a clear User-Agent, use timeouts, and wrap each source in try/except so one failure never stops the run. At least 2 sources must work.
- FR4 Store: pandas cleans and dedupes (by link and near-identical title) into SQLite table `articles(id, title, source, published, snippet, link, category, locality, taluka, district, lat, lon, sentiment, summary)`. Never store full article text.
- FR5 Locate: keyword match against place names and aliases first (no LLM). If there is no match, the LLM picks from the allowed list only. Otherwise the locality is "Goa-wide".
- FR6 Enrich: LiteLLM to NVIDIA NIM tags articles in batches of 10 as strict JSON validated with Pydantic: category (crime|accident|govt_scheme|tourism|civic|environment|politics|economy|weather|other), locality, sentiment (-1, 0, 1), one-line summary. Retry invalid JSON once, then skip with a log line.
- FR7 Map UI (Streamlit + Plotly, no tiles): draw Goa polygon(s) filled light, with borders, on a sea-coloured background. One circle per locality, sized by article count and coloured by dominant category. Hover shows top headlines and click selects the locality.
- FR8 Filters: category multiselect, district, taluka, time range (24h / 7d / 30d), sentiment. Changing a filter updates the pins and the side panel.
- FR9 Side panel: articles for the selected locality (title, source, date, AI summary, link), plus a "Scrape latest" button that runs all scrapers, enriches new articles and refreshes the map. Goa-wide articles appear in a separate list.
- FR10 Govt scheme view: for `govt_scheme` articles, show an AI line "who benefits / what to do", based only on headline and snippet and flagged as AI generated.
- FR11 Ask box: a router picks sql, rag or both. SQL path is text-to-SQL with a SELECT-only guard. RAG path uses Chroma (default embedder) over title + snippet. Shows the SQL used, a result table and article links.
- FR12 CLI (Typer): `tapal scrape`, `tapal enrich`, `tapal ask "<q>"`, `tapal brief --lang en|hi|mr`. The briefing is grouped by category with links.
- FR13 All LLM calls go through LiteLLM. Model names come from env/config, never hardcoded.
- FR14 Safe summaries: no LLM prompt, instruction or reasoning text may ever reach the UI. `tapal.llm.is_safe_summary()` validates every candidate against a blocklist of reasoning markers (`we need to`, `according to the prompt`, `task:`, `let me`, …) plus length/structure limits. `tapal.enrich._clean_summary()` applies the same rules at write time and `tapal.store.repair_summaries()` retro-fixes rows already in the database.
- FR15 Hook lines: every story is summarised by one short, precise line (≤132 chars, ≤22 words) instead of a paragraph. `tapal.hooks.hook_line()` builds it from the safest source available — validated LLM summary, else the first sentence of the snippet, else the headline. The CLI briefing and the dashboard share this single implementation.
- FR16 Immersive map: the map is drawn in nine layers (graded ocean, land extrusion, luminous coast, taluka fills, district borders, pin halos, pin cores, decluttered labels, pulse animation). The ocean is generated from scaled copies of the land polygon so the water follows Goa's real coastline, grading from turquoise shallows to abyssal blue. The land is a stack of nine offset slices so the state reads as a raised plateau with a shadow.
- FR17 Map motion: selecting a locality animates the view (650 ms `cubic-in-out` axis transition), highlights the pin with a halo ring and a larger core, and arms a 22-frame Plotly pulse animation with a play control. Pin halos breathe via concentric glow rings.
- FR18 3D feed cards: story cards use CSS `perspective`/`transform-style: preserve-3d`, lifting and tilting on hover with a press-state reset and an entrance animation. Hooks slide on hover, category chips are colour-coded, and the active story carries a "Active on map" tag.
- FR19 Dashboard pulse: a fourth tab reports hotspots, category mix, source health, seven-day activity and sentiment split. All aggregates come from `tapal.insights` — plain read-only SQL, no LLM.
- FR21 Briefing cards: the dashboard briefing renders each story as a link card (headline, hook line, source, time, locality) grouped by category, while `tapal brief --json` exposes the same structure for scripting.
- FR22 Design system: one injected CSS block defines both palettes, typography (Inter + Playfair Display), spacing, card, chip and panel styles, so the whole dashboard stays visually consistent.

## Non-functional
- NFR1 Retry with exponential backoff on 429 and 5xx.
- NFR2 No secrets committed; `.env` is gitignored.
- NFR3 The dashboard starts with `streamlit run src/tapal/app.py` (or `make run`).
- NFR4 Core dependencies stay light (no torch).
- NFR5 The UI shows a disclaimer: summaries are AI generated, check the source link.
- NFR6 The dashboard must render with no LLM and no network: demo mode disables scraping and every LLM-backed path degrades to a warning.
- NFR7 Rendering budget: the map figure must stay under ~120 traces and build in well under a second so Streamlit reruns stay snappy.
- NFR8 All user-facing strings are HTML-escaped before injection, so a hostile headline cannot break the layout.
- NFR9 New modules stay dependency-light: `hooks`, `insights` and `progress` use only the standard library, pandas and SQLite.
- NFR10 The dashboard must start without a working LLM or vector index. LiteLLM and ChromaDB are imported lazily; if either is missing the UI states so and every other feature keeps working.
- NFR11 The dependency set must be installable and mutually consistent: `pydantic<2.11` (ChromaDB 1.5 needs `pydantic.BaseSettings`), `litellm<1.64` (newer releases need pydantic 2.11+). The pins live in both `requirements.txt` and `pyproject.toml`.
- NFR12 The vector index is a cache, not a source of truth. An index written by an incompatible Chroma version must be detected, discarded and rebuilt from SQLite automatically.
- NFR14 Widget-bound session state may only be mutated from a callback. A filter reset must never raise `StreamlitWidgetAlreadyInstantiatedError`.
- NFR16 Every image referenced by the README must exist in the repository, and every image in the repository must be referenced. Screenshots are regenerated from the running app with `scripts/shoot_screenshots.py` so they cannot drift from the code.
- NFR17 The active inference provider must be selectable by environment variables alone (`MODEL_PROVIDER`, `MODEL_NAME`, `MODEL_BASE_URL`, `MODEL_API_KEY`, `OLLAMA_BASE_URL`, `OLLAMA_MODEL`), read at call time, with no business-logic change.
- NFR18 Structured output must never be assumed. `tapal schema-check` probes the server per model and reports whether a JSON Schema is actually honoured; a server that rejects it must degrade to a clear failure, not a silent empty answer.
- NFR19 Benchmark ground truth must not be model-generated and must not be derived from the rules under evaluation. The benchmark dataset is curated by reading the source text and is versioned in `data/bench_gold.csv`.
- NFR20 A benchmark run must never change the configured model. It reports a recommendation; switching is a manual decision.
- NFR22 Production must not depend on a local machine or a localhost inference endpoint. Model serving is separate from the application and configured through the environment.
- NFR23 Production storage must survive a redeploy: SQLite, ChromaDB and the saved UI settings live under one persistent directory, mounted at `/app/.cache`.
- NFR25 The active model must be selectable from the dashboard. The picker lists every model the active provider serves, switching must take effect without a restart, and the choice must persist so the dashboard and the CLI use the same model.
- NFR26 Two themes, one set of tokens. Dark mode is pitch black (`#000000`) with white text; light mode is pure white (`#FFFFFF`) with black text. The same tokens drive the CSS and the map figure, so the two can never drift apart.
- NFR27 Streamlit's own chrome must not leak into either theme: the header, toolbar and decoration are hidden, and every input, dropdown, popover, button and dataframe is restyled.
- NFR28 The map must show Goa's context: Maharashtra and Karnataka as muted neighbouring land, the Arabian Sea to the west, both districts and all twelve talukas, and key towns. The category legend is drawn outside the map so it can never cover the water.
- NFR29 Hovering or scrolling a story in the feed highlights the matching pin on the map, without triggering a Streamlit rerun.
- NFR30 The dashboard must show grounded corpus facts (story count, active sources, places covered, geocoded coverage, last update) and no scores, levels, badges or streaks.
- NFR31 Synthetic records must be labelled as such wherever they appear, so demo text is never mistaken for live reporting.
- NFR32 The theme preference is System, Light or Dark. System follows the operating system, read from the browser's colour-scheme through `st.context.theme.type`, so the page and the map match the device without a reload.
- NFR33 The top bar stays consumer-facing: the wordmark, a ticker, the refresh action, the theme switch and a settings popover. Provider, model, endpoint and API key belong in the settings popover and the Ask tab, never in the header.
- NFR34 Map labels are placed by one collision-aware engine across districts, talukas, towns and story localities. A place is never labelled twice and no two labels overlap.
- NFR35 Coincident pins are spread apart so every pin stays visible and clickable.
- NFR36 Zoom in, zoom out, reset and a single pulse toggle must work without a Streamlit rerun, and reset must return to the full Goa view.
- NFR37 The corpus summary appears in exactly one place, and the filters and their actions stay above it in the sidebar.
- NFR38 Every story headline is a link to its source, opened in a new tab.
- NFR39 A story is local when it names a Goa place, carries a Goan marker, or comes from a Goa outlet and names no other region. Off-topic wire copy is tagged and kept out of the ticker, the map and the local feed.
- NFR40 Locality resolution must recover stories that name a place only in the dateline, and must cover landmarks, talukas, constituencies and institutions, not just the twelve main towns.
- NFR41 A label blocked by a pin must be nudged aside, not dropped: no place may disappear from the map.
- NFR42 The map controls float over the canvas, and the client-side bridge must never move a node Streamlit owns - a moved node is lost when Streamlit reconciles the tree on the next rerun.
- NFR43 The client-side bridge must survive a Streamlit rerun: a rerun replaces the iframe, so the bridge is installed once on the parent window and reused.
- NFR44 The toolbar icons must be drawn from scratch as inline SVG with `currentColor`; OS emoji render differently on every platform and cannot inherit the theme.
- NFR45 The map must stay anchored while the dispatch list scrolls in its own pane.
- NFR46 Every active filter must be visible as a removable chip, with a "Showing X of Y dispatches" count above the feed.
- NFR47 Search must be reachable with `/`, clearable with `Esc` or a clear button, and the ticker must hold one copy of each headline so a screen reader reads each one once.
- NFR48 Clicking a taluka or district on the map must filter the dispatch feed, and clicking a pin must select it.
- NFR49 Labels must be placed as boxes sized to their text, so two captions never overlap and none lands on a pin.
- NFR50 A card list must offer a compact mode for scanning more dispatches per screen.
- NFR51 Map labels must reveal themselves by level of detail: the state at full zoom, the two districts, the twelve talukas as the map zooms in, and towns and localities when an area is focused.
- NFR52 No label may be dropped because its area is crowded: a blocked label is nudged aside, a taluka may be labelled from an interior point, and every level is placed at the scale it is read at.
- NFR53 A place name must be labelled in exactly one level of detail, so no name is drawn twice.


## Out of scope
Google Maps or any map API, Google News, auth, full-article scraping, street-level geocoding, deployment, LoRA/Jupyter (optional Colab after the push).

## Acceptance criteria
- `tapal scrape` fetches articles from at least 2 sources.
- After `tapal enrich`, the map shows pins in at least 6 localities on the drawn Goa outline.
- Accident + North Goa + 7d shows only matching pins and articles.
- "Which taluka had the most crime news this week?" returns SQL and a table.
- `pytest` passes: place matching, dedupe, JSON validation, SQL guard, filter builder, projection, scraper parsing on saved HTML fixtures, router with a fake LLM.
- README has setup, a map screenshot, an architecture diagram and a scraping-ethics note.
- No LLM prompt or reasoning text is rendered anywhere in the dashboard or the CLI briefing.
- Every story in the dashboard shows exactly one hook line of at most 132 characters.
- The map renders the ocean gradient, land extrusion, luminous coast and glowing pins; selecting a locality arms the pulse animation and zooms the view.
- `tapal insights` prints hotspots, category mix and source health without calling an LLM.
- The dashboard loads and stays usable with no LLM and no vector index, reporting what is unavailable.
- A fresh install from `requirements.txt` yields a working LiteLLM + ChromaDB + pydantic set.
- Resetting the filters does not raise.
- `tapal providers` reports the health of every provider and the models each serves.
- `tapal schema-check` reports, per model, whether a JSON Schema is honoured.
- `tapal bench` produces a JSON report with valid-JSON rate, accuracy, precision, recall, locality accuracy, summary consistency, latency, tokens per second and server memory, and leaves `MODEL_NAME` unchanged.
- The dashboard renders with `MODEL_PROVIDER=lmstudio` and with `MODEL_PROVIDER=ollama`.
- `make run` starts the dashboard as a local process.
- The theme toggle switches the page and the map between pitch black and pure white in one click, and the choice survives a restart.
- No Streamlit chrome (white bar, unstyled dropdown, beige box) is visible in either theme.
- The map shows Maharashtra, Karnataka, the Arabian Sea, both districts, the twelve talukas and key towns, and the legend sits outside the map area.
- Hovering a story in the feed highlights the matching pin on the map without a page rerun.
- The sidebar shows story count, active sources, places covered, geocoded coverage and last update - and no XP, levels, badges or streaks anywhere in the app, the CLI or the docs.
- The header contains no provider or model dropdown; both are reachable from the settings popover and the Ask tab.
- The theme switch offers System, Light and Dark, and System follows the operating system.
- The theme and settings buttons are clickable in both themes, and a collapsed sidebar can be reopened.
- Every category colour clears 4.5:1 on its own theme's surface.
- The map does not resize itself, the pulse can be stopped and started, and the map pane stays anchored while the feed scrolls.
- The map fills its pane whatever the URL says, and follows a live window resize.
- Every query on the Ask tab runs, including one whose SQL has a placeholder.
- The feed count, the corpus line and the number of map pins agree.
- Every story in the local corpus is reachable from the feed, and a story with no pin is labelled.
- No map label is clipped by the canvas and no two labels overlap, at any viewport.
- A story with no coordinates is labelled as such and offers no map action.
- A synthetic record is marked as such on every surface that shows it.
- A date-only publication is shown as a date, not as midnight.
- The briefing and the pulse aggregates contain no off-topic wire copy.
- The map outline is a hairline in both themes, and the pulse leaves the viewport exactly where the user put it.
- The dispatch count, the corpus line and the cards describe the same filtered set.
- A story with no pin shows a label, not an action.
- The category key is in the sidebar, not on the map.
- A headline is painted in the primary text colour in both themes.
- Switching the provider in the settings moves the model list, the endpoint and the key with it.
- The dispatch list keeps its scroll position across a re-run.
- Changing the model in the settings changes it in the Ask tab too, and the change is remembered.
- An endpoint typed in the settings is the one the provider uses.
- The map view does not scroll the dashboard at any viewport height.
- An empty corpus says there are no articles yet, not that the filters excluded them.
- Every visible control has an accessible name.
- No place is labelled twice on the map, and no two labels overlap.
- Zoom in, zoom out, reset and the pulse toggle all work without a page reload, and reset returns to the full Goa view.
- Off-topic wire copy is tagged and excluded from the ticker, the map and the local feed.
- Every story headline links to its source and opens in a new tab.
- The model picker lists the provider's models, switching one takes effect immediately, and the choice survives a restart (`tapal models --set <model>` does the same from the terminal).
