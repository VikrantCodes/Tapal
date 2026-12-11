# Tapal (टपाल): Design

## Stack
Python 3.11, requests, BeautifulSoup4, feedparser, pandas, SQLite, Pydantic, LiteLLM, OpenAI SDK, ChromaDB (default embedder), Plotly, Streamlit, Typer, python-dotenv, pytest.

## Layout
tapal/
  pyproject.toml (entry point: tapal = tapal.cli:app)  requirements.txt
  .env.example  .gitignore  Makefile  README.md  runtime.txt  render.yaml
  docs/ (requirements.md, design.md, tasks.md)
  data/ places.json  goa_state.geojson  goa_districts.geojson  goa_talukas.geojson  goa_villages.geojson
  scripts/ get_goa_geo.py  get_villages.py  build_places.py
  src/tapal/
    config.py      # env, categories, colours, map palette, sources list, thresholds
    geo.py         # load geojson or fallback, project lon/lat, bounds
    places.py      # load places.json, match_place(text)
    scrapers/      # base.py (robots check, delay, headers), herald.py, thegoan.py, navhind.py, toi_goa.py, govgoa.py
    store.py       # clean, dedupe, SQLite, parameterised filter builder, repair_summaries
    llm.py         # LiteLLM wrapper, retry, JSON helper, is_safe_summary
    enrich.py      # batch tagging + Pydantic schema, _clean_summary
    index.py       # Chroma add / search
    sqlqa.py       # schema prompt, SELECT guard, run read-only
    router.py      # sql | rag | both
    hooks.py       # hook_line(): one short safe line per article (shared by CLI + UI)
    theme.py       # the two palettes: dark (pitch black) and light (pure white)
    icons.py       # inline SVG toolbar icons, drawn from scratch
    bridge.py      # the client-side bridge: map sync, icons, marquee, shortcuts
    settings.py    # persisted UI settings: the chosen model and the theme
    insights.py    # read-only aggregates: overview, hotspots, mix, timeline, sources, sentiment
    brief.py       # briefing: CLI text + briefing_payload() for the dashboard
    mapview.py     # immersive Plotly figure: ocean ramp, land extrusion, coast, glowing pins, pulse
    classify_rules.py  tagger.py  # deterministic category/locality rules, LLM fallback
    cli.py  app.py
  tests/ fixtures/*.html  test_scrapers.py test_places.py test_store.py test_filters.py test_geo.py test_enrich.py test_guard.py test_router.py

## Map drawing
- Equirectangular projection: x = lon * cos(15.4 deg), y = lat, so Goa is not stretched.
- Nine rendered layers, bottom to top:
  1. **Ocean** — nine scaled copies of the land polygon (factors 1.025 → 3.0) filled with a
     graded palette from turquoise shallows to abyssal blue. Scaling the polygon rather than
     drawing rectangles makes the water hug Goa's real coastline.
  2. **Abyssal contours** — five large translucent rectangles for a sense of depth.
  3. **Land extrusion** — the state polygon stacked in nine offset slices (6 px drop) whose
     colours interpolate from deep sand to bright sand, so the land reads as a raised plateau.
  4. **Coast** — a beach rim, a wide soft glow and a crisp 2.4 px shoreline.
  5. **Talukas** — translucent fills tinted by dominant category; the active filter glows amber.
  6. **Districts** — bright cyan border lines for the North/South divide.
  7. **Pin halos** — three concentric glow rings per pin (2.9×/2.15×/1.55×, falling opacity).
  8. **Pins** — solid cores, size = 11 + 22·√(count/max), white ring, category colour.
  9. **Labels** — taluka names always; locality labels only for the selection and the busiest
     pins, so the map never turns into a wall of text.
- Selection via `st.plotly_chart(on_select="rerun")`.
- Motion: `layout.transition` = 650 ms `cubic-in-out` for axis zoom; the selected pin arms a
  22-frame Plotly pulse animation with a play control in the corner of the figure.
- `layout.paper_bgcolor` is opaque deep sea, so no transparent gaps appear at the edges.

## Hook lines
`hooks.hook_line()` returns the shortest useful context for a headline:
1. a validated LLM summary (`summary_source == "llm"` and `is_safe_summary` passes),
2. else the first sentence of the snippet with boilerplate stripped,
3. else the headline itself.
The result is capped at 132 characters and 22 words. Both the CLI briefing and the dashboard
use this one function, so the two can never disagree.

## Safety of LLM output
`llm.is_safe_summary()` blocks reasoning and prompt echoes ("we need to", "according to the
prompt", "task:", "let me", "the instructions", …) and rejects output that is too long,
multi-line, or JSON-like. It runs at three points: on ingest (`enrich._clean_summary`), on
display (`hooks.hook_line`), and as a repair pass over stored rows (`store.repair_summaries`).

## Relevance and geocoding
`relevance.py` decides whether a story is about Goa. A story is local when it names a
Goa place, carries a Goan marker, or comes from a Goa outlet and names no other
region; everything else is tagged off-topic. The decision is stored in the article's
`is_local` and `relevance` columns and `get_articles(local_only=True)` keeps the
off-topic copy out of the ticker, the map and the local feed.

`places.py` resolves the locality: title, then the snippet body, then the dateline.
A dateline such as `NT Reporter Panaji` is a statement of where the story happened,
so it is used when the text names no other place. The gazetteer holds curated towns,
beaches, landmarks, talukas and districts plus 362 villages.

## Theme
`theme.py` holds both palettes as immutable tokens. Dark mode is pitch black (`#000000`
background, `#0A0A0A` surfaces, `#1A1A1A` borders, `#FFFFFF` text, `#9A9A9A` muted). Light
mode is pure white (`#FFFFFF`, `#F7F7F7`, `#E2E2E2`, `#000000`, `#525252`). The same
tokens drive the injected CSS and the map figure, so the theme toggle restyles both at
once. Streamlit's own header, toolbar and decoration are hidden and every input,
dropdown, popover, button and dataframe is restyled, so no white bar or beige box
survives in dark mode.

## Switching provider at run time
The dashboard can switch provider without editing `.env`.  The choice is applied to
the process through `providers.set_active_provider()` and remembered in
`settings.json`; it is deliberately **not** written to the environment, which every
session of the same process shares.

Four things move together when the provider changes: the model list, the endpoint
and the API key.  The model list is asked for directly rather than taken from the
health check, because the health verdict also reports whether the *selected* model is
loaded - and a user who has just switched provider must still see the models the new
provider offers.

Both the settings popover and the Ask tab draw their selectors from one function and
share one canonical value.  The `on_change` callback is the only writer: the body of
the function only *displays* the canonical value.  If it wrote its own widget's value
back, the second selector rendered in the same run would put its stale value back and
undo the first one's change.  A widget remembers its value by key, so a value that is
corrected has to be corrected in the run in which the widget is rendered - a state set
in a run where the widget was not rendered is discarded by Streamlit.

The endpoint and the key are applied to the provider, so the fields are not
decorative.

## Asking the database
`sqlqa` builds a parameterised statement and returns the parameters with it.
Every statement is checked against the SELECT-only guard, and the placeholder
count is compared with the number of parameters before it runs, so a mismatch
produces a readable message rather than SQLite's "Incorrect number of bindings
supplied". The LLM path binds its placeholders from the question in the order
the statement compares the columns, and the dashboard falls back to the
semantic search if the SQL cannot run.

## Insights
`insights.py` answers dashboard questions with plain SQL only: `overview`, `hotspots`,
`category_mix`, `timeline` (7-day), `source_health`, `locality_board`, `sentiment_split`, and
a `dashboard_snapshot()` that returns all of them in one call. No LLM is involved.

## UI system
- One injected CSS block in `app.py` defines the whole design system from the theme
  tokens: typography (Inter + Playfair Display), spacing, cards, chips, panels and the
  header. Everything is class-driven so the app has a single source of style.
- Header, one row: wordmark, a status line, the Refresh data action, a theme icon
  and a settings icon. Both icons are inline SVG drawn from scratch. The theme icon
  opens a System/Light/Dark popover; provider, model, endpoint and API key live in
  the settings popover and in the Ask tab, not in the header.
- Headline strip: a thin marquee of the latest headlines under the header. It carries no
  interaction weight - the text is `pointer-events: none`, the animation pauses on hover,
  and the latest story is marked.
- Story cards: a category dot, a tight headline, one hook line, source and place chips,
  a category accent rail and an entrance animation. The active story is outlined.
- The sidebar shows grounded corpus facts (stories, active sources, places covered,
  geocoded coverage, last update) and the filters. No scores, levels, badges or streaks.
- Four tabs: Map (map + feed), Briefing (hook-line cards), Pulse (insights), Ask (SQL/RAG).
- All dynamic strings are HTML-escaped with `html.escape` before injection.

## Map labels
One engine places every label. District, taluka, town and story-locality labels
compete for the same space in that order of importance. A label is a *box* sized to its
text, and a pin is a *circle* sized to its marker, so the two are collided as shapes
rather than as points. A label blocked by a pin or another label is nudged aside in a
wider search, never dropped, so no place disappears. Coincident pins are spread apart
so none hides another.

## The pulse
The pulse is a mild glow around the selected pin: the halo grows by a third and
fades, once every 1.8 seconds. It is driven by the bridge with `Plotly.restyle`,
which touches the marker and nothing else - a `Plotly.animate` call resets the axes
and would throw away the view the user had chosen. The camera is therefore strictly
the user's, and only an explicit "Show on map" moves it.

## The client-side bridge
`bridge.py` holds the script that runs in a same-origin iframe. It is installed once
on the parent window and refreshed after each rerun, so it survives a Streamlit
rerun (which replaces the iframe). The installation is versioned by a hash of the
script itself, so an update replaces the old bridge in a live page instead of
waiting for a reload.

Two rules keep it safe:

* **Never move a node Streamlit owns.** Streamlit reconciles the tree on the next
  run, so a node moved into another container is lost. The map controls are
  positioned with absolute positioning, not moved.
* **Never carry a height that can go stale.** A `Plotly.relayout` makes
  Streamlit re-render the chart at its original height, which resizes it again -
  a loop. Reporting the height through the URL failed in a different way: the
  browser updated the query string but the server never saw it, so the map
  stayed short for ever. The chart is therefore sized by CSS and Plotly simply
  draws into its container; `Plotly.Plots.resize` redraws it when the pane
  changes and does not make Streamlit re-render. `Plotly.restyle` is used for
  the label levels and the pulse.

The bridge draws the toolbar icons as inline SVG, scrolls the headline ticker with
a single copy of the headlines, handles the `/` and `Esc` shortcuts, switches the
label levels with the zoom, and breathes the pulse ring by restyling its marker
at 25 frames a second - which does not make Streamlit re-render anything.

## Map sync
A small script is injected through a same-origin `components.html` iframe, so it can
reach the page DOM and the parent's Plotly instance. Story cards carry `data-locality`;
a `mouseover` listener and an `IntersectionObserver` both call `Plotly.Fx.hover` on the
matching pin. Everything happens client side, so hovering and scrolling never trigger a
Streamlit rerun. Stories without coordinates, or in a locality with no pin, are ignored
without error.

## Colours
crime red, accident orange, govt_scheme blue, tourism green, civic purple, weather teal,
politics indigo, economy violet, environment teal-green, culture_sports amber, other slate.


## Scraper rules
- Check robots.txt with urllib.robotparser before fetching.
- 2 s delay between requests, User-Agent "Tapal/0.1 (portfolio project)", timeout 10 s.
- Skip a source on 403 or robots disallow and log it.
- Keep only title, snippet, link, source, published.
- Parsing code is tested on saved HTML fixtures, not live sites.

## Config (env)
NVIDIA_NIM_API_KEY
CHAT_MODEL=nvidia_nim/meta/llama-3.1-70b-instruct
DB_PATH=.cache/tapal.db  CHROMA_DIR=.cache/chroma  TAPAL_PROGRESS_DB=.cache/progress.db
BATCH_SIZE=10  TOP_K=5

## CLI commands
tapal scrape              # fetch all sources
tapal enrich              # LLM tag + summarise
tapal backfill [--all]    # re-locate articles and repair leaked summaries
tapal ask "<question>"    # routed SQL + RAG answer
tapal brief [--json]      # hook-line briefing (text or structured JSON)
tapal insights [--json]   # hotspots, category mix, source health (no LLM)
tapal progress [--reset]  # XP, level, streak, badges
tapal search "<query>"    # Chroma search
tapal index               # rebuild the vector index
tapal demo                # synthetic data + dashboard in demo mode
tapal doctor              # environment check

## Model provider abstraction
`providers.py` defines one interface, `Provider`, with three implementations:

| Provider | Transport | Chosen because |
|---|---|---|
| `lmstudio` | OpenAI Python SDK, `response_format={"type":"json_schema"}` | LM Studio is the primary local provider and speaks the OpenAI wire format |
| `ollama` | native `POST /api/chat` with `think: false` and `format: <schema>` | Ollama's `/v1` endpoint cannot disable the Liquid LFM model's chain-of-thought: the reasoning lands in a `reasoning` field and `content` stays empty, so every structured call fails. The native endpoint accepts `think: false` and works |
| `litellm` | LiteLLM `completion()` | Hosted providers such as NVIDIA NIM |

Selection is by environment only: `MODEL_PROVIDER`, `MODEL_NAME`, `MODEL_BASE_URL`,
`MODEL_API_KEY`, plus `OLLAMA_BASE_URL` / `OLLAMA_MODEL`. The values are read at call
time, so a switch needs no restart. Per-role overrides (`ENRICH_MODEL`, `ROUTER_MODEL`,
`ANSWER_MODEL`, `FALLBACK_MODEL`) are optional and empty means "use the provider
default".

`llm.py` is the facade every caller uses; `tagger.py` and `enrich.py` go through it, so
no business logic knows which backend is configured. `Provider.json_schema()` probes
structured output at runtime and reports `supported` / `valid` rather than assuming
either.

### Reasoning models
Gemma 4 is a hybrid reasoning model: left alone it spends its whole token budget on a
"Thinking Process" block and returns an empty `content`. The OpenAI-compatible provider
therefore sends `reasoning_effort=none` (configurable through
`MODEL_REASONING_EFFORT`) - Tapal never shows a chain of thought, because it would leak
the prompt into the UI. A server that rejects the parameter is retried once without it.
Ollama achieves the same thing with `think: false` on its native endpoint.

### Memory measurement
The benchmark reports two numbers per model, because one alone is misleading:
`model_memory_mb` is the weight footprint the server reports for the model (LM Studio
`/api/v1/models`, Ollama `/api/tags`), and `process_memory_mb` is the resident memory
of that server's process. On Apple Silicon an MLX model is held in unified (GPU)
memory, so the process RSS can be far smaller than the weights.

## Benchmark
`benchmark.py` evaluates candidate models against `data/bench_gold.csv`: 49 articles
whose labels were assigned by reading the title and snippet, never by a model and
never by the keyword rules (which would make the comparison circular). The labels live
in `scripts/build_bench_gold.py`, which regenerates the CSV from the article database.

Metrics: valid-JSON rate, classification accuracy, per-class and macro
precision/recall/F1, locality extraction accuracy (a locality in the same taluka counts
as a hit), "no locality" accuracy, summary factual consistency (no invented numbers or
entities), median/p95 latency, tokens per second and the serving process's resident
memory.

Results are written to `.cache/benchmarks/benchmark-<timestamp>.json`. The benchmark
reports a recommendation and never changes `MODEL_NAME`.

## Deployment
One supported mode, documented in `docs/deployment.md`: native macOS (virtualenv,
local Streamlit, local SQLite and ChromaDB, LM Studio or Ollama on the host).

Production (Render, `render.yaml`) uses Render's native Python buildpack:
`buildCommand` installs the pinned dependencies, `startCommand` launches Streamlit
bound to `0.0.0.0`, and a persistent disk mounted at `/app/.cache` keeps SQLite,
ChromaDB and the saved settings across redeploys. Model serving stays
separate: the inference endpoint comes from the environment and must be reachable from
the internet, never from `localhost`.

## Flow
scrapers -> pandas clean -> SQLite -> locate (gazetteer, then dateline) -> relevance -> LLM enrich (JSON) -> Chroma index
Filters -> parameterised SQL -> DataFrame -> group by locality -> Plotly pins on the contextual map -> click -> side panel
Question -> router -> SQL path and/or vector path -> answer with links

Dashboard:
Filters -> SQL (local stories only) -> DataFrame -> insights aggregates + localised pins -> contextual map + hook-line cards
Hover or scroll a card -> client-side bridge -> Plotly.Fx.hover on the matching pin (no rerun)
Map controls -> client-side bridge -> Plotly.relayout / Plotly.animate (no rerun)
Pin click -> session state -> re-render with the selection highlighted
Briefing -> briefing_payload() -> hook-line cards grouped by category
Inference -> provider abstraction (lmstudio | ollama | litellm) -> model id per role
Theme -> preference (System | Light | Dark) -> theme.py tokens -> CSS and the map figure

## Enrichment prompt
System: "You label Goa news headlines. Return only a JSON list, one object per input id, with keys id, category, locality, sentiment, summary. Use only the allowed values."

## Safety and ethics
- SELECT-only SQL on a read-only SQLite connection; single statement only.
- Parameterised queries for all filters, never string-formatted SQL.
- Always show source names and links. Say that summaries are AI generated.
- Scrape politely: robots.txt, delays, no full-text storage.

## Deployment
Native only: the dashboard, the database, the vector index and the CLI all run
as local processes. See docs/deployment.md for the production rules.
