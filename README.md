# Tapal (टपाल) - Goa's news, dispatched on a map

A map-first local news tool for Goa. See a self-drawn Goa map (Plotly, no map tiles) with news pins, filter by category/area/time, read AI summaries linked to the source, and ask questions over the news database.

## Screenshots

![The map tab: the dark map-first canvas, with the top bar, the model picker and the story feed](docs/ui_state.png)

![All categories: coloured pins on the real Goa boundary](docs/map_all.png)

![Demo mode: crime filter applied, map and feed update together](docs/map_demo.png)

![Briefing: one short hook line per story, grouped by category](docs/ui_briefing.png)

![Pulse: hotspots, category mix, source health and seven-day activity](docs/ui_pulse.png)

![The same view in light mode: pure white surfaces, the same layout](docs/ui_state_light.png)

![All categories in light mode](docs/map_all_light.png)

## Setup

Requires **Python 3.11 or 3.12** (see `.python-version`). The pinned dependency set
keeps pydantic, LiteLLM and ChromaDB mutually compatible — a newer pydantic breaks
ChromaDB 1.5, and a newer LiteLLM needs pydantic 2.11+.

```bash
git clone <repo>
cd tapal
python3.11 -m venv .venv && source .venv/bin/activate
cp .env.example .env
make install          # installs the package plus the pinned requirements
```

The dashboard, filters, briefing and insights all work without an LLM. If LiteLLM or
ChromaDB cannot be imported, Tapal says so in the UI and keeps running.

### Model providers

Tapal talks to one interface, so the inference backend is switched with environment
variables alone — no code changes.

| Provider | Transport | Notes |
|---|---|---|
| `lmstudio` | OpenAI Python SDK | **Primary local provider.** LM Studio runs natively on macOS. |
| `ollama` | Ollama native `/api/chat` | Fallback and benchmark baseline. |
| `litellm` | LiteLLM | Hosted providers such as NVIDIA NIM. |

**LM Studio (primary):**

```bash
# 1. Start LM Studio and load a model (Gemma 4 E2B is the default)
# 2. Start the local server:  lms server start
#    (or the Developer tab)  -> http://localhost:1234/v1
# 3. Copy the id from http://localhost:1234/v1/models
export MODEL_PROVIDER=lmstudio
export MODEL_NAME=google/gemma-4-e2b
export MODEL_BASE_URL=http://localhost:1234/v1
export MODEL_API_KEY=lm-studio
```

LM Studio reports model ids in `publisher/name` form, e.g. `google/gemma-4-e2b`.


**Ollama (fallback):**

```bash
ollama serve && ollama pull lfm3:1.7b
export MODEL_PROVIDER=ollama
export OLLAMA_BASE_URL=http://localhost:11434
export OLLAMA_MODEL=lfm3:1.7b
```

Put these in `.env` so they are picked up automatically.

> **Why two transports?** LM Studio speaks the OpenAI wire format and is driven with the
> OpenAI Python SDK. Ollama also speaks it, but its `/v1` endpoint cannot switch off the
> Liquid LFM model's chain-of-thought — the reasoning lands in a `reasoning` field and
> `content` stays empty, so every structured call fails. Ollama's *native* `/api/chat`
> endpoint accepts `think: false` and a JSON-Schema `format`, so that is the transport
> used for Ollama.
>
> **Reasoning models.** Gemma 4 is a hybrid reasoning model: left alone it spends its
> whole token budget on a "Thinking Process" block and returns an empty answer. Tapal
> never shows a model's chain of thought (it would leak the prompt into the UI), so
> `MODEL_REASONING_EFFORT=none` is sent by default. With it, a summary costs 12 tokens
> instead of 275. A server that does not understand the parameter is retried without it.

Structured output is **not assumed**. `tapal schema-check` probes the server and reports
whether a JSON Schema is actually honoured:

```bash
tapal providers       # health of every provider, with the models each one serves
tapal schema-check    # does each model really enforce the JSON Schema?
```

### Scrape and enrich

```bash
tapal scrape          # fetches from Navhind Times, TOI Goa, goa.gov.in (Herald/Goan logged if unreachable)
tapal backfill        # keyword location/category for stored articles
tapal enrich          # tags articles with the configured provider
tapal check-models    # verifies the provider, the model id and a JSON test call per role
```

### Dashboard

```bash
streamlit run src/tapal/app.py
# or
make run
```

Open http://localhost:8501.

The interface is a map-first news desk, in one of two strict themes:

- **Dark** — pitch black (`#000000`) background, `#0A0A0A` panels, `#1A1A1A` borders,
  `#FFFFFF` text, `#9A9A9A` muted.
- **Light** — pure white (`#FFFFFF`) background, `#F7F7F7` panels, `#E2E2E2` borders,
  `#000000` text, `#525252` muted.

The header is one clean row: wordmark, a status line, **Refresh data**, a theme icon
and a settings icon. The theme icon opens a compact **System / Light / Dark** popover;
*System* follows the operating system, so the page and the map match the device. The
choice is remembered. The provider, model, endpoint and API key live in the settings
popover and in the **Ask** tab — not in the top bar, which stays consumer-facing.

The toolbar icons are drawn from scratch as inline SVG (`currentColor`, 1.5px stroke),
not OS emoji, so they look identical on every platform and follow the theme. The
header also carries the **Refresh data** action, which runs the whole pipeline -
scrape, backfill, enrich, index - and a **Settings** popover with the provider,
model, endpoint and API key.

The map's controls - zoom in, zoom out, reset and a single **Pulse** toggle - float
over the canvas and run entirely in the browser, so exploring the map never reloads
the page. Pulse is a mild glow around the selected pin: it never moves the viewport,
so your zoom and pan stay exactly where you put them.

Under the header runs a thin headline strip with the latest stories, the newest one
marked once. It holds one copy of the headlines and is scrolled by script, so a screen
reader reads each headline once. The header line carries the corpus status instead of
repeating the headline.

The sidebar puts the filters and the Reset / Scrape actions first, then the grounded
corpus facts: story count, active sources, places covered, geocoded coverage and last
update.

### Getting around

| | |
|---|---|
| **Scroll** | The map stays anchored and only the dispatch list scrolls; the page itself does not move in the map view. The chart fills its pane at any window size. |
| **Filter** | Every active filter appears as a removable chip above the feed, with a "Showing X of Y dispatches" count. |
| **Map ↔ feed** | Hover or scroll a card and its pin lights up. Click a pin to select it and zoom in; click a taluka or district to filter by it. |
| **Labels** | Zoom out for Goa and the two districts, in for the talukas, further in for the towns and localities. |
| **Search** | Press `/` to jump to the search box, `Esc` to leave it or clear the selection. `×` clears the search. |
| **Density** | The *Compact cards* toggle drops the summary line and tightens the cards. |

Four tabs:

- **Map** — Goa in its geographic context: Maharashtra and Karnataka as muted
  neighbouring land, the Arabian Sea to the west, both districts, all twelve talukas and
  key towns. Glowing pins carry rich hover cards (place, taluka, district, story count,
  top headline). Click a pin to dispatch its stories. Above the map sit **Zoom in**,
  **Zoom out**, **Reset map** and a single **Pulse** toggle, floating transparently
  over the canvas; all four run in the browser, so the map never reloads the page.
  Pulse is a soft shimmer around the selected pin and never touches the viewport, so
  a manual zoom is never overridden.
  The labels reveal themselves as you zoom: the state at full zoom, then the two
  districts, then the twelve talukas, and finally the towns and localities when an
  area is focused. A label is a box sized to its text, so the boxes never overlap and
  never land on a pin; a crowded label is nudged aside rather than dropped, and a
  name belongs to one level only. Selecting a story zooms to it and the detailed
  names appear with it.
- **Briefing** — every story in one line each, grouped by category.
- **Pulse** — hotspots, category mix, source health, seven-day activity and sentiment.
- **Ask** — routed questions answered with SQL (with the generated query shown) and/or
  semantic search over the article index. The provider and model can be switched here,
  and a query that cannot run falls back to the search instead of failing.

**Hover or scroll the feed** and the matching pin lights up on the map. That runs
entirely in the browser, so it never interrupts with a page reload.

### Choosing the provider and model

The **⚙️ settings** popover in the header, and a compact selector in the **Ask** tab,
list every model the active provider serves. The choice is saved, so the dashboard and
the CLI always use the same model:

```bash
tapal models                      # list the provider's models and the active one
tapal models --set google/gemma-4-e2b   # save a choice from the terminal
```

The selection is stored in `.cache/settings.json` and takes precedence over
`MODEL_NAME`, which remains the fallback for a fresh machine.

### Demo mode (no LLM, no scraping)

```bash
tapal demo            # loads data/sample_articles.csv into .cache/demo.db and starts the dashboard
```

### Deployment

Tapal is a **native Python application**: no container image, no `docker compose`
file, no container anywhere in the deployment path. Docker was audited and removed —
LM Studio and Ollama are desktop and native applications that cannot run in a macOS
container, so a container would have packaged the app while its most important
dependency stayed outside.

```bash
# local
make run

# production: Render's native Python buildpack, with a persistent disk
cp render.yaml <your-repo>   # then New > Blueprint in the Render dashboard
```

See **[docs/deployment.md](docs/deployment.md)** for the full rationale, the native
macOS walkthrough, and the production rules (persistent storage, a separately hosted
inference endpoint, never `localhost`).

### CLI

```bash
tapal scrape          # scrape all sources (goa.gov.in item pages filtered to last 60 days)
tapal enrich          # tag new articles via constrained LLM classification (LM Studio by default)
tapal enrich --retry-rules --force  # re-tag all rows
tapal backfill        # keyword location/category for stored articles
tapal index           # rebuild Chroma collection from SQLite (cosine space)
tapal calibrate-rag   # probe RAG distances, suggest RAG_STRICT, write to config
tapal export-gold --n 120   # stratified sample to .cache/gold.csv for manual labeling
tapal eval-tagger --gold .cache/gold.csv   # per-method accuracy + precision/recall
tapal debug-tag --n 10  # print prompt, raw output, parsed label per article
tapal ask "Which taluka had the most crime news this week?"
tapal brief --lang en # grouped by category, one hook line per story (English only)
tapal brief --json   # the same briefing as structured JSON
tapal insights       # hotspots, category mix, source health (no LLM)
tapal search "<text>" --debug   # raw distances, threshold, embedder, metric
tapal check-models    # verify the provider, the model id and a JSON call per role
tapal providers       # health of every provider and the models each one serves
tapal models          # list the provider's models and the active one
tapal models --set google/gemma-4-e2b   # save the active model
tapal schema-check    # probe whether each model really honours a JSON Schema
tapal bench --model lmstudio:google/gemma-4-e2b --model ollama:lfm3:1.7b
tapal demo            # demo mode with synthetic data
tapal reset --yes     # delete .cache/tapal.db, .cache/chroma and .cache/settings.json
tapal doctor          # database/index/settings health summary
```

## Benchmarking models

`tapal bench` compares candidate models on the same curated dataset and writes
structured JSON results.

```bash
tapal bench \
  --model lmstudio:google/gemma-4-e2b \
  --model ollama:lfm3:1.7b \
  --baseline lfm3:1.7b
```

Measured on the 49 curated articles (Apple Silicon, MLX 4-bit for Gemma):

| model | valid JSON | accuracy | macro F1 | locality | no-locality | summary consistency | p50 | tok/s | weights |
|---|---|---|---|---|---|---|---|---|---|
| `google/gemma-4-e2b` (LM Studio) | 100% | 71.4% | 49.7% | 59.1% | **77.8%** | 85.7% | 0.49 s | 28.7 | 4170 MB |
| `lfm3:1.7b` (Ollama) | 100% | 71.4% | **53.3%** | **68.2%** | 63.0% | **90.1%** | 0.53 s | **35.9** | 1604 MB |

Gemma matches LFM on classification accuracy, is clearly better at recognising that a
story has no Goa locality (77.8% vs 63.0%), and loses on macro F1, locality extraction,
summary consistency and raw speed. The verdict is advisory — nothing is switched
automatically.

Metrics per model:

| Metric | Meaning |
|---|---|
| `valid_json_rate` | did the answer parse as the requested shape? |
| `accuracy`, `precision`, `recall`, `F1` | category against the curated label, per class and macro |
| `locality_accuracy` | the right Goa locality was extracted |
| `no_locality_accuracy` | stories with no Goa locality were not given one |
| `summary_consistency` | the summary invents no number or entity that the source lacks |
| `latency_median_s`, `latency_p95_s` | seconds per call |
| `tokens_per_second` | generation speed |
| `server_memory_mb` | resident memory of the serving process |

**Ground truth is genuinely curated.** `data/bench_gold.csv` holds 49 articles whose
labels were assigned by reading the title and snippet — not by a model and not by the
keyword rules (which would make the comparison circular). The labels live in
`scripts/build_bench_gold.py`, which regenerates the CSV from the article database.

Results are written to `.cache/benchmarks/benchmark-<timestamp>.json` (plus
`benchmark-latest.json`).

> **The benchmark never switches the model.** It reports a recommendation; changing
> `MODEL_NAME` is a manual decision. Until a candidate shows a real improvement, the
> current model stays.

## Architecture

```
scrapers ──▶ pandas clean ──▶ SQLite ──▶ gazetteer + dateline ──▶ relevance
                 │               │                                         │
                 │               ├──▶ provider layer (LM Studio / Ollama / LiteLLM)
                 │               │         category · sentiment · summary
                 │               ├──▶ Chroma (title + snippet)
                 │               └──▶ mapview ──▶ Streamlit dashboard
                 │                              ▲                  │
                 │                              └──── hover/scroll ─┘
                 └──▶ dedupe by link and title
```

| Stage | What happens |
|---|---|
| Scrapers | Navhind Times, TOI Goa, goa.gov.in (Herald/Goan logged if unreachable) |
| Clean | pandas, dedupe by link and near-duplicate title |
| SQLite | the article store; the source of truth |
| Gazetteer | locality from a place, a dateline or a landmark; off-topic wire copy is tagged |
| Provider layer | one model call per job: category, sentiment, summary |
| Chroma | vectors for the semantic side of Ask |
| Mapview | Plotly: Goa in context - sea, districts, talukas, pins |
| Dashboard | header, headline strip, filters, dispatch feed, Ask |

```mermaid
flowchart LR
    S[Scrapers] --> P[Pandas clean]
    P --> DB[(SQLite)]
    DB --> L[Gazetteer + relevance]
    L --> V[Provider layer]
    V --> C[(Chroma)]
    DB --> M[Mapview]
    M --> A[Streamlit dashboard]
    A --> R[Router: SQL / RAG]
    R --> DB
    R --> C
    A -. hover / scroll .-> M
```

### How the map is drawn

Every polygon comes from the public boundary GeoJSON in `data/` - no map tiles and no
external map service:

| Layer | Source |
|---|---|
| Goa landmass | `data/goa_state.geojson` |
| North Goa / South Goa | `data/goa_districts.geojson` |
| 12 talukas | `data/goa_talukas.geojson` |
| Maharashtra, Karnataka | `data/goa_context_states.geojson` (clipped to the map window by `scripts/get_context_states.py`) |

The sea is the map's background; the neighbouring states are drawn as muted context so
the coastline reads properly. The category legend is rendered **outside** the map, so it
can never cover the water. One label engine places every district, taluka, town and
story locality, so no place is labelled twice and no two labels overlap; coincident
pins are spread apart so none hides another.

## Finding Goa in a story

Two things decide whether a story belongs on the map.

**Geocoding.** `data/places.json` holds **100 curated places** - towns, beaches, the
twelve talukas, both districts, constituencies and landmarks such as Mandovi Bridge,
the Goa Assembly, Fatorda, Mollem, Sancoale, Santa Cruz, Aldona and Surla - and
`data/places_villages.json` adds **362 villages**, for **419** places in all. A dateline such as
`NT Reporter Panaji` resolves to its place when the text names no other location,
because the newsroom's dateline is a statement of where the story happened.

**Relevance.** Goan portals republish national and international wire copy. `tapal
relevance` separates it: a story is local when it names a Goa place, carries a Goan
marker, or comes from a Goa outlet and names no other region. Everything else is
tagged off-topic and kept out of the ticker, the map and the local feed.

Measured on the live corpus (60 articles):

| | before | after |
|---|---|---|
| Stories pinned to a locality | 15 (25%) | **36 (60%)** |
| Off-topic wire stories separated | 0 | **11** |
| Local stories | 60 | **49** |

A dispatch naming a role whose office is in Panaji (the Deputy Collector, the Chief
Electoral Officer) resolves there too. What remains statewide is genuinely statewide:
the Assembly, the budget and the electoral roll.

Run `tapal backfill --all` to re-resolve the locality and relevance of every stored
article.

## Bring your own model

The active backend and model come from the environment, never from hardcoded
strings:

| Variable | Default | Meaning |
|---|---|---|
| `MODEL_PROVIDER` | `lmstudio` | `lmstudio`, `ollama` or `litellm` |
| `MODEL_NAME` | `google/gemma-4-e2b` | the model id the server serves |
| `MODEL_BASE_URL` | `http://localhost:1234/v1` | LM Studio's OpenAI-compatible endpoint |
| `MODEL_API_KEY` | `lm-studio` | required by the OpenAI SDK, never checked remotely |
| `MODEL_REASONING_EFFORT` | `none` | `none` switches off a reasoning model's chain of thought |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama's endpoint (the fallback provider) |
| `OLLAMA_MODEL` | `lfm3:1.7b` | Ollama's model tag (the benchmark baseline) |
| `ENRICH_MODEL`, `ROUTER_MODEL`, `ANSWER_MODEL`, `FALLBACK_MODEL` | *empty* | per-role overrides; empty means "use the provider's default model" |

So with the defaults, Tapal talks to LM Studio and uses `google/gemma-4-e2b` for every
role. To switch to Ollama, set `MODEL_PROVIDER=ollama` and `MODEL_NAME=lfm3:1.7b` - or
just pick the model in the dashboard, which is remembered.

To use NVIDIA NIM or any other LiteLLM provider, set `MODEL_PROVIDER=litellm` and a
LiteLLM model string (e.g. `nvidia_nim/meta/llama-3.1-70b-instruct`), then provide
`NVIDIA_NIM_API_KEY`. The NVIDIA key is only used when the model string starts with
`nvidia_nim/`; the local providers need no key.

### Tagging honesty (measured)

Enrichment uses a constrained single-label classifier: the model is called with a JSON
Schema (`response_format` for LM Studio, `format` for Ollama) and few-shot real chat turns,
temperature 0. The parser accepts only an exact allowed category word and rejects echoes
and multi-label output; anything else falls back to keyword rules, so no article is ever
left untagged. `tapal enrich --retry-rules --force` re-tags rule-labelled rows;
`tapal debug-tag --n 10` prints the exact prompt, raw model output and parsed label so you
can verify the valid-label rate yourself.

Measured on the curated benchmark set, `google/gemma-4-e2b` on LM Studio returns a valid
label for **100%** of items, with 71.4% classification accuracy against the curated labels.

The benchmark set in `data/bench_gold.csv` holds 49 articles whose labels were assigned
by reading the title and snippet — not by a model and not by the keyword rules, which would
make the comparison circular. `tapal bench` reports accuracy, per-class precision/recall,
locality extraction, summary consistency, latency, tokens per second and memory for every
candidate model. `tapal export-gold` / `tapal eval-tagger` remain for the rules-versus-LLM
comparison against a spot-checked draft set.

`tapal calibrate-rag` measures expected-hit vs best-wrong-hit distances over demo probes
(`data/rag_probes.json`) and suggests `RAG_STRICT`. Both thresholds live in config.py:
`RAG_STRICT` (0.45) and `RAG_LOOSE` (0.70). A hit is accepted if cosine distance ≤ `RAG_STRICT`,
or distance ≤ `RAG_LOOSE` AND at least one query content word appears as a whole word in the
hit's title/snippet. The Chroma collection uses cosine space (`{"hnsw:space": "cosine"}`).

**Honest caveat:** small local models (e.g. LFM 1.7B) produce weaker JSON, SQL and classification
than large models. Tapal is defensive: constrained decoding + rule fallback for tags, SQL templates
with one repair retry (guard-rejected SQL is shown with its reason), and keyword routing as the
primary Ask path for obvious questions. SQL generation never mutates data (read-only, parameterised).

### Ask path

- Deterministic SQL templates run first (top-N by group, count by category, sentiment by category,
  latest N for a locality, category + taluka). When a template matches, the keyword/RAG fallback
  is not also run (no duplicate rows).
- Otherwise the LLM generates SQL with schema + allowed values + few-shot examples and one repair
  retry; guard failures print the generated SQL and the reason.
- RAG searches Chroma (cosine) with `RAG_STRICT`/`RAG_LOOSE`; hits above both thresholds are
  dropped unless a query content word matches whole-word in title/snippet (hybrid vector +
  keyword). If the vector collection is empty, unreachable, or returns nothing above threshold,
  a whole-word keyword fallback on title+snippet runs and hits are labelled `vector`/`keyword`.
  When nothing matches: "no relevant articles".

## Example Q&A

- Q: "Which taluka had the most crime news this week?"
  A: SQL path returns `SELECT taluka, COUNT(*) ... WHERE category='crime' ... GROUP BY taluka ORDER BY COUNT(*) DESC` plus a result table.
- Q: "Panaji tourism stories"
  A: RAG path searches title + snippet in Chroma and returns matching articles with links.

## Scraping ethics

- `robots.txt` is checked before each fetch (`urllib.robotparser`). A `403`/`404` robots policy is logged and fetching proceeds politely; an explicit `Disallow` skips the source.
- 2 second delay between requests, User-Agent `Tapal/0.1 (portfolio project)`, 10s timeouts, exponential backoff on 429/5xx.
- Only title, snippet, link, source, and published date are stored -- never full articles.
- goa.gov.in item pages are fetched and the real publish date parsed; only items from the last 60 days are kept (undatable/older items are dropped and logged).
- One source failure never stops the run; blocked sources are dropped and logged (e.g. The Goan could not be resolved during build).
- No Google Maps, no Google News, no folium, no map tile services, no paid or keyed news APIs. The map is drawn by us from public Goa boundary data (Census 2011 via datta07/INDIAN-SHAPEFILES; see data attribution below).
- `NVIDIA_NIM_API_KEY` is optional: it is only used when the provider is `litellm` and the model string starts with `nvidia_nim/`. The local providers (LM Studio, Ollama) need no key. Loaded from `.env` via python-dotenv and never committed; `.env` is gitignored.
- AI summaries are generated by an LLM and may be inaccurate -- the UI shows a disclaimer and always links to the source.

## Data attribution

Boundary files (`data/goa_state.geojson`, `data/goa_districts.geojson`, `data/goa_talukas.geojson`) are Census 2011 administrative boundaries for Goa, mirrored from datta07/INDIAN-SHAPEFILES. Please check that repository for its license before redistributing.

## Stack

Python 3.11/3.12, requests, BeautifulSoup4, feedparser, pandas, SQLite, Pydantic, LiteLLM,
OpenAI SDK, ChromaDB, Plotly, Streamlit, Typer, python-dotenv, pytest.

No container runtime is used or needed: the dashboard, the database, the vector index
and the CLI all run natively.

### Dependency pins and why they exist

| Pin | Reason |
|-----|--------|
| `pydantic>=2.0,<2.11` | ChromaDB 1.5 imports `BaseSettings` from pydantic; pydantic moved it to `pydantic-settings` in 2.11. |
| `litellm>=1.60,<1.64` | Newer LiteLLM uses `typing_extensions.ReadOnly`, which pydantic 2.10 cannot model. |
| `chromadb>=0.6,<1.6` | The on-disk index format is version specific. |

The vector index is only a cache of the SQLite article table: if the Chroma directory was
written by an incompatible version, Tapal detects it, discards it and rebuilds it
automatically instead of failing.
