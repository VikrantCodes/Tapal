# Tapal (टपाल) - Goa's news, dispatched on a map

A map-first local news tool for Goa. See a self-drawn Goa map (Plotly, no map tiles) with news pins, filter by category/area/time, read AI summaries linked to the source, and ask questions over the news database.

## Screenshots

![Demo mode: crime filter, side panel open](docs/map_demo.png)

![All categories: coloured pins on the real Goa boundary](docs/map_all.png)

![Map tab: state outline, taluka polygons, locality pins](docs/ui_state.png)

![Taluka zoom: village polygons of the selected taluka](docs/ui_taluka.png)

![Village zoom: highlighted village polygon](docs/ui_village.png)

## Setup

```bash
git clone <repo>
cd tapal
cp .env.example .env
# Ollama is the default LLM provider. Start Ollama and pull the model:
#   ollama serve
#   ollama pull lfm3:1.7b   # Liquid LFM (default OLLAMA_TAG)
# Edit .env if you want a different model or NVIDIA NIM instead.
make install          # or: pip install -e . && pip install -r requirements.txt
pip install -r requirements-dev.txt   # playwright (dev)
```

### Scrape and enrich

```bash
tapal scrape          # fetches from Navhind Times, TOI Goa, goa.gov.in (Herald/Goan logged if unreachable)
tapal backfill        # keyword location/category for stored articles
tapal enrich          # tags articles via LiteLLM -> local Ollama (needs Ollama running)
tapal check-models    # verifies Ollama + model tag + a JSON test call per role
```

### Dashboard

```bash
streamlit run src/tapal/app.py
# or
make run
```

Open http://localhost:8501. Use the sidebar filters (category, district, taluka, sentiment, time range) and click pins on the map. The side panel shows articles for the selected locality; Goa-wide articles appear in a separate list. Click "Scrape latest" to re-run all scrapers, enrich new articles, and refresh the map.

### Demo mode (no LLM, no scraping)

```bash
tapal demo            # loads data/sample_articles.csv into .cache/demo.db and starts the dashboard
```

### With Docker

```bash
# add NVIDIA_NIM_API_KEY to .env if using NIM; Ollama runs on the host
make docker-up
# or
docker compose up
```

The dashboard is available on http://localhost:8501. `.cache` is mounted so the SQLite database and Chroma index persist across restarts.

### CLI

```bash
tapal scrape          # scrape all sources (goa.gov.in item pages filtered to last 60 days)
tapal enrich          # tag new articles via constrained LLM classification (local Ollama by default)
tapal enrich --retry-rules --force  # re-tag all rows
tapal backfill        # keyword location/category for stored articles
tapal index           # rebuild Chroma collection from SQLite (cosine space)
tapal calibrate-rag   # probe RAG distances, suggest RAG_STRICT, write to config
tapal export-gold --n 120   # stratified sample to .cache/gold.csv for manual labeling
tapal eval-tagger --gold .cache/gold.csv   # per-method accuracy + precision/recall
tapal debug-tag --n 10  # print prompt, raw output, parsed label per article
tapal ask "Which taluka had the most crime news this week?"
tapal brief --lang en # grouped by category, with links (English only)
tapal search "<text>" --debug   # raw distances, threshold, embedder, metric
tapal check-models    # verify Ollama reachability and model tag
tapal demo            # demo mode with synthetic data
tapal reset --yes     # delete .cache/tapal.db and .cache/chroma
tapal doctor          # database/index health summary
```

## Architecture

```mermaid
flowchart LR
    S[Scrapers<br/>Navhind Times, TOI Goa,<br/>goa.gov.in] --> P[Pandas<br/>clean + dedupe]
    P --> DB[(SQLite<br/>articles)]
    DB --> L[LiteLLM -> Ollama<br/>category, locality,<br/>sentiment, summary]
    L --> C[(Chroma<br/>title + snippet)]
    DB --> M[Mapview<br/>Plotly: drawn Goa<br/>outline + pins]
    M --> A[App: Streamlit<br/>filters, side panel,<br/>Ask box]
    A --> R[Router: SQL / RAG / both]
    R --> DB
    R --> C
```

## Bring your own model

Ollama is the default LLM provider. The model strings come from env (never hardcoded):
`ENRICH_MODEL`, `ROUTER_MODEL`, `ANSWER_MODEL`, `FALLBACK_MODEL`, all defaulting to
`ollama_chat/lfm3:1.7b` (Liquid LFM), and `OLLAMA_API_BASE=http://localhost:11434`.

To use NVIDIA NIM or any other LiteLLM provider, set the model env vars to a LiteLLM model string
(e.g. `nvidia_nim/meta/llama-3.1-70b-instruct`) and provide `NVIDIA_NIM_API_KEY`. Commented NIM
examples are in `.env.example`. The NVIDIA key is only used when a model string starts with
`nvidia_nim/`; Ollama needs no key.

### Tagging honesty (measured)

Enrichment uses a constrained single-label classifier: the model is called with a JSON-schema
`response_format` (forwarded to Ollama's `format`) and few-shot real chat turns, temperature 0,
max 16 tokens. The parser accepts only an exact allowed category word (≤5 words, rejects echoes
and multi-label output); anything else falls back to keyword rules, so no article is ever left
untagged. `tapal enrich --retry-rules --force` re-tags rule-labelled rows; `tapal debug-tag --n 10`
prints the exact prompt, raw model output and parsed label so you can verify the valid-label rate
yourself. With the default `lfm3:1.7b` the valid-label rate is 0% on this hardware, so Tapal runs
in rules-first mode for tagging (all articles tagged by keyword rules).

Run `tapal export-gold --n 120` then `tapal eval-tagger --gold .cache/gold.csv` for per-method
accuracy and per-class precision/recall (rules vs LLM vs an optional second model) against
assistant-drafted gold rows — rules are never used as ground truth. The gold set is
assistant-drafted from title/snippet (rule-based judgment as a starting point) and spot-checked,
not independently human-labelled; see `.cache/gold.csv` (gitignored).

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
- `NVIDIA_NIM_API_KEY` is optional: only used if a model string starts with `nvidia_nim/`; otherwise Ollama (no key) is used. Loaded from `.env` via python-dotenv and never committed; `.env` is gitignored.
- AI summaries are generated by an LLM and may be inaccurate -- the UI shows a disclaimer and always links to the source.

## Data attribution

Boundary files (`data/goa_state.geojson`, `data/goa_districts.geojson`, `data/goa_talukas.geojson`) are Census 2011 administrative boundaries for Goa, mirrored from datta07/INDIAN-SHAPEFILES. Please check that repository for its license before redistributing.

## Stack

Python 3.11, requests, BeautifulSoup4, feedparser, pandas, SQLite, Pydantic, LiteLLM, ChromaDB,
Plotly, Streamlit, Typer, python-dotenv, pytest, Docker.
