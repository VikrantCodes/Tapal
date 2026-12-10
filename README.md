# Tapal (टपाल) - Goa's news, dispatched on a map

A map-first local news tool for Goa. See a self-drawn Goa map (Plotly, no map tiles) with news pins, filter by category/area/time, read AI summaries linked to the source, and ask questions over the news database.

## Screenshots

![Demo mode: crime filter, side panel open](docs/map_demo.png)

![All categories: coloured pins on the real Goa boundary](docs/map_all.png)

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
tapal scrape          # scrape all sources
tapal enrich          # enrich new articles via LiteLLM (local Ollama by default)
tapal backfill        # keyword location/category for stored articles
tapal index           # rebuild Chroma collection from SQLite
tapal ask "Which taluka had the most crime news this week?"
tapal brief --lang en # grouped by category, with links (--lang en|hi|mr)
tapal check-models    # verify Ollama reachability and model tag
tapal demo            # demo mode with synthetic data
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

Ollama is the default LLM provider. The model strings come from env (never hardcoded): `ENRICH_MODEL`, `ROUTER_MODEL`, `ANSWER_MODEL`, `FALLBACK_MODEL`, all defaulting to `ollama_chat/lfm3:1.7b` (Liquid LFM), and `OLLAMA_API_BASE=http://localhost:11434`.

To use NVIDIA NIM or any other LiteLLM provider, set the model env vars to a LiteLLM model string (e.g. `nvidia_nim/meta/llama-3.1-70b-instruct`) and provide `NVIDIA_NIM_API_KEY`. Commented NIM examples are in `.env.example`. The NVIDIA key is only used when a model string starts with `nvidia_nim/`; Ollama needs no key.

**Honest caveat:** small local models (e.g. LFM 1.7B) produce weaker JSON and SQL than large models. Tapal is defensive about this: enrichment validates output with Pydantic, retries invalid JSON once, splits failing batches into single-article calls, and finally falls back to rule-based categorisation plus a template summary so no article is ever left untagged. SQL generation retries once on guard/SQLite errors and reports failure in the UI instead of crashing. Router uses keyword rules as the primary path for obvious questions.

## Example Q&A

- Q: "Which taluka had the most crime news this week?"
  A: SQL path returns `SELECT taluka, COUNT(*) ... WHERE category='crime' ... GROUP BY taluka ORDER BY COUNT(*) DESC` plus a result table.
- Q: "Panaji tourism stories"
  A: RAG path searches title + snippet in Chroma and returns matching articles with links.

## Scraping ethics

- `robots.txt` is checked before each fetch (`urllib.robotparser`). A `403`/`404` robots policy is logged and fetching proceeds politely; an explicit `Disallow` skips the source.
- 2 second delay between requests, User-Agent `Tapal/0.1 (portfolio project)`, 10s timeouts, exponential backoff on 429/5xx.
- Only title, snippet, link, source, and published date are stored -- never full articles.
- One source failure never stops the run; blocked sources are dropped and logged (e.g. The Goan could not be resolved during build).
- No Google Maps, no Google News, no folium, no map tile services, no paid or keyed news APIs. The map is drawn by us from public Goa boundary data (Census 2011 via datta07/INDIAN-SHAPEFILES; see data attribution below).
- `NVIDIA_NIM_API_KEY` is optional: only used if a model string starts with `nvidia_nim/`; otherwise Ollama (no key) is used. Loaded from `.env` via python-dotenv and never committed; `.env` is gitignored.
- AI summaries are generated by an LLM and may be inaccurate -- the UI shows a disclaimer and always links to the source.

## Data attribution

Boundary files (`data/goa_state.geojson`, `data/goa_districts.geojson`, `data/goa_talukas.geojson`) are Census 2011 administrative boundaries for Goa, mirrored from datta07/INDIAN-SHAPEFILES. Please check that repository for its license before redistributing.

## Stack

Python 3.11, requests, BeautifulSoup4, feedparser, pandas, SQLite, Pydantic, LiteLLM, LangChain + ChromaDB, Plotly, Streamlit, Typer, python-dotenv, pytest, Docker.
