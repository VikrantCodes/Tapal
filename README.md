# Tapal (टपाल) - Goa's news, dispatched on a map

A map-first local news tool for Goa. See a self-drawn Goa map with news pins, filter by category/area/time, and read AI summaries linked to the source.

## Setup

```bash
git clone <repo>
cd tapal
cp .env.example .env
# Add your NVIDIA_NIM_API_KEY to .env
make install
```

## Run

```bash
# Scrape Goan news sources and enrich with AI tags
tapal scrape
tapal enrich

# Dashboard
streamlit run src/tapal/app.py
# or
make run
# or with Docker
make docker-up

# CLI
tapal ask "Which taluka had the most crime news this week?"
tapal brief --lang en
```

## Architecture

```mermaid
flowchart LR
    S[Scrapers: Herald, The Goan, Navhind, TOI Goa, goa.gov.in] --> P[Pandas: clean + dedupe]
    P --> DB[(SQLite: articles)]
    DB --> L[LiteLLM -> NVIDIA NIM: category, locality, sentiment, summary]
    L --> C[(Chroma: title + snippet)]
    DB --> M[Mapview: Plotly Goa outline + pins]
    M --> A[App: Streamlit filters, side panel, Ask box]
    A --> R[Router: SQL / RAG / both]
    R --> DB
    R --> C
```

## Map screenshot

![Goa map with news pins](docs/map_screenshot.png)

## Example Q&A

- Q: "Which taluka had the most crime news this week?" -> SQL + result table.
- Q: "Panaji tourism stories" -> RAG over title + snippet.

## Scraping ethics

- robots.txt checked before each fetch (urllib.robotparser).
- 2 second delay between requests; User-Agent "Tapal/0.1 (portfolio project)"; 10s timeouts.
- Only title, snippet, link, source, published stored - never full articles.
- One failure never stops the run; blocked sources are dropped and logged.
- No Google services, no map tile services, no paid or keyed news APIs.
