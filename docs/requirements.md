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

## Non-functional
- NFR1 Retry with exponential backoff on 429 and 5xx.
- NFR2 No secrets committed; `.env` is gitignored.
- NFR3 `docker compose up` starts the dashboard.
- NFR4 Core dependencies stay light (no torch).
- NFR5 The UI shows a disclaimer: summaries are AI generated, check the source link.

## Out of scope
Google Maps or any map API, Google News, auth, full-article scraping, street-level geocoding, deployment, LoRA/Jupyter (optional Colab after the push).

## Acceptance criteria
- `tapal scrape` fetches articles from at least 2 sources.
- After `tapal enrich`, the map shows pins in at least 6 localities on the drawn Goa outline.
- Accident + North Goa + 7d shows only matching pins and articles.
- "Which taluka had the most crime news this week?" returns SQL and a table.
- `pytest` passes: place matching, dedupe, JSON validation, SQL guard, filter builder, projection, scraper parsing on saved HTML fixtures, router with a fake LLM.
- README has setup, a map screenshot, an architecture diagram and a scraping-ethics note.