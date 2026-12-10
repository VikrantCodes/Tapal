# Tapal (टपाल): Design

## Stack
Python 3.11, requests, BeautifulSoup4, feedparser, pandas, SQLite, Pydantic, LiteLLM, LangChain + ChromaDB (default embedder), Plotly, Streamlit, Typer, python-dotenv, pytest, Docker.

## Layout
tapal/
  pyproject.toml (entry point: tapal = tapal.cli:app)  requirements.txt
  .env.example  .gitignore  Dockerfile  docker-compose.yml  Makefile  README.md
  docs/ (requirements.md, design.md, tasks.md)
  data/ places.json  goa.geojson  goa_fallback.json
  scripts/ get_goa_geo.py  daily.sh
  src/tapal/
    config.py      # env, categories, colours, sources list, thresholds
    geo.py         # load geojson or fallback, project lon/lat, bounds
    places.py      # load places.json, match_place(text)
    scrapers/      # base.py (robots check, delay, headers), herald.py, thegoan.py, navhind.py, toi_goa.py, govgoa.py
    store.py       # clean, dedupe, SQLite, parameterised filter builder
    llm.py         # LiteLLM wrapper, retry, JSON helper
    enrich.py      # batch tagging + Pydantic schema
    index.py       # Chroma add / search
    sqlqa.py       # schema prompt, SELECT guard, run read-only
    router.py      # sql | rag | both
    brief.py       # multilingual briefing
    mapview.py     # Plotly figure: polygons + pins
    cli.py  app.py
  tests/ fixtures/*.html  test_scrapers.py test_places.py test_store.py test_filters.py test_geo.py test_enrich.py test_guard.py test_router.py

## Map drawing
- Equirectangular projection: x = lon * cos(15.4 deg), y = lat, so Goa is not stretched.
- Plotly figure with a blank layout: no axes, no grid, sea background #dbeafe, scaleanchor to keep aspect ratio.
- GeoJSON polygons drawn as filled scatter traces (land #f5f1e6, border #888).
- Pins are one marker trace: size ~ sqrt(count), colour by dominant category, hover text with the top 3 headlines.
- Selection via st.plotly_chart(on_select="rerun").

## Colours
crime red, accident orange, govt_scheme blue, tourism green, civic purple, weather teal, politics grey, other black.

## Scraper rules
- Check robots.txt with urllib.robotparser before fetching.
- 2 s delay between requests, User-Agent "Tapal/0.1 (portfolio project)", timeout 10 s.
- Skip a source on 403 or robots disallow and log it.
- Keep only title, snippet, link, source, published.
- Parsing code is tested on saved HTML fixtures, not live sites.

## Config (env)
NVIDIA_NIM_API_KEY
CHAT_MODEL=nvidia_nim/meta/llama-3.1-70b-instruct
DB_PATH=.cache/tapal.db  CHROMA_DIR=.cache/chroma
BATCH_SIZE=10  TOP_K=5

## Flow
scrapers -> pandas clean -> SQLite -> locate (keyword, then LLM) -> LLM enrich (JSON) -> Chroma index
Filters -> parameterised SQL -> DataFrame -> group by locality -> Plotly pins on the drawn Goa map -> click -> side panel
Question -> router -> SQL path and/or vector path -> answer with links

## Enrichment prompt
System: "You label Goa news headlines. Return only a JSON list, one object per input id, with keys id, category, locality, sentiment, summary. Use only the allowed values."

## Safety and ethics
- SELECT-only SQL on a read-only SQLite connection; single statement only.
- Parameterised queries for all filters, never string-formatted SQL.
- Always show source names and links. Say that summaries are AI generated.
- Scrape politely: robots.txt, delays, no full-text storage.

## Docker
Single image, Streamlit on 8501, volume ./.cache for the database and Chroma.