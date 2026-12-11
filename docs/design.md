# Tapal (टपाल): Design

## Stack
Python 3.11, requests, BeautifulSoup4, feedparser, pandas, SQLite, Pydantic, LiteLLM, LangChain + ChromaDB (default embedder), Plotly, Streamlit, Typer, python-dotenv, pytest, Docker.

## Layout
tapal/
  pyproject.toml (entry point: tapal = tapal.cli:app)  requirements.txt
  .env.example  .gitignore  Dockerfile  docker-compose.yml  Makefile  README.md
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
    insights.py    # read-only aggregates: overview, hotspots, mix, timeline, sources, sentiment
    progress.py    # persisted XP, levels, streaks, badges (separate SQLite file)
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

## Gamification
`progress.py` keeps a JSON state blob in a `progress(key, value, updated_at)` table in its own
SQLite file (`.cache/progress.db`, overridable with `TAPAL_PROGRESS_DB`) so XP survives a
Streamlit restart. Events: `pin`, `locality`, `article`, `category`, `briefing`. Seven badges
are defined with hints; six levels gate on XP; a daily streak is derived from the visited-day
list. Every write degrades to a no-op if the file cannot be opened.

## Insights
`insights.py` answers dashboard questions with plain SQL only: `overview`, `hotspots`,
`category_mix`, `timeline` (7-day), `source_health`, `locality_board`, `sentiment_split`, and
a `dashboard_snapshot()` that returns all of them in one call. No LLM is involved.

## UI system
- One injected CSS block in `app.py` defines the whole design system: the ocean/ink palette,
  Inter + Playfair Display typography, the 3D card treatment, chips, badges, panels, the XP
  bar and the hero strip. Everything is class-driven so the app has a single source of style.
- Story cards: CSS `perspective` + `transform-style: preserve-3d`, hover lift with a 3D tilt,
  press-state reset, entrance animation, category gradient rule, hook line that slides on
  hover, and an "Active on map" tag on the selected story.
- Hero strip: live counters, a stacked category-mix bar and the top categories.
- Four tabs: Map (map + feed), Ask (SQL/RAG), Briefing (hook-line cards), Pulse (insights).
- All dynamic strings are HTML-escaped with `html.escape` before injection.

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

## Flow
scrapers -> pandas clean -> SQLite -> locate (keyword, then LLM) -> LLM enrich (JSON) -> Chroma index
Filters -> parameterised SQL -> DataFrame -> group by locality -> Plotly pins on the drawn Goa map -> click -> side panel
Question -> router -> SQL path and/or vector path -> answer with links

Dashboard:
Filters -> SQL -> DataFrame -> insights aggregates + localised pins -> immersive map + hook-line cards
Pin click / card action -> session state -> progress event -> XP, badges, streak -> re-render
Briefing -> briefing_payload() -> hook-line cards grouped by category

## Enrichment prompt
System: "You label Goa news headlines. Return only a JSON list, one object per input id, with keys id, category, locality, sentiment, summary. Use only the allowed values."

## Safety and ethics
- SELECT-only SQL on a read-only SQLite connection; single statement only.
- Parameterised queries for all filters, never string-formatted SQL.
- Always show source names and links. Say that summaries are AI generated.
- Scrape politely: robots.txt, delays, no full-text storage.

## Docker
Single image, Streamlit on 8501, volume ./.cache for the database and Chroma.