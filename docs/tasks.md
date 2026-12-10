# Tapal (टपाल): Tasks (do in order, commit after each)

- [ ] T1 Scaffold: layout, pyproject.toml, requirements.txt, config.py, data/places.json, .gitignore, .env.example, Makefile, README stub
- [ ] T2 geo.py + scripts/get_goa_geo.py + goa_fallback.json + mapview.py. Test: test_geo.py. Smoke check: render a static map of Goa with pins
- [ ] T3 scrapers (inspect each site first, prefer RSS) + places.py + store.py. Tests on saved HTML fixtures. Run a real scrape
- [ ] T4 llm.py + enrich.py (Pydantic, retry). Test: test_enrich.py with a fake LLM
- [ ] T5 app.py: map, filters, side panel, "Scrape latest" button. Run on real data
- [ ] T6 sqlqa.py + router.py + Ask box. Tests: test_guard.py, test_router.py
- [ ] T7 index.py + brief.py + cli.py (keep minimal if short on time)
- [ ] T8 Dockerfile, docker-compose.yml, README (mermaid diagram, map screenshot, example Q&A, scraping ethics note)
- [ ] T9 Run pytest, git push, add topics: goa, web-scraping, rag, litellm, nvidia-nim, plotly, news-analytics