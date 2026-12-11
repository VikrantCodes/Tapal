"""Tapal Streamlit app: drawn Goa map, filters, side panel, scrape latest."""

from __future__ import annotations

from collections import Counter

import streamlit as st

from tapal.config import CATEGORIES, SENTIMENTS, CATEGORY_COLOURS, DEMO_MODE, OLLAMA_API_BASE
from tapal.store import get_articles, distinct
from tapal.places import load_places, place_by_name
from tapal.mapview import goa_map_figure, empty_figure
from tapal.scrapers import run_all
from tapal.enrich import enrich
from tapal import sqlqa, router, index
from tapal.llm import ollama_reachable

DISCLAIMER = ("Summaries are AI generated and may be inaccurate. "
              "Always check the source link before acting on any news.")

st.set_page_config(page_title="Tapal - Goa's news, dispatched on a map", layout="wide")

TIME_OPTIONS = [("All time", None), ("Last 24h", "24h"), ("Last 7 days", "7d"), ("Last 30 days", "30d")]


def _init_state() -> None:
    defaults = {
        "category": [],
        "district": [],
        "taluka": [],
        "sentiment": [],
        "time_range": None,
        "search": "",
        "selected_locality": None,
    }
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)


def _locality_stats(df, places):
    stats = {}
    for loc, g in df.groupby("locality"):
        loc = loc or "Goa-wide"
        cats = [c for c in g["category"].dropna() if c in CATEGORY_COLOURS]
        dominant = Counter(cats).most_common(1)[0][0] if cats else "other"
        headlines = [t for t in g["title"].dropna().head(6)]
        stats[loc] = {
            "n": len(g),
            "category": dominant,
            "colour": CATEGORY_COLOURS.get(dominant, "#000000"),
            "hover": "<br>".join(f"\u2022 {h}" for h in headlines[:3]) or "No headlines",
        }
    return stats


def _run_scrape() -> None:
    with st.spinner("Scraping Goan news sources..."):
        try:
            articles = run_all(limit=12)
            from tapal.store import clean_and_store
            inserted = clean_and_store(articles)
            try:
                tagged = enrich()
            except Exception as exc:  # noqa: BLE001
                st.warning(f"Enrichment skipped (LLM unavailable): {exc}")
                tagged = 0
            st.success(f"Scrape done: {len(articles)} fetched, {inserted} new, {tagged} enriched.")
        except Exception as exc:  # noqa: BLE001
            st.error(f"Scrape failed: {exc}")
    st.rerun()


def main() -> None:
    _init_state()
    # Shareable filtered views via URL (?category=crime&locality=Bicholim).
    qp = st.query_params
    if qp.get("category") and not st.session_state.category:
        st.session_state.category = [qp.get("category")]
    if qp.get("locality") and st.session_state.selected_locality is None:
        st.session_state.selected_locality = qp.get("locality")
    places = load_places()

    st.title("Tapal (टपाल) - Goa's news, dispatched on a map")
    st.caption(DISCLAIMER)
    if DEMO_MODE:
        st.info("Demo mode — synthetic sample data, scraping disabled, LLM may be unavailable.")

    with st.sidebar:
        st.header("Filters")
        cats = distinct(column="category")
        dists = distinct(column="district")
        talukas = sorted({p["taluka"] for p in places})
        st.multiselect("Category", options=[c for c in CATEGORIES if c in cats],
                       key="category", default=st.session_state.category)
        st.multiselect("District", options=dists, key="district")
        st.multiselect("Taluka", options=talukas, key="taluka")
        st.multiselect("Sentiment", options=SENTIMENTS, format_func=lambda s: { -1: "Negative", 0: "Neutral", 1: "Positive" }[s], key="sentiment")
        st.selectbox("Time range", options=[o[0] for o in TIME_OPTIONS],
                     index=[o[1] for o in TIME_OPTIONS].index(st.session_state.time_range) if st.session_state.time_range in [o[1] for o in TIME_OPTIONS] else 0,
                     key="time_range_label")
        st.session_state.time_range = dict(TIME_OPTIONS)[st.session_state.time_range_label]
        st.text_input("Search", key="search")
        st.divider()
        scrape_disabled = DEMO_MODE
        if st.button("Scrape latest", type="primary", use_container_width=True, disabled=scrape_disabled):
            _run_scrape()
        if scrape_disabled:
            st.caption("Scrape latest is disabled in demo mode.")

    # Map the labels back to values
    time_range = st.session_state.time_range
    category = st.session_state.category or None
    district = st.session_state.district or None
    taluka = st.session_state.taluka or None
    sentiment = st.session_state.sentiment or None
    search = st.session_state.search or None

    df = get_articles(category=category, district=district, taluka=taluka,
                      sentiment=sentiment, time_range=time_range, search=search)

    stats = _locality_stats(df, places)
    pin_locs = [l for l, s in stats.items() if l != "Goa-wide" and s["n"] > 0]

    place_counts = {l: stats[l]["n"] for l in pin_locs}
    place_colour = {l: stats[l]["colour"] for l in pin_locs}
    place_hover = {l: stats[l]["hover"] for l in pin_locs}
    place_lat = {l: place_by_name(l, places)["lat"] for l in pin_locs}
    place_lon = {l: place_by_name(l, places)["lon"] for l in pin_locs}

    # Taluka-level aggregates for taluka polygons + optional highlight.
    taluka_df = df[df["taluka"].notna()]
    taluka_counts: dict[str, int] = {}
    taluka_colour: dict[str, str] = {}
    if not taluka_df.empty:
        for tk, g in taluka_df.groupby("taluka"):
            cats = [c for c in g["category"].dropna() if c in CATEGORY_COLOURS]
            dominant = Counter(cats).most_common(1)[0][0] if cats else "other"
            taluka_counts[tk] = len(g)
            taluka_colour[tk] = CATEGORY_COLOURS.get(dominant, "#000000")
    highlighted_taluka = st.session_state.taluka[0] if st.session_state.taluka else None

    map_col, panel_col = st.columns([3, 2], vertical_alignment="top")
    with map_col:
        st.subheader("Goa map")
        if pin_locs:
            fig = goa_map_figure(taluka_counts, taluka_colour,
                                 place_counts, place_colour, place_hover,
                                 place_lat, place_lon, highlighted_taluka)
        else:
            fig = empty_figure()
        event = st.plotly_chart(fig, on_select="rerun", key="goamap", selection_mode="points")
        if event and event.selection:
            pts = event.selection.get("points", [])
            if pts:
                cd = pts[0].get("customdata")
                loc = cd[0] if isinstance(cd, (list, tuple)) else cd
                if loc:
                    st.session_state.selected_locality = loc

    with panel_col:
        selected = st.session_state.selected_locality
        if selected:
            st.subheader(f"\U0001F4CC {selected}")
            sub = df[df["locality"] == selected]
            st.write(f"{len(sub)} article(s)")
            for _, a in sub.iterrows():
                with st.container(border=True):
                    st.markdown(f"### {a['title']}")
                    st.caption(f"{a['source']} \u00b7 {a['published'] or ''} \u00b7 {a.get('category') or ''}")
                    if a.get("summary_source") == "llm" and a.get("summary"):
                        st.write("AI summary: " + str(a["summary"]))
                    elif a.get("snippet"):
                        st.write(str(a["snippet"])[:160])
                    if a.get("link"):
                        st.link_button("Open source", a["link"], use_container_width=True)
        else:
            st.subheader("Recent articles")
            recent = df[df["locality"] != "Goa-wide"].head(10)
            for _, a in recent.iterrows():
                with st.container(border=True):
                    st.markdown(f"### {a['title']}  \u00b7 {a.get('locality') or 'Goa-wide'}")
                    st.caption(f"{a['source']} \u00b7 {a['published'] or ''}")
                    if a.get("summary_source") == "llm" and a.get("summary"):
                        st.write("AI summary: " + str(a["summary"]))
                    elif a.get("snippet"):
                        st.write(str(a["snippet"])[:160])
                    if a.get("link"):
                        st.link_button("Open source", a["link"], use_container_width=True)
            if st.session_state.selected_locality is None and not df.empty:
                st.info("Click a pin on the map to see articles for that locality.")

    gw = df[(df["locality"] == "Goa-wide")] if selected is None else df[(df["locality"] == "Goa-wide")]
    if not gw.empty:
        with st.container(border=True):
            st.markdown("### \U0001F30D Goa-wide articles")
            for _, a in gw.head(8).iterrows():
                st.markdown(f"- [{a['title']}]({a['link']})  \u00b7 {a['source']} \u00b7 {a['published'] or ''}")

    st.divider()
    st.header("Ask")
    if not ollama_reachable():
        st.warning("No LLM reachable (Ollama at " + OLLAMA_API_BASE + "). Ask uses keyword routing only; SQL generation needs an LLM.")
    q = st.text_input("Ask a question about Goa news", key="ask_q")
    if q:
        r = router.route(q)
        st.write(f"Route: **{r}**")
        if r in ("sql", "both"):
            try:
                sql = sqlqa.generate_sql(q)
                if not sqlqa.is_select_only(sql):
                    st.error("Generated query failed the safety guard and was not run.")
                else:
                    columns, rows = sqlqa.run_sql(sql)
                    st.code(sql, language="sql")
                    if rows:
                        st.dataframe([dict(zip(columns, row)) for row in rows], use_container_width=True)
                    else:
                        st.write("No results.")
            except Exception as exc:  # noqa: BLE001
                st.error(f"SQL path failed: {exc}")
        if r in ("rag", "both"):
            try:
                results = index.search(q)
                if results:
                    for res in results:
                        m = res["metadata"]
                        with st.container(border=True):
                            st.markdown(f"### {m.get('locality') or 'Goa-wide'} \u00b7 {m.get('source') or ''}")
                            st.write(res["document"][:500])
                else:
                    st.write("No matching articles.")
            except Exception as exc:  # noqa: BLE001
                st.error(f"RAG path failed: {exc}")
    st.divider()
    st.caption(DISCLAIMER)


if __name__ == "__main__":
    main()
