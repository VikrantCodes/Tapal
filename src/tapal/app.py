"""Tapal Streamlit app: drawn Goa map, filters, side panel feed, Ask, Briefing.

English only.  Map drawn by us with Plotly from the Goa GeoJSON (no map tiles,
no Google services).  Layout: stats row + filters expander + category pills in
the sidebar; tabs Map / Ask / Briefing; Map tab ~60% map / ~40% feed.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone, timedelta

import streamlit as st

from tapal.config import (
    CATEGORIES, SENTIMENTS, CATEGORY_COLOURS, DEMO_MODE, OLLAMA_API_BASE,
)
from tapal.store import get_articles, distinct, clean_and_store
from tapal.places import (
    load_places, place_by_name, match_place, extract_dateline, strip_dateline,
)
from tapal.mapview import goa_map_figure, empty_figure
from tapal.geo import (
    load_state, load_districts, load_talukas, projected_rings, project,
)
from tapal.scrapers import run_all
from tapal.enrich import enrich
from tapal import sqlqa, router, index
from tapal.llm import ollama_reachable

DISCLAIMER = ("Summaries are AI generated and may be inaccurate. "
              "Always check the source link before acting on any news.")

st.set_page_config(page_title="Tapal - Goa's news, dispatched on a map",
                   layout="wide", initial_sidebar_state="expanded")

TIME_OPTIONS = [("All time", None), ("Last 24h", "24h"),
                ("Last 7 days", "7d"), ("Last 30 days", "30d")]

SENTIMENT_LABEL = {-1: "Negative", 0: "Neutral", 1: "Positive"}


def _init_state() -> None:
    defaults = {
        "category": [], "district": [], "taluka": [], "sentiment": [],
        "time_range": None, "search": "", "selected_locality": None,
        "zoom_level": "state",  # state | taluka | village
    }
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)


def _relative_time(published: str | None) -> str:
    if not published:
        return ""
    try:
        dt = datetime.strptime(published, "%Y-%m-%d %H:%M:%S").replace(
            tzinfo=timezone.utc)
    except Exception:
        return published
    now = datetime.now(timezone.utc)
    delta = now - dt
    secs = int(delta.total_seconds())
    if secs < 60:
        return "just now"
    if secs < 3600:
        return f"{secs // 60} min ago"
    if secs < 86400:
        return f"{secs // 3600} h ago"
    return f"{secs // 86400} d ago"


def breadcrumb(locality: str | None, places) -> str:
    """Build a breadcrumb 'Goa > Taluka > Village' for a selected locality."""
    if not locality or locality == "Goa-wide":
        return "Goa"
    p = place_by_name(locality, places)
    if not p:
        return locality
    parts = ["Goa"]
    if p.get("taluka"):
        parts.append(p["taluka"])
    parts.append(locality)
    return " > ".join(parts)


def _feed_card(a) -> None:
    with st.container(border=True):
        cat = a.get("category") or "other"
        colour = CATEGORY_COLOURS.get(cat, "#000000")
        st.markdown(
            f'<div style="height:4px;background:{colour};border-radius:2px"></div>',
            unsafe_allow_html=True,
        )
        st.markdown(f"### {a['title']}")
        st.caption(f"{a.get('source') or ''}  \u00b7 {_relative_time(a.get('published'))}")
        loc = a.get("locality") or "Goa-wide"
        st.caption(f"\U0001F4CD {loc}")
        if a.get("summary_source") == "llm" and a.get("summary"):
            st.write("AI summary: " + str(a["summary"]))
        elif a.get("snippet"):
            st.write(str(a["snippet"])[:220])
        c1, c2 = st.columns([1, 1])
        with c1:
            if st.button("Show on map", key=f"map_{a['id']}", use_container_width=True):
                st.session_state.selected_locality = a["locality"]
                st.session_state.zoom_level = "village" if a.get("lat") and a.get("lon") else "taluka"
                st.rerun()
        with c2:
            st.link_button("Read at source", a.get("link") or "#", use_container_width=True)


def _map_figure(df, places, highlighted_taluka, selected_locality, zoom_level):
    """Build the Plotly Goa figure: state + talukas + districts + pins + labels."""
    state_feats = load_state()
    district_feats = load_districts()
    taluka_feats = load_talukas()

    # Taluka counts / dominant category for colouring.
    taluka_counts: dict[str, int] = {}
    taluka_colour: dict[str, str] = {}
    taluka_df = df[df["taluka"].notna()]
    if not taluka_df.empty:
        for tk, g in taluka_df.groupby("taluka"):
            cats = [c for c in g["category"].dropna() if c in CATEGORY_COLOURS]
            dominant = Counter(cats).most_common(1)[0][0] if cats else "other"
            taluka_counts[tk] = len(g)
            taluka_colour[tk] = CATEGORY_COLOURS.get(dominant, "#000000")

    # Locality pins (count >= 1).
    stats: dict[str, dict] = {}
    for loc, g in df.groupby(df["locality"].fillna("Goa-wide")):
        loc = loc or "Goa-wide"
        cats = [c for c in g["category"].dropna() if c in CATEGORY_COLOURS]
        dominant = Counter(cats).most_common(1)[0][0] if cats else "other"
        stats[loc] = {"n": len(g), "category": dominant,
                      "colour": CATEGORY_COLOURS.get(dominant, "#000000")}
    pin_locs = [l for l, s in stats.items() if l != "Goa-wide" and s["n"] > 0]
    place_counts = {l: stats[l]["n"] for l in pin_locs}
    place_colour = {l: stats[l]["colour"] for l in pin_locs}
    place_hover = {l: f"<b>{l}</b><br>{stats[l]['n']} article(s)" for l in pin_locs}
    place_lat = {l: place_by_name(l, places)["lat"] for l in pin_locs}
    place_lon = {l: place_by_name(l, places)["lon"] for l in pin_locs}

    fig = goa_map_figure(taluka_counts, taluka_colour,
                         place_counts, place_colour, place_hover,
                         place_lat, place_lon, highlighted_taluka)

    # Zoom to selected locality / taluka.
    if selected_locality and zoom_level in ("taluka", "village"):
        p = place_by_name(selected_locality, places)
        if p and p.get("lat") is not None and p.get("lon") is not None:
            lat, lon = float(p["lat"]), float(p["lon"])
            span = 0.06 if zoom_level == "village" else 0.18
            # Projected bounds (equirectangular).
            cos = __import__("math").cos(__import__("math").radians(lat))
            x, y = lon * cos, lat
            fig.update_xaxes(range=[x - span, x + span])
            fig.update_yaxes(range=[y - span, y + span], scaleanchor="x")
        else:
            # fall back to taluka bounds
            trow = df[df["taluka"] == selected_locality]
            if not trow.empty:
                tlats = [v for v in trow["lat"].dropna()]
                tlons = [v for v in trow["lon"].dropna()]
                if tlats and tlons:
                    clat, clon = sum(tlats) / len(tlats), sum(tlons) / len(tlons)
                    cos = __import__("math").cos(__import__("math").radians(clat))
                    x, y = clon * cos, clat
                    span = 0.25
                    fig.update_xaxes(range=[x - span, x + span])
                    fig.update_yaxes(range=[y - span, y + span], scaleanchor="x")
    return fig, pin_locs, stats


def _sidebar_filters(places):
    with st.sidebar:
        st.header("Stats")
        df_all = get_articles()
        total = len(df_all)
        located = int((df_all["locality"].fillna("Goa-wide") != "Goa-wide").sum())
        sources = df_all["source"].nunique()
        last = df_all["published"].dropna().max() if not df_all["published"].dropna().empty else "—"
        st.metric("Articles", total)
        st.metric("Located", f"{located} / {total}")
        st.metric("Sources", sources)
        st.caption(f"Last scraped: {last}")
        st.divider()
        st.header("Filters")
        cats = distinct(column="category")
        dists = distinct(column="district")
        talukas = sorted({p["taluka"] for p in places if p.get("taluka")})
        st.multiselect("Category", options=[c for c in CATEGORIES if c in cats],
                       key="category")
        st.multiselect("District", options=dists, key="district")
        st.multiselect("Taluka", options=talukas, key="taluka")
        st.multiselect("Sentiment", options=SENTIMENTS,
                       format_func=lambda s: SENTIMENT_LABEL[s], key="sentiment")
        st.selectbox("Time range", options=[o[0] for o in TIME_OPTIONS],
                     index=[o[1] for o in TIME_OPTIONS].index(
                         st.session_state.time_range)
                         if st.session_state.time_range in [o[1] for o in TIME_OPTIONS]
                         else 0,
                     key="time_range_label")
        st.session_state.time_range = dict(TIME_OPTIONS)[st.session_state.time_range_label]
        st.text_input("Search", key="search")
        st.divider()
        scrape_disabled = DEMO_MODE
        if st.button("Scrape latest", type="primary", use_container_width=True,
                     disabled=scrape_disabled):
            _run_scrape()
        if scrape_disabled:
            st.caption("Scrape latest is disabled in demo mode.")
        st.caption(DISCLAIMER)


def _run_scrape() -> None:
    with st.spinner("Scraping Goan news sources..."):
        try:
            articles = run_all(limit=12)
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

    st.title("Tapal - Goa's news, dispatched on a map")
    st.caption(DISCLAIMER)
    if DEMO_MODE:
        st.info("Demo mode — synthetic sample data, scraping disabled, LLM may be unavailable.")

    _sidebar_filters(places)

    time_range = st.session_state.time_range
    category = st.session_state.category or None
    district = st.session_state.district or None
    taluka = st.session_state.taluka or None
    sentiment = st.session_state.sentiment or None
    search = st.session_state.search or None

    df = get_articles(category=category, district=district, taluka=taluka,
                      sentiment=sentiment, time_range=time_range, search=search)

    highlighted_taluka = st.session_state.taluka[0] if st.session_state.taluka else None
    fig, pin_locs, stats = _map_figure(df, places, highlighted_taluka,
                                       st.session_state.selected_locality,
                                       st.session_state.zoom_level)

    tab_map, tab_ask, tab_brief = st.tabs(["Map", "Ask", "Briefing"])

    with tab_map:
        map_col, panel_col = st.columns([3, 2], vertical_alignment="top")
        with map_col:
            st.subheader("Goa map")
            event = st.plotly_chart(fig, on_select="rerun", key="goamap",
                                    selection_mode="points")
            if event and event.selection:
                pts = event.selection.get("points", [])
                if pts:
                    cd = pts[0].get("customdata")
                    loc = cd[0] if isinstance(cd, (list, tuple)) else cd
                    if loc:
                        st.session_state.selected_locality = loc
                        st.session_state.zoom_level = "village"
        with panel_col:
            selected = st.session_state.selected_locality
            if selected:
                st.subheader(f"\U0001F4CC {selected}")
                p = place_by_name(selected, places)
                if p:
                    st.caption(f"{p.get('taluka') or ''} \u00b7 {p.get('district') or ''}")
                sub = df[df["locality"] == selected]
                st.write(f"{len(sub)} article(s)")
                for _, a in sub.iterrows():
                    _feed_card(a)
                if st.button("Clear selection", key="clear_sel"):
                    st.session_state.selected_locality = None
                    st.rerun()
            else:
                st.subheader("Recent articles")
                recent = df[df["locality"] != "Goa-wide"].head(10)
                if recent.empty:
                    st.info("No articles yet. Run: tapal scrape")
                for _, a in recent.iterrows():
                    _feed_card(a)
        # Goa-wide list
        gw = df[df["locality"] == "Goa-wide"]
        if not gw.empty:
            st.divider()
            st.markdown("### \U0001F30D Goa-wide articles")
            for _, a in gw.head(8).iterrows():
                st.markdown(f"- [{a['title']}]({a['link']})  \u00b7 {a['source']} \u00b7 {a['published'] or ''}")

    with tab_ask:
        st.subheader("Ask")
        if not ollama_reachable():
            st.warning("No LLM reachable (Ollama at " + OLLAMA_API_BASE + "). "
                       "Ask uses keyword routing only; SQL generation needs an LLM.")
        q = st.text_input("Ask a question about Goa news", key="ask_q")
        if q:
            r = router.route(q)
            st.write(f"Route: **{r}**")
            if r in ("sql", "both"):
                try:
                    sql, _params, _path = sqlqa.generate_sql(q)
                    if not sqlqa.is_select_only(sql):
                        st.error("Generated query failed the safety guard and was not run.")
                    else:
                        columns, rows = sqlqa.run_sql(sql)
                        st.code(sql, language="sql")
                        if rows:
                            st.dataframe([dict(zip(columns, row)) for row in rows],
                                         use_container_width=True)
                        else:
                            st.write("No results.")
                except Exception as exc:  # noqa: BLE001
                    st.error(f"SQL path failed: {exc}")
            if r in ("rag", "both"):
                try:
                    results = index.search(q)
                    if results:
                        for res in results[:5]:
                            m = res["metadata"]
                            with st.container(border=True):
                                st.markdown(f"### {m.get('title') or ''}  "
                                            f"\u00b7 {m.get('locality') or 'Goa-wide'}")
                                st.caption(f"{m.get('source') or ''}  "
                                           f"\u00b7 {m.get('published') or ''}")
                                st.write(res["document"][:500])
                                if m.get("link"):
                                    st.link_button("Read at source", m["link"],
                                                   use_container_width=True)
                    else:
                        st.write("No matching articles.")
                except Exception as exc:  # noqa: BLE001
                    st.error(f"RAG path failed: {exc}")
        st.divider()
        st.caption(DISCLAIMER)

    with tab_brief:
        from tapal.brief import brief as _brief
        st.subheader("Briefing")
        st.write(_brief("en"))
        st.divider()
        st.caption(DISCLAIMER)


if __name__ == "__main__":
    main()
