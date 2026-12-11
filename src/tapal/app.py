"""Tapal Streamlit app: an immersive map-first news desk for Goa.

English only.  The map is drawn by us with Plotly from the Goa GeoJSON (no
map tiles, no Google services).

Layout:
  * Hero strip  - live counters, headline of the moment, category mix bar.
  * Sidebar     - filters, source health, XP / badges.
  * Map tab     - immersive map (~60%) beside a 3D card feed (~40%).
  * Ask tab     - SQL / RAG answers with links.
  * Briefing    - one short hook line per story, grouped by category.
"""

from __future__ import annotations

import html
import math
from collections import Counter
from datetime import datetime, timezone

import streamlit as st

from tapal import index, insights, progress, router, sqlqa
from tapal.config import (
    CATEGORIES,
    CATEGORY_COLOURS,
    DEMO_MODE,
    MODEL_PROVIDER,
    SENTIMENTS,
)
from tapal.enrich import enrich
from tapal.hooks import hook_line
from tapal.llm import llm_available, ollama_reachable, provider_status
from tapal.mapview import empty_figure, goa_map_figure
from tapal.places import load_places, place_by_name
from tapal.scrapers import run_all
from tapal.store import clean_and_store, distinct, get_articles

DISCLAIMER = (
    "Summaries are AI generated and may be inaccurate. "
    "Always check the source link before acting on any news."
)

st.set_page_config(
    page_title="Tapal - Goa's news, dispatched on a map",
    layout="wide",
    initial_sidebar_state="expanded",
)

TIME_OPTIONS = [("All time", None), ("Last 24h", "24h"),
                ("Last 7 days", "7d"), ("Last 30 days", "30d")]

SENTIMENT_LABEL = {-1: "Negative", 0: "Neutral", 1: "Positive"}

CATEGORY_ICON = {
    "crime": "🚨", "accident": "🚧", "govt_scheme": "🏛️", "tourism": "🏖️",
    "civic": "🏙️", "environment": "🌿", "politics": "🗳️", "economy": "💹",
    "weather": "🌦️", "culture_sports": "🏆", "other": "📰",
}


# --------------------------------------------------------------------- state


def _init_state() -> None:
    defaults = {
        "category": [], "district": [], "taluka": [], "sentiment": [],
        "time_range": None, "search": "", "selected_locality": None,
        "zoom_level": "state", "selected_article_id": None,
        "xp_state": None,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)
    if st.session_state.xp_state is None:
        st.session_state.xp_state = progress.load_state()


def _xp() -> dict:
    return st.session_state.xp_state or progress.load_state()


def _record(event: str, value: str | None = None, once_per: str | None = None) -> list[str]:
    """Record a player event; returns newly earned badge keys.

    ``once_per`` makes an event idempotent: the event is only recorded the
    first time that key is seen.  Without it, Streamlit re-renders every tab
    on each rerun, so "read the briefing" would award XP on every single
    interaction.
    """
    if once_per is not None:
        seen = st.session_state.setdefault("recorded_events", set())
        if once_per in seen:
            return []
        seen.add(once_per)
    state, earned = progress.record_event(event, value, state=_xp())
    st.session_state.xp_state = state
    return earned


# ----------------------------------------------------------------- css system


def _inject_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Playfair+Display:wght@600;700&display=swap');

        :root {
          --ink: #0b1220;
          --muted: #64748b;
          --line: rgba(15,23,42,0.09);
          --accent: #ef4444;
          --ocean: #071a3d;
          --ocean-2: #0d2f5e;
          --glow: #38bdf8;
        }

        html, body, [class*="css"] { font-family: 'Inter', system-ui, sans-serif; }

        /* ---------- hero ---------- */
        .tapal-hero {
          position: relative;
          overflow: hidden;
          border-radius: 22px;
          padding: 1.5rem 1.75rem 1.35rem;
          background:
            radial-gradient(1100px 320px at 8% -40%, rgba(56,189,248,0.30), transparent 62%),
            radial-gradient(760px 300px at 92% 0%, rgba(239,68,68,0.26), transparent 60%),
            linear-gradient(135deg, #071a3d 0%, #0d2f5e 48%, #123b6b 100%);
          box-shadow: 0 22px 46px rgba(7,26,61,0.30);
          border: 1px solid rgba(125,211,252,0.22);
        }
        .tapal-hero::after {
          content: '';
          position: absolute; inset: 0;
          background-image:
            radial-gradient(circle at 18% 120%, rgba(56,189,248,0.20), transparent 55%),
            radial-gradient(circle at 82% 120%, rgba(251,191,36,0.14), transparent 55%);
          pointer-events: none;
        }
        .tapal-hero h1 {
          font-family: 'Playfair Display', Georgia, serif;
          font-size: 2.35rem;
          line-height: 1.08;
          margin: 0 0 .2rem 0;
          color: #f8fafc;
          letter-spacing: -0.02em;
        }
        .tapal-hero h1 span { color: #7dd3fc; }
        .tapal-hero p.sub {
          margin: 0 0 1rem 0;
          color: rgba(226,232,240,0.78);
          font-size: .95rem;
          max-width: 60ch;
        }
        .tapal-hero-stats {
          display: flex; flex-wrap: wrap; gap: .6rem;
          position: relative; z-index: 2;
        }
        .tapal-stat {
          background: rgba(248,250,252,0.10);
          border: 1px solid rgba(125,211,252,0.28);
          border-radius: 14px;
          padding: .5rem .85rem;
          min-width: 104px;
          backdrop-filter: blur(9px);
          transition: transform .2s cubic-bezier(.25,.8,.25,1), background .2s;
        }
        .tapal-stat:hover {
          transform: translateY(-3px);
          background: rgba(248,250,252,0.17);
        }
        .tapal-stat .v {
          font-size: 1.28rem; font-weight: 800; color: #f8fafc;
          line-height: 1.15; font-variant-numeric: tabular-nums;
        }
        .tapal-stat .k {
          font-size: .68rem; text-transform: uppercase; letter-spacing: .1em;
          color: rgba(186,230,253,0.86); font-weight: 600;
        }

        /* ---------- mix bar ---------- */
        .tapal-mix { display: flex; height: 10px; border-radius: 999px; overflow: hidden; margin-top: .9rem; position: relative; z-index: 2; }
        .tapal-mix span { height: 100%; transition: width .5s cubic-bezier(.25,.8,.25,1); }
        .tapal-mix-key { display: flex; flex-wrap: wrap; gap: .45rem; margin-top: .45rem; position: relative; z-index: 2; }
        .tapal-mix-key em {
          font-style: normal; font-size: .7rem; font-weight: 600;
          color: rgba(226,232,240,.82); display: inline-flex; gap: .3rem; align-items: center;
        }
        .tapal-mix-key i { width: 8px; height: 8px; border-radius: 999px; display: inline-block; }

        /* ---------- 3D cards ---------- */
        .st-bd {
          position: relative;
          background: linear-gradient(160deg, rgba(255,255,255,0.97), rgba(248,250,252,0.86));
          border: 1px solid var(--line) !important;
          border-radius: 18px !important;
          padding: .95rem 1.05rem 1rem 1.05rem !important;
          margin-bottom: .8rem !important;
          box-shadow: 0 8px 20px rgba(11,18,32,0.07);
          transition: transform .22s cubic-bezier(.2,.8,.25,1), box-shadow .22s, border-color .22s;
          transform-style: preserve-3d;
          perspective: 1100px;
          animation: tapalRise .5s cubic-bezier(.2,.8,.25,1) both;
        }
        .st-bd::before {
          content: ''; position: absolute; inset: 0; border-radius: 18px;
          background: linear-gradient(120deg, rgba(255,255,255,.55), transparent 42%);
          pointer-events: none;
        }
        .st-bd:hover {
          transform: translateY(-6px) rotateX(3.5deg) rotateY(-4.5deg) scale(1.012);
          box-shadow: 0 22px 44px rgba(11,18,32,0.16);
          border-color: rgba(56,189,248,0.5) !important;
        }
        .st-bd:active { transform: translateY(-1px) rotateX(0) rotateY(0) scale(1); }
        @keyframes tapalRise {
          from { opacity: 0; transform: translateY(14px) scale(.985); }
          to   { opacity: 1; transform: translateY(0) scale(1); }
        }
        .tapal-card-head { display: flex; align-items: flex-start; gap: .55rem; }
        .tapal-title {
          font-size: 1rem; font-weight: 700; line-height: 1.32; margin: 0;
          color: var(--ink); letter-spacing: -0.01em;
          transition: color .18s;
        }
        .st-bd:hover .tapal-title { color: #0369a1; }
        .tapal-hook {
          font-size: .89rem; color: #475569; font-style: italic;
          margin: .5rem 0 .55rem 0; padding-left: .65rem;
          border-left: 2px solid rgba(56,189,248,0.45);
          transition: transform .18s ease-out, color .18s, border-color .18s;
        }
        .st-bd:hover .tapal-hook { transform: translateX(5px); color: #1e293b; border-color: rgba(239,68,68,0.55); }
        .tapal-meta {
          font-size: .76rem; color: var(--muted);
          display: flex; gap: .5rem; align-items: center; flex-wrap: wrap;
        }
        .tapal-chip {
          display: inline-flex; align-items: center; gap: .3rem;
          padding: .15rem .55rem; border-radius: 999px;
          font-size: .68rem; font-weight: 700; text-transform: uppercase; letter-spacing: .05em;
        }
        .tapal-tag {
          display: inline-flex; align-items: center; gap: .3rem;
          padding: .16rem .55rem; border-radius: 8px;
          font-size: .7rem; font-weight: 700;
          background: rgba(251,191,36,0.16); color: #b45309;
          border: 1px solid rgba(251,191,36,0.45);
        }
        .tapal-rule { height: 3px; border-radius: 3px; margin-bottom: .55rem; }

        /* ---------- briefing ---------- */
        .tapal-brief-group { margin-bottom: 1.15rem; }
        .tapal-brief-head {
          display: flex; align-items: center; gap: .5rem;
          font-size: .76rem; font-weight: 800; text-transform: uppercase;
          letter-spacing: .12em; color: #0f172a;
          padding-bottom: .4rem; margin-bottom: .55rem;
          border-bottom: 1px solid var(--line);
        }
        .tapal-brief-item {
          display: block; text-decoration: none; color: inherit;
          padding: .5rem .65rem; border-radius: 12px;
          transition: background .16s, transform .16s, box-shadow .16s;
        }
        .tapal-brief-item:hover {
          background: rgba(56,189,248,0.07);
          transform: translateX(4px);
          box-shadow: inset 3px 0 0 var(--glow);
        }
        .tapal-brief-item b { display: block; font-size: .93rem; color: #0f172a; line-height: 1.34; }
        .tapal-brief-item i {
          display: block; font-style: italic; font-size: .82rem;
          color: #64748b; margin-top: .12rem;
        }
        .tapal-brief-item small { color: #94a3b8; font-size: .7rem; }

        /* ---------- gamification ---------- */
        .tapal-xp {
          background: linear-gradient(135deg, #0f172a, #1e3a5f);
          border-radius: 16px; padding: .85rem .95rem; color: #e2e8f0;
          border: 1px solid rgba(125,211,252,0.22);
          box-shadow: 0 10px 24px rgba(11,18,32,0.18);
        }
        .tapal-xp .lvl { display:flex; justify-content:space-between; align-items:baseline; }
        .tapal-xp .lvl b { color: #7dd3fc; font-size: .95rem; }
        .tapal-xp .lvl span { font-size: .7rem; color: rgba(226,232,240,.7); }
        .tapal-bar { height: 8px; border-radius: 999px; background: rgba(255,255,255,.12); overflow: hidden; margin: .55rem 0 .5rem 0; }
        .tapal-bar i { display:block; height:100%; border-radius:999px; background: linear-gradient(90deg,#38bdf8,#fbbf24); transition: width .6s cubic-bezier(.25,.8,.25,1); }
        .tapal-badges { display:flex; flex-wrap:wrap; gap: .35rem; margin-top: .4rem; }
        .tapal-badge {
          display:inline-flex; align-items:center; gap: .25rem;
          padding: .22rem .5rem; border-radius: 9px; font-size: .66rem; font-weight: 700;
          background: rgba(255,255,255,.07); color: rgba(226,232,240,.55);
          border: 1px solid rgba(255,255,255,.10);
        }
        .tapal-badge.on {
          background: rgba(251,191,36,.16); color: #fde68a;
          border-color: rgba(251,191,36,.45);
          animation: tapalPop .55s cubic-bezier(.175,.885,.32,1.275) both;
        }
        @keyframes tapalPop {
          0% { transform: scale(.5); opacity: 0; }
          75% { transform: scale(1.14); }
          100% { transform: scale(1); opacity: 1; }
        }

        /* ---------- panels / misc ---------- */
        .tapal-panel {
          border-radius: 18px; padding: 1rem 1.1rem;
          background: rgba(255,255,255,0.72);
          border: 1px solid var(--line);
          box-shadow: 0 6px 18px rgba(11,18,32,0.05);
          backdrop-filter: blur(7px);
        }
        .tapal-kicker {
          font-size: .68rem; font-weight: 800; letter-spacing: .14em;
          text-transform: uppercase; color: #0369a1; margin-bottom: .25rem;
        }
        .tapal-src-row {
          display:flex; justify-content:space-between; align-items:center;
          font-size: .76rem; padding: .3rem 0; border-bottom: 1px dashed var(--line);
        }
        .tapal-src-row:last-child { border-bottom: none; }
        .tapal-hot-row {
          display:flex; align-items:center; gap:.5rem; font-size:.78rem;
          padding:.3rem 0; border-bottom:1px dashed var(--line);
          transition: transform .15s;
        }
        .tapal-hot-row:hover { transform: translateX(4px); }
        .tapal-rank {
          width: 20px; height: 20px; border-radius: 6px; display:inline-flex;
          align-items:center; justify-content:center; font-size:.66rem; font-weight:800;
          background: rgba(56,189,248,.14); color:#0369a1;
        }
        .tapal-empty {
          text-align:center; padding: 2.2rem 1rem; color:#94a3b8;
          border:1px dashed var(--line); border-radius:16px; font-size:.9rem;
        }
        .stTabs [data-baseweb="tab-list"] { gap: .35rem; }
        .stTabs [data-baseweb="tab"] {
          border-radius: 999px; padding: .35rem 1rem; font-weight: 600;
        }
        .stTabs [aria-selected="true"] { background: rgba(56,189,248,.14); }
        div[data-testid="stMetricValue"] { font-weight: 800; letter-spacing: -0.02em; }
        .stButton button { border-radius: 10px; font-weight: 600; transition: all .16s; }
        .stButton button:hover { transform: translateY(-1px); box-shadow: 0 6px 14px rgba(11,18,32,.12); }
        section[data-testid="stSidebar"] { border-right: 1px solid var(--line); }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ------------------------------------------------------------------ helpers


def _relative_time(published: str | None) -> str:
    if not published:
        return ""
    try:
        dt = datetime.strptime(published, "%Y-%m-%d %H:%M:%S").replace(
            tzinfo=timezone.utc)
    except Exception:
        return published
    delta = datetime.now(timezone.utc) - dt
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
    place = place_by_name(locality, places)
    if not place:
        return locality
    parts = ["Goa"]
    if place.get("taluka"):
        parts.append(place["taluka"])
    parts.append(locality)
    return " > ".join(parts)


def _esc(text: object) -> str:
    return html.escape(str(text if text is not None else ""))


def _category_colour(cat: str | None) -> str:
    return CATEGORY_COLOURS.get(cat or "other", "#94a3b8")


def _category_icon(cat: str | None) -> str:
    return CATEGORY_ICON.get(cat or "other", "📰")


def _badge_toast(keys: list[str]) -> None:
    if not keys:
        return
    labels = ", ".join(progress.BADGES.get(k, {}).get("label", k) for k in keys)
    st.toast(f"Badge unlocked: {labels}", icon="🏅")


# --------------------------------------------------------------------- hero


def _render_hero(snapshot: dict) -> None:
    overview = snapshot["overview"]
    mix = snapshot["category_mix"]
    top = sorted(mix, key=lambda r: -r["count"])[:5]
    stats = [
        ("Articles", f"{overview['total']:,}"),
        ("Localities", f"{overview['localities']:,}"),
        ("Sources", f"{overview['sources']:,}"),
        ("Located", f"{overview['located_pct']:.0f}%"),
        ("Latest", (overview["latest"] or "—")[:10]),
    ]
    stat_html = "".join(
        f'<div class="tapal-stat"><div class="v">{_esc(v)}</div>'
        f'<div class="k">{_esc(k)}</div></div>'
        for k, v in stats
    )
    bar_html = "".join(
        f'<span style="width:{r["pct"]}%;background:{_category_colour(r["category"])}"></span>'
        for r in mix
    )
    key_html = "".join(
        f'<em><i style="background:{_category_colour(r["category"])}"></i>'
        f'{_esc(r["category"].replace("_", " "))} · {r["count"]}</em>'
        for r in top
    )
    st.markdown(
        f"""
        <div class="tapal-hero">
          <h1>Tapal <span>•</span> Goa, dispatched on a map</h1>
          <p class="sub">Every story pinned to the place it happened — browse the pulse of
          Goa by category, area and time. Scroll the feed, watch the map light up.</p>
          <div class="tapal-hero-stats">{stat_html}</div>
          <div class="tapal-mix">{bar_html}</div>
          <div class="tapal-mix-key">{key_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------- feed cards


def _feed_card(a) -> None:
    cat = a.get("category") or "other"
    colour = _category_colour(cat)
    loc = a.get("locality") or "Goa-wide"
    title = _esc(a["title"])
    if len(title) > 118:
        title = title[:115] + "…"
    hook = _esc(hook_line(a))
    source = _esc(a.get("source") or "")
    when = _esc(_relative_time(a.get("published")))
    selected = st.session_state.get("selected_article_id") == a.get("id")
    tag = (
        '<div class="tapal-tag">📍 Active on map</div>' if selected else ""
    )
    with st.container(border=True):
        st.markdown(
            f'<div class="tapal-rule" style="background:linear-gradient(90deg,{colour},{colour}00)"></div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f"""
            <div class="tapal-card-head">
              <span style="font-size:1.05rem;line-height:1.3">{_category_icon(cat)}</span>
              <div>
                <p class="tapal-title">{title}</p>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if hook:
            st.markdown(f'<p class="tapal-hook">{hook}</p>', unsafe_allow_html=True)
        st.markdown(
            f"""
            <div class="tapal-meta">
              <span class="tapal-chip" style="background:{colour}22;color:{colour}">
                {_esc(cat.replace("_", " "))}</span>
              <span>{source}</span><span>·</span><span>{when}</span><span>·</span>
              <span>📍 {_esc(loc)}</span>{tag}
            </div>
            """,
            unsafe_allow_html=True,
        )
        c1, c2 = st.columns([1, 1])
        with c1:
            if st.button(
                "Show on map", key=f"map_{a['id']}",
                type="primary" if selected else "secondary",
                width="stretch",
            ):
                _select_article(a["id"], loc)
        with c2:
            if st.button(
                "Read story", key=f"read_{a['id']}", width="stretch",
            ):
                _record("article")
                st.session_state.selected_article_id = a["id"]
                st.markdown(
                    f'<div class="tapal-panel" style="margin-top:.4rem">'
                    f'<div class="tapal-kicker">Headline</div>'
                    f'<b>{_esc(a["title"])}</b>'
                    f'<div style="margin-top:.5rem">'
                    f'<a href="{_esc(a.get("link") or "#")}" target="_blank" '
                    f'style="font-weight:700;color:#0369a1">Open at source →</a>'
                    f'</div></div>',
                    unsafe_allow_html=True,
                )


def _select_article(article_id, locality: str | None) -> None:
    st.session_state.selected_article_id = article_id
    if locality and locality != "Goa-wide":
        st.session_state.selected_locality = locality
        st.session_state.zoom_level = "village"
        earned = _record("locality", locality)
        _badge_toast(earned)
    st.rerun()


# ---------------------------------------------------------------- map figure


def _map_figure(df, places, highlighted_taluka, selected_locality, zoom_level):
    """Build the Plotly figure for the current filtered frame."""
    taluka_counts: dict[str, int] = {}
    taluka_colour: dict[str, str] = {}
    taluka_df = df[df["taluka"].notna()]
    if not taluka_df.empty:
        for tk, group in taluka_df.groupby("taluka"):
            cats = [c for c in group["category"].dropna() if c in CATEGORY_COLOURS]
            dominant = Counter(cats).most_common(1)[0][0] if cats else "other"
            taluka_counts[tk] = len(group)
            taluka_colour[tk] = CATEGORY_COLOURS.get(dominant, "#94a3b8")

    stats: dict[str, dict] = {}
    for loc, group in df.groupby(df["locality"].fillna("Goa-wide")):
        loc = loc or "Goa-wide"
        cats = [c for c in group["category"].dropna() if c in CATEGORY_COLOURS]
        dominant = Counter(cats).most_common(1)[0][0] if cats else "other"
        stats[loc] = {
            "n": len(group), "category": dominant,
            "colour": CATEGORY_COLOURS.get(dominant, "#94a3b8"),
        }
    pin_locs = [l for l, s in stats.items() if l != "Goa-wide" and s["n"] > 0]
    place_counts = {l: stats[l]["n"] for l in pin_locs}
    place_colour = {l: stats[l]["colour"] for l in pin_locs}
    place_hover = {
        l: f"{stats[l]['n']} article(s) · {stats[l]['category'].replace('_', ' ')}"
        for l in pin_locs
    }
    # Only localities we can actually place on the map get a pin.  A stored
    # locality that is missing from places.json (or has no coordinates) must
    # never crash the map builder.
    place_lat: dict[str, float] = {}
    place_lon: dict[str, float] = {}
    for name in pin_locs:
        place = place_by_name(name, places)
        if not place:
            continue
        lat, lon = place.get("lat"), place.get("lon")
        if lat is None or lon is None:
            continue
        place_lat[name] = float(lat)
        place_lon[name] = float(lon)
    place_counts = {l: place_counts[l] for l in place_lat}
    place_colour = {l: place_colour[l] for l in place_lat}
    place_hover = {l: place_hover[l] for l in place_lat}
    pin_locs = list(place_lat)

    fig = goa_map_figure(
        taluka_counts, taluka_colour, place_counts, place_colour, place_hover,
        place_lat, place_lon, highlighted_taluka, selected_locality,
    )

    if selected_locality and zoom_level in ("taluka", "village"):
        place = place_by_name(selected_locality, places)
        if place and place.get("lat") is not None and place.get("lon") is not None:
            lat, lon = float(place["lat"]), float(place["lon"])
            span = 0.06 if zoom_level == "village" else 0.18
            cos = math.cos(math.radians(lat))
            x, y = lon * cos, lat
            fig.update_xaxes(range=[x - span, x + span])
            fig.update_yaxes(range=[y - span, y + span], scaleanchor="x")
        else:
            rows = df[df["taluka"] == selected_locality]
            if not rows.empty:
                lats = [v for v in rows["lat"].dropna()]
                lons = [v for v in rows["lon"].dropna()]
                if lats and lons:
                    clat, clon = sum(lats) / len(lats), sum(lons) / len(lons)
                    cos = math.cos(math.radians(clat))
                    span = 0.25
                    fig.update_xaxes(range=[clon * cos - span, clon * cos + span])
                    fig.update_yaxes(range=[clat - span, clat + span], scaleanchor="x")
    return fig, pin_locs, stats


# ------------------------------------------------------------------ sidebar


def _reset_filters() -> None:
    """Clear every filter and the map selection.

    Runs as a button callback, so it executes before the filter widgets are
    instantiated and widget-bound keys may safely be reassigned.
    """
    for key in ("category", "district", "taluka", "sentiment"):
        st.session_state[key] = []
    st.session_state.search = ""
    st.session_state.time_range_label = TIME_OPTIONS[0][0]
    st.session_state.time_range = None
    st.session_state.selected_locality = None
    st.session_state.selected_article_id = None
    st.session_state.zoom_level = "state"


def _render_xp_panel() -> None:
    summary = progress.progress_summary(_xp())
    badges = "".join(
        f'<span class="tapal-badge {"on" if b["earned"] else ""}" title="{_esc(b["hint"])}">'
        f'{_esc(b["label"])}</span>'
        for b in summary["badges"]
    )
    st.markdown(
        f"""
        <div class="tapal-xp">
          <div class="lvl"><b>Level {summary['level']} · {_esc(summary['level_name'])}</b>
          <span>{summary['xp']} XP</span></div>
          <div class="tapal-bar"><i style="width:{summary['level_pct']}%"></i></div>
          <div style="display:flex;justify-content:space-between;font-size:.7rem;
                      color:rgba(226,232,240,.65)">
            <span>🔥 {summary['streak']}-day streak</span>
            <span>📍 {summary['localities']} places · 📰 {summary['articles_opened']}</span>
          </div>
          <div class="tapal-badges">{badges}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_sidebar(places) -> None:
    with st.sidebar:
        st.markdown(
            '<div class="tapal-kicker">Control desk</div>'
            '<div style="font-size:1.15rem;font-weight:800;letter-spacing:-.02em;'
            'margin-bottom:.6rem">Filters & progress</div>',
            unsafe_allow_html=True,
        )
        _render_xp_panel()
        st.divider()

        cats = distinct(column="category")
        dists = distinct(column="district")
        talukas = sorted({p["taluka"] for p in places if p.get("taluka")})

        st.multiselect(
            "Category", options=[c for c in CATEGORIES if c in cats], key="category",
            format_func=lambda c: f"{CATEGORY_ICON.get(c, '📰')} {c.replace('_', ' ').title()}",
        )
        if st.session_state.category:
            _record(
                "category", st.session_state.category[0],
                once_per=f"category:{st.session_state.category[0]}",
            )
        st.multiselect("District", options=dists, key="district")
        st.multiselect("Taluka", options=talukas, key="taluka")
        st.multiselect(
            "Sentiment", options=SENTIMENTS, key="sentiment",
            format_func=lambda s: SENTIMENT_LABEL[s],
        )
        st.selectbox(
            "Time range", options=[o[0] for o in TIME_OPTIONS],
            index=[o[1] for o in TIME_OPTIONS].index(st.session_state.time_range)
            if st.session_state.time_range in [o[1] for o in TIME_OPTIONS] else 0,
            key="time_range_label",
        )
        st.session_state.time_range = dict(TIME_OPTIONS)[st.session_state.time_range_label]
        st.text_input("Search", key="search", placeholder="Search headlines…")

        c1, c2 = st.columns(2)
        with c1:
            # Reset must run as a callback: widget-bound session state cannot
            # be reassigned after the widget has been instantiated in the same
            # script run, and a callback runs before that happens.
            st.button("Reset", width="stretch", on_click=_reset_filters)
        with c2:
            if st.button(
                "Scrape latest", type="primary", width="stretch",
                disabled=DEMO_MODE,
            ):
                _run_scrape()
        if DEMO_MODE:
            st.caption("Scraping is disabled in demo mode.")
        st.caption(DISCLAIMER)


# -------------------------------------------------------------- side panels


def _render_insights(snapshot: dict) -> None:
    col1, col2 = st.columns(2)
    with col1:
        rows = "".join(
            f'<div class="tapal-src-row"><span>{_esc(r["taluka"])}</span>'
            f'<span style="font-weight:700;color:{_category_colour(r["category"])}">'
            f'{r["count"]}</span></div>'
            for r in snapshot["hotspots"]
        ) or '<div class="tapal-empty">No taluka data yet</div>'
        st.markdown(
            '<div class="tapal-panel"><div class="tapal-kicker">Hotspots</div>'
            f'{rows}</div>',
            unsafe_allow_html=True,
        )
    with col2:
        rows = "".join(
            f'<div class="tapal-src-row"><span>{_esc(r["source"])}</span>'
            f'<span style="font-weight:700">{r["count"]}</span></div>'
            for r in snapshot["sources"]
        ) or '<div class="tapal-empty">No sources yet</div>'
        st.markdown(
            '<div class="tapal-panel"><div class="tapal-kicker">Source health</div>'
            f'{rows}</div>',
            unsafe_allow_html=True,
        )


def _render_briefing() -> None:
    """Briefing rendered as styled cards: one short hook line per story."""
    from tapal.brief import briefing_payload

    payload = briefing_payload()
    if not payload["groups"]:
        st.markdown(
            '<div class="tapal-empty">No articles yet — run <b>tapal scrape</b> '
            'or use <b>tapal demo</b>.</div>',
            unsafe_allow_html=True,
        )
        return
    _record("briefing", once_per="briefing")
    st.markdown(
        f'<div class="tapal-kicker">{payload["total"]} stories · '
        f'{len(payload["groups"])} categories</div>',
        unsafe_allow_html=True,
    )
    for group in payload["groups"]:
        colour = _category_colour(group["category"])
        items = "".join(
            f'<a class="tapal-brief-item" href="{_esc(item["link"])}" target="_blank">'
            f'<b>{_esc(item["title"])}</b>'
            + (f'<i>{_esc(item["hook"])}</i>' if item["hook"] else "")
            + f'<small>{_esc(item["source"])} · {_esc(item["when"])} · '
              f'📍 {_esc(item["locality"])}</small></a>'
            for item in group["items"]
        )
        st.markdown(
            f'<div class="tapal-brief-group">'
            f'<div class="tapal-brief-head">'
            f'<span style="color:{colour}">{_category_icon(group["category"])}</span>'
            f'<span>{_esc(group["category"].replace("_", " "))}</span>'
            f'<span style="color:#94a3b8;font-weight:600">({group["count"]})</span>'
            f'</div>{items}</div>',
            unsafe_allow_html=True,
        )


# ------------------------------------------------------------------ actions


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
            st.success(
                f"Scrape done: {len(articles)} fetched, {inserted} new, {tagged} enriched."
            )
        except Exception as exc:  # noqa: BLE001
            st.error(f"Scrape failed: {exc}")
    st.rerun()


# --------------------------------------------------------------------- main


def main() -> None:
    _init_state()
    _inject_css()

    query_params = st.query_params
    if query_params.get("category") and not st.session_state.category:
        st.session_state.category = [query_params.get("category")]
    if query_params.get("locality") and st.session_state.selected_locality is None:
        st.session_state.selected_locality = query_params.get("locality")

    places = load_places()
    snapshot = insights.dashboard_snapshot()

    _render_hero(snapshot)
    st.write("")

    _render_sidebar(places)

    category = st.session_state.category or None
    district = st.session_state.district or None
    taluka = st.session_state.taluka or None
    sentiment = st.session_state.sentiment or None
    search = st.session_state.search or None

    df = get_articles(
        category=category, district=district, taluka=taluka,
        sentiment=sentiment, time_range=st.session_state.time_range, search=search,
    )

    highlighted_taluka = st.session_state.taluka[0] if st.session_state.taluka else None
    fig, pin_locs, stats = _map_figure(
        df, places, highlighted_taluka,
        st.session_state.selected_locality, st.session_state.zoom_level,
    )

    tab_map, tab_ask, tab_brief, tab_pulse = st.tabs(
        ["🗺️ Map", "💬 Ask", "📰 Briefing", "📈 Pulse"]
    )

    with tab_map:
        map_col, panel_col = st.columns([3, 2], vertical_alignment="top")
        with map_col:
            st.markdown(
                '<div class="tapal-kicker">Live map</div>'
                '<div style="font-size:1.05rem;font-weight:700;margin-bottom:.35rem">'
                'Tap a pin to dispatch its stories</div>',
                unsafe_allow_html=True,
            )
            event = st.plotly_chart(
                fig, on_select="rerun", key="goamap", selection_mode="points",
                width="stretch",
                config={"displayModeBar": False, "scrollZoom": True},
            )
            if event and event.selection:
                points = event.selection.get("points", [])
                if points:
                    custom = points[0].get("customdata")
                    loc = custom[0] if isinstance(custom, (list, tuple)) else custom
                    if loc and loc != st.session_state.selected_locality:
                        st.session_state.selected_locality = loc
                        st.session_state.zoom_level = "village"
                        earned = _record("pin", loc)
                        _badge_toast(earned)
                        st.rerun()
        with panel_col:
            selected = st.session_state.selected_locality
            if selected:
                place = place_by_name(selected, places)
                breadcrumb = "Goa"
                if place:
                    bits = [b for b in ("Goa", place.get("taluka"), place.get("district")) if b]
                    breadcrumb = " › ".join(dict.fromkeys(bits))
                st.markdown(
                    f'<div class="tapal-kicker">Dispatch</div>'
                    f'<div style="font-size:1.3rem;font-weight:800;letter-spacing:-.02em">'
                    f'📍 {_esc(selected)}</div>'
                    f'<div style="font-size:.76rem;color:#64748b;margin-bottom:.5rem">'
                    f'{_esc(breadcrumb)}</div>',
                    unsafe_allow_html=True,
                )
                sub = df[df["locality"] == selected]
                st.markdown(
                    f'<div class="tapal-meta" style="margin-bottom:.55rem">'
                    f'<b>{len(sub)}</b> stories pinned here</div>',
                    unsafe_allow_html=True,
                )
                for _, article in sub.iterrows():
                    _feed_card(article)
                if st.button("Clear selection", key="clear_sel", width="stretch"):
                    st.session_state.selected_locality = None
                    st.session_state.selected_article_id = None
                    st.session_state.zoom_level = "state"
                    st.rerun()
            else:
                st.markdown(
                    '<div class="tapal-kicker">Latest dispatches</div>'
                    '<div style="font-size:1.05rem;font-weight:700;margin-bottom:.5rem">'
                    'Recent stories</div>',
                    unsafe_allow_html=True,
                )
                recent = df[df["locality"] != "Goa-wide"].head(12)
                if recent.empty:
                    st.markdown(
                        '<div class="tapal-empty">No articles yet — run '
                        '<b>tapal scrape</b> or <b>tapal demo</b>.</div>',
                        unsafe_allow_html=True,
                    )
                for _, article in recent.iterrows():
                    _feed_card(article)

        goa_wide = df[df["locality"] == "Goa-wide"]
        if not goa_wide.empty:
            st.divider()
            st.markdown(
                '<div class="tapal-kicker">Statewide</div>'
                '<div style="font-size:1rem;font-weight:700;margin-bottom:.4rem">'
                '🌍 Goa-wide articles</div>',
                unsafe_allow_html=True,
            )
            cols = st.columns(3)
            for idx, (_, article) in enumerate(goa_wide.head(9).iterrows()):
                with cols[idx % 3]:
                    st.markdown(
                        f'<div class="tapal-brief-item">'
                        f'<b>{_esc(article["title"])}</b>'
                        f'<small>{_esc(article.get("source") or "")} · '
                        f'{_esc(article.get("published") or "")}</small></div>',
                        unsafe_allow_html=True,
                    )

    with tab_ask:
        st.markdown(
            '<div class="tapal-kicker">Ask</div>'
            '<div style="font-size:1.15rem;font-weight:800;margin-bottom:.35rem">'
            'Query the news desk</div>',
            unsafe_allow_html=True,
        )
        if not llm_available():
            st.warning(
                "LiteLLM is not installed or failed to import — AI summaries, "
                "enrichment and SQL generation are disabled. The map, filters, "
                "briefing and insights still work."
            )
        else:
            active = next(
                (h for h in provider_status()["health"] if h.provider == MODEL_PROVIDER),
                None,
            )
            if active is not None and not active.ok:
                st.warning(
                    f"Inference provider '{active.provider}' is not ready "
                    f"({active.base_url}): {active.detail or active.error}. "
                    "Ask uses keyword routing only; summaries and tagging fall "
                    "back to rules."
                )
        question = st.text_input(
            "Ask a question about Goa news", key="ask_q",
            placeholder="Which taluka had the most crime news this week?",
        )
        if question:
            route = router.route(question)
            st.markdown(
                f'<div class="tapal-meta" style="margin-bottom:.5rem">'
                f'<span class="tapal-chip" style="background:rgba(56,189,248,.16);'
                f'color:#0369a1">route: {_esc(route)}</span></div>',
                unsafe_allow_html=True,
            )
            if route in ("sql", "both"):
                try:
                    sql, _params, _path = sqlqa.generate_sql(question)
                    if not sqlqa.is_select_only(sql):
                        st.error("Generated query failed the safety guard and was not run.")
                    else:
                        columns, rows = sqlqa.run_sql(sql)
                        st.code(sql, language="sql")
                        if rows:
                            st.dataframe(
                                [dict(zip(columns, row)) for row in rows],
                                width="stretch",
                            )
                        else:
                            st.write("No results.")
                except Exception as exc:  # noqa: BLE001
                    st.error(f"SQL path failed: {exc}")
            if route in ("rag", "both"):
                if not index.chroma_available():
                    st.info(
                        "The vector index is unavailable (ChromaDB could not be "
                        "imported), so the semantic part of this answer is skipped."
                    )
                else:
                    try:
                        results = index.search(question)
                        if results:
                            for res in results[:5]:
                                meta = res["metadata"]
                                with st.container(border=True):
                                    st.markdown(
                                        f'<div class="tapal-card-head"><span>📰</span><div>'
                                        f'<p class="tapal-title">{_esc(meta.get("title") or "")}</p>'
                                        f'</div></div>',
                                        unsafe_allow_html=True,
                                    )
                                    st.caption(
                                        f"{meta.get('source') or ''}  ·  "
                                        f"{meta.get('locality') or 'Goa-wide'}  ·  "
                                        f"{meta.get('published') or ''}"
                                    )
                                    st.write(res["document"][:500])
                                    if meta.get("link"):
                                        st.link_button(
                                            "Read at source", meta["link"],
                                            width="stretch",
                                        )
                        else:
                            st.write("No matching articles.")
                    except Exception as exc:  # noqa: BLE001
                        st.error(f"RAG path failed: {exc}")

    with tab_brief:
        st.markdown(
            '<div class="tapal-kicker">Briefing</div>'
            '<div style="font-size:1.15rem;font-weight:800;margin-bottom:.5rem">'
            'Today in one line each</div>',
            unsafe_allow_html=True,
        )
        _render_briefing()

    with tab_pulse:
        st.markdown(
            '<div class="tapal-kicker">Pulse</div>'
            '<div style="font-size:1.15rem;font-weight:800;margin-bottom:.6rem">'
            'How Goa’s news is moving</div>',
            unsafe_allow_html=True,
        )
        _render_insights(snapshot)
        timeline = snapshot["timeline"]
        peak = max((t["count"] for t in timeline), default=0) or 1
        bars = "".join(
            f'<div style="flex:1;display:flex;flex-direction:column;align-items:center;gap:.3rem">'
            f'<div style="width:100%;height:{max(6, int(t["count"] / peak * 74))}px;'
            f'border-radius:6px 6px 2px 2px;'
            f'background:linear-gradient(180deg,#38bdf8,#1e3a5f)"></div>'
            f'<span style="font-size:.62rem;color:#94a3b8">{t["day"][5:]}</span></div>'
            for t in timeline
        )
        st.markdown(
            '<div class="tapal-panel"><div class="tapal-kicker">7-day activity</div>'
            f'<div style="display:flex;gap:.4rem;align-items:flex-end;height:96px;'
            f'margin-top:.5rem">{bars}</div></div>',
            unsafe_allow_html=True,
        )
        sentiment = snapshot["sentiment"]
        total_sent = sum(sentiment.values()) or 1
        sent_rows = "".join(
            f'<div class="tapal-src-row"><span>{name.title()}</span>'
            f'<span style="font-weight:700">{value} '
            f'<small style="color:#94a3b8">({value / total_sent * 100:.0f}%)</small></span></div>'
            for name, value in sentiment.items()
        )
        st.markdown(
            '<div class="tapal-panel"><div class="tapal-kicker">Sentiment mix</div>'
            f'{sent_rows}</div>',
            unsafe_allow_html=True,
        )


if __name__ == "__main__":
    main()
