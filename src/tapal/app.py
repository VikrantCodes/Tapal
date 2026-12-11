"""Tapal - Goa's news, dispatched on a map.

The dashboard is a dark, map-first instrument panel.  One idea drives the
whole interface: the map is the document and the stories are pinned to it.
Everything else - filters, the model picker, the briefing - is quiet chrome
around that.

Design language ("night deck")
------------------------------
* A deep navy canvas instead of the default white page.
* Hairline borders and backdrop blur instead of boxes and shadows.
* One cyan accent for anything interactive, one amber accent for the active
  place.  Nothing else is coloured.
* Type does the work: a large tight headline, small uppercase labels with
  wide tracking, and a serif wordmark.
* Motion is purposeful and short (160-220 ms), never decorative.

Layout
------
    top bar    wordmark | live ticker | model picker | provider status
    sidebar    filters only, plus a compact progress strip
    canvas     Map / Briefing / Pulse / Ask
               the map fills the width; the story feed sits beside it
"""

from __future__ import annotations

import html
import math
from collections import Counter
from datetime import datetime, timezone

import streamlit as st

from tapal import index, insights, progress, router, settings, sqlqa
from tapal.config import (
    CATEGORIES,
    CATEGORY_COLOURS,
    DEMO_MODE,
    MODEL_PROVIDER,
    SENTIMENTS,
)
from tapal.enrich import enrich
from tapal.hooks import hook_line
from tapal.llm import llm_available, provider_status
from tapal.mapview import empty_figure, goa_map_figure
from tapal.places import load_places, place_by_name
from tapal.providers import ProviderError, get_provider, set_active_model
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
    "crime": "◆", "accident": "▲", "govt_scheme": "▣", "tourism": "●",
    "civic": "⬢", "environment": "❋", "politics": "◈", "economy": "◐",
    "weather": "☁", "culture_sports": "✦", "other": "○",
}


# --------------------------------------------------------------------- state


def _init_state() -> None:
    defaults = {
        "category": [], "district": [], "taluka": [], "sentiment": [],
        "time_range": None, "search": "", "selected_locality": None,
        "zoom_level": "state", "selected_article_id": None,
        "time_range_label": "All time",
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)
    st.session_state.setdefault("xp_state", None)
    if st.session_state.xp_state is None:
        st.session_state.xp_state = progress.load_state()
    st.session_state.setdefault("model_choices", None)
    st.session_state.setdefault("provider_health", None)


def _xp() -> dict:
    return st.session_state.xp_state or progress.load_state()


def _record(event: str, value: str | None = None, once_per: str | None = None) -> list[str]:
    """Record a player event; returns newly earned badge keys.

    ``once_per`` makes an event idempotent: Streamlit re-renders every tab on
    each rerun, so "read the briefing" must not award XP on every pass.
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
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Playfair+Display:wght@600;700&family=JetBrains+Mono:wght@400;500&display=swap');

        :root {
          --ink:        #f1f5f9;
          --ink-dim:    #94a3b8;
          --ink-faint:  #64748b;
          --canvas:     #060a12;
          --canvas-2:   #0a1220;
          --surface:    rgba(255,255,255,0.035);
          --surface-2:  rgba(255,255,255,0.06);
          --hairline:   rgba(148,163,184,0.14);
          --hairline-2: rgba(148,163,184,0.26);
          --accent:     #38bdf8;
          --accent-dim: rgba(56,189,248,0.14);
          --live:       #fbbf24;
          --ok:         #34d399;
          --bad:        #f87171;
          --radius:     16px;
          --ease:       cubic-bezier(.22,.61,.36,1);
        }

        html, body, [class*="css"] { font-family: 'Inter', system-ui, sans-serif; }

        /* ---------- canvas ---------- */
        .stApp {
          background:
            radial-gradient(1100px 620px at 78% -12%, rgba(56,189,248,0.10), transparent 62%),
            radial-gradient(820px 520px at 4% 8%, rgba(99,102,241,0.08), transparent 58%),
            linear-gradient(180deg, #060a12 0%, #070d18 55%, #050810 100%);
          color: var(--ink);
        }
        .stApp h1, .stApp h2, .stApp h3, .stApp h4 { color: var(--ink); letter-spacing: -0.02em; }
        .stApp p, .stApp span, .stApp label, .stApp li { color: var(--ink-dim); }
        .stApp a { color: var(--accent); text-decoration: none; }
        .stApp a:hover { color: #7dd3fc; }
        section[data-testid="stSidebar"] {
          background: linear-gradient(180deg, rgba(10,18,32,0.92), rgba(6,10,18,0.92));
          border-right: 1px solid var(--hairline);
        }
        section[data-testid="stSidebar"] .stRadio label,
        section[data-testid="stSidebar"] .stSelectbox label,
        section[data-testid="stSidebar"] .stMultiSelect label,
        section[data-testid="stSidebar"] .stTextInput label { color: var(--ink-faint); }
        hr { border-color: var(--hairline); }

        /* ---------- top bar ---------- */
        .tp-top {
          display: flex; align-items: center; gap: 1.1rem;
          padding: .7rem 1.1rem; margin-bottom: .9rem;
          background: linear-gradient(120deg, rgba(255,255,255,0.055), rgba(255,255,255,0.02));
          border: 1px solid var(--hairline);
          border-radius: var(--radius);
          backdrop-filter: blur(16px);
        }
        .tp-brand {
          font-family: 'Playfair Display', Georgia, serif;
          font-size: 1.5rem; font-weight: 700; color: var(--ink);
          letter-spacing: -0.01em; line-height: 1;
          display: flex; align-items: baseline; gap: .5rem;
        }
        .tp-brand em {
          font-style: normal; font-family: 'Inter', sans-serif;
          font-size: .62rem; font-weight: 700; letter-spacing: .18em;
          text-transform: uppercase; color: var(--accent);
        }
        .tp-rule { width: 1px; height: 26px; background: var(--hairline-2); }
        .tp-ticker {
          flex: 1; min-width: 0; overflow: hidden;
          font-size: .82rem; color: var(--ink-dim);
          white-space: nowrap; text-overflow: ellipsis;
        }
        .tp-ticker b { color: var(--ink); font-weight: 600; }
        .tp-ticker .tp-live {
          display: inline-block; width: 6px; height: 6px; border-radius: 50%;
          background: var(--live); margin-right: .45rem; vertical-align: middle;
          animation: tpPulse 2.4s var(--ease) infinite;
        }
        @keyframes tpPulse {
          0%,100% { opacity: 1; box-shadow: 0 0 0 0 rgba(251,191,36,0.45); }
          50%     { opacity: .65; box-shadow: 0 0 0 5px rgba(251,191,36,0); }
        }
        .tp-status {
          display: inline-flex; align-items: center; gap: .42rem;
          font-size: .7rem; font-weight: 600; letter-spacing: .06em;
          text-transform: uppercase; color: var(--ink-faint);
          white-space: nowrap;
        }
        .tp-led { width: 7px; height: 7px; border-radius: 50%; background: var(--bad); }
        .tp-led.on { background: var(--ok); box-shadow: 0 0 8px rgba(52,211,153,0.7); }
        .tp-led.warn { background: var(--live); }

        /* ---------- sidebar ---------- */
        .tp-label {
          font-size: .62rem; font-weight: 700; letter-spacing: .16em;
          text-transform: uppercase; color: var(--ink-faint); margin-bottom: .4rem;
        }
        .tp-progress {
          background: linear-gradient(140deg, rgba(56,189,248,0.10), rgba(255,255,255,0.02));
          border: 1px solid var(--hairline); border-radius: 14px; padding: .8rem .85rem;
        }
        .tp-progress .tp-lvl {
          display: flex; justify-content: space-between; align-items: baseline;
          font-size: .78rem; color: var(--ink);
        }
        .tp-progress .tp-lvl b { color: var(--accent); font-weight: 700; }
        .tp-progress .tp-lvl span { font-size: .68rem; color: var(--ink-faint); }
        .tp-bar { height: 4px; border-radius: 99px; background: rgba(148,163,184,0.18); overflow: hidden; margin: .55rem 0 .5rem; }
        .tp-bar i { display: block; height: 100%; border-radius: 99px; background: linear-gradient(90deg, var(--accent), var(--live)); transition: width .5s var(--ease); }
        .tp-meta { display: flex; justify-content: space-between; font-size: .68rem; color: var(--ink-faint); }
        .tp-badges { display: flex; flex-wrap: wrap; gap: .3rem; margin-top: .55rem; }
        .tp-badge {
          font-size: .62rem; font-weight: 600; padding: .18rem .42rem; border-radius: 7px;
          background: rgba(255,255,255,0.04); color: var(--ink-faint);
          border: 1px solid var(--hairline);
        }
        .tp-badge.on {
          background: rgba(251,191,36,0.12); color: #fcd34d; border-color: rgba(251,191,36,0.34);
        }

        /* ---------- story cards ---------- */
        .tp-card {
          position: relative;
          background: linear-gradient(150deg, rgba(255,255,255,0.055), rgba(255,255,255,0.015));
          border: 1px solid var(--hairline);
          border-radius: var(--radius);
          padding: .95rem 1rem .95rem 1.05rem;
          margin-bottom: .6rem;
          transition: transform .2s var(--ease), border-color .2s, background .2s;
          transform-style: preserve-3d;
          perspective: 1000px;
          animation: tpIn .45s var(--ease) both;
        }
        .tp-card::before {
          content: ''; position: absolute; left: 0; top: 14px; bottom: 14px; width: 2px;
          border-radius: 0 2px 2px 0; background: var(--accent);
          opacity: .85;
        }
        .tp-card:hover {
          transform: translateY(-3px);
          border-color: var(--hairline-2);
          background: linear-gradient(150deg, rgba(255,255,255,0.085), rgba(255,255,255,0.025));
        }
        .tp-card.active {
          border-color: rgba(251,191,36,0.42);
          background: linear-gradient(150deg, rgba(251,191,36,0.09), rgba(255,255,255,0.02));
        }
        .tp-card.active::before { background: var(--live); }
        @keyframes tpIn {
          from { opacity: 0; transform: translateY(10px); }
          to   { opacity: 1; transform: translateY(0); }
        }
        .tp-card-head { display: flex; align-items: center; gap: .5rem; margin-bottom: .45rem; }
        .tp-dot { width: 6px; height: 6px; border-radius: 50%; flex: none; }
        .tp-cat {
          font-size: .62rem; font-weight: 700; letter-spacing: .13em;
          text-transform: uppercase;
        }
        .tp-when { margin-left: auto; font-size: .68rem; color: var(--ink-faint); font-variant-numeric: tabular-nums; }
        .tp-title {
          margin: 0 0 .4rem; font-size: 1.01rem; font-weight: 600;
          line-height: 1.34; color: var(--ink); letter-spacing: -0.012em;
        }
        .tp-hook {
          margin: 0 0 .55rem; font-size: .87rem; line-height: 1.5;
          color: var(--ink-dim); font-style: italic;
          padding-left: .6rem; border-left: 1px solid var(--hairline-2);
        }
        .tp-foot { display: flex; align-items: center; gap: .55rem; flex-wrap: wrap; font-size: .72rem; color: var(--ink-faint); }
        .tp-chip {
          display: inline-flex; align-items: center; gap: .3rem;
          padding: .16rem .5rem; border-radius: 999px;
          background: rgba(255,255,255,0.05); border: 1px solid var(--hairline);
          font-size: .68rem; font-weight: 500; color: var(--ink-dim);
        }
        .tp-chip.live { background: rgba(251,191,36,0.12); border-color: rgba(251,191,36,0.32); color: #fcd34d; }

        /* ---------- stat rail ---------- */
        .tp-stats {
          display: grid; grid-template-columns: repeat(auto-fit, minmax(118px, 1fr));
          gap: .55rem; margin-bottom: .9rem;
        }
        .tp-stat {
          background: var(--surface); border: 1px solid var(--hairline);
          border-radius: 13px; padding: .62rem .8rem;
          transition: border-color .2s, background .2s;
        }
        .tp-stat:hover { border-color: var(--hairline-2); background: var(--surface-2); }
        .tp-stat .v {
          font-size: 1.32rem; font-weight: 700; color: var(--ink); line-height: 1.1;
          font-variant-numeric: tabular-nums; letter-spacing: -0.02em;
        }
        .tp-stat .k {
          font-size: .6rem; font-weight: 700; letter-spacing: .14em;
          text-transform: uppercase; color: var(--ink-faint); margin-top: .2rem;
        }
        .tp-mix { display: flex; height: 5px; border-radius: 99px; overflow: hidden; margin-bottom: .9rem; background: rgba(148,163,184,0.12); }
        .tp-mix span { height: 100%; transition: width .6s var(--ease); }

        /* ---------- panel ---------- */
        .tp-panel {
          background: var(--surface); border: 1px solid var(--hairline);
          border-radius: var(--radius); padding: 1rem 1.1rem;
        }
        .tp-panel + .tp-panel { margin-top: .6rem; }
        .tp-row {
          display: flex; align-items: center; justify-content: space-between;
          gap: .6rem; padding: .34rem 0; border-bottom: 1px solid rgba(148,163,184,0.08);
          font-size: .8rem;
        }
        .tp-row:last-child { border-bottom: none; }
        .tp-row b { color: var(--ink); font-weight: 600; font-variant-numeric: tabular-nums; }
        .tp-rank {
          width: 18px; height: 18px; border-radius: 5px; display: inline-flex;
          align-items: center; justify-content: center; font-size: .6rem; font-weight: 800;
          background: var(--accent-dim); color: var(--accent); flex: none;
        }
        .tp-empty {
          text-align: center; padding: 2.4rem 1rem; color: var(--ink-faint);
          border: 1px dashed var(--hairline-2); border-radius: var(--radius); font-size: .86rem;
        }

        /* ---------- briefing ---------- */
        .tp-brief-head {
          display: flex; align-items: center; gap: .5rem;
          font-size: .64rem; font-weight: 700; letter-spacing: .16em; text-transform: uppercase;
          color: var(--ink-faint); padding-bottom: .45rem; margin-bottom: .5rem;
          border-bottom: 1px solid var(--hairline);
        }
        .tp-brief-item {
          display: block; text-decoration: none; color: inherit;
          padding: .5rem .6rem; border-radius: 11px; margin-bottom: .12rem;
          transition: background .16s, transform .16s var(--ease);
        }
        .tp-brief-item:hover { background: rgba(56,189,248,0.06); transform: translateX(5px); }
        .tp-brief-item b { display: block; font-size: .9rem; color: var(--ink); line-height: 1.36; font-weight: 500; }
        .tp-brief-item i { display: block; font-style: italic; font-size: .8rem; color: var(--ink-dim); margin-top: .15rem; }
        .tp-brief-item small { color: var(--ink-faint); font-size: .68rem; }

        /* ---------- widgets ---------- */
        .stTabs [data-baseweb="tab-list"] { gap: .1rem; border-bottom: 1px solid var(--hairline); }
        .stTabs [data-baseweb="tab"] {
          background: transparent; color: var(--ink-faint);
          padding: .45rem .95rem; font-weight: 600; font-size: .86rem;
          border-radius: 9px 9px 0 0;
        }
        .stTabs [aria-selected="true"] { color: var(--ink); background: rgba(255,255,255,0.05); }
        .stTabs [data-baseweb="tab-highlight"] { background: var(--accent); }
        div[data-testid="stMetricValue"] { font-weight: 700; }
        .stButton button, .stLinkButton a {
          border-radius: 9px; font-weight: 600; font-size: .78rem;
          border: 1px solid var(--hairline-2) !important;
          background: rgba(255,255,255,0.045) !important; color: var(--ink) !important;
          transition: all .16s var(--ease);
        }
        .stButton button:hover, .stLinkButton a:hover {
          border-color: var(--accent) !important; color: var(--accent) !important;
          transform: translateY(-1px);
        }
        .stButton button[kind="primary"], .stLinkButton a[kind="primary"] {
          background: var(--accent-dim) !important; border-color: rgba(56,189,248,0.42) !important;
          color: #7dd3fc !important;
        }
        .stTextInput input, .stSelectbox div[data-baseweb="select"] > div {
          background: rgba(255,255,255,0.04) !important;
          border-color: var(--hairline) !important; color: var(--ink) !important;
        }
        .stTextInput input:focus { border-color: var(--accent) !important; box-shadow: 0 0 0 1px var(--accent) !important; }
        .stPlotlyChart { border-radius: var(--radius); overflow: hidden; }
        div[data-testid="stExpander"] {
          border: 1px solid var(--hairline); border-radius: 12px; background: var(--surface);
        }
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
        return published[:16].replace("T", " ")
    delta = datetime.now(timezone.utc) - dt
    secs = int(delta.total_seconds())
    if secs < 60:
        return "now"
    if secs < 3600:
        return f"{secs // 60}m"
    if secs < 86400:
        return f"{secs // 3600}h"
    if secs < 604800:
        return f"{secs // 86400}d"
    return dt.strftime("%d %b")


def _esc(text: object) -> str:
    return html.escape(str(text if text is not None else ""))


def _category_colour(cat: str | None) -> str:
    return CATEGORY_COLOURS.get(cat or "other", "#94a3b8")


def _category_mark(cat: str | None) -> str:
    return CATEGORY_ICON.get(cat or "other", "○")


def _badge_toast(keys: list[str]) -> None:
    if not keys:
        return
    labels = ", ".join(progress.BADGES.get(k, {}).get("label", k) for k in keys)
    st.toast(f"Badge unlocked: {labels}", icon="🏅")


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
    return " › ".join(parts)


# -------------------------------------------------------------- model picker


def _available_models() -> tuple[list[str], str | None]:
    """Models the active provider serves, plus a message when it cannot."""
    try:
        provider = get_provider()
        health = provider.health()
        if not health.ok:
            return [], health.detail or health.error or "provider unreachable"
        models = health.models or ([provider.model] if provider.model else [])
        return models, None
    except ProviderError as exc:
        return [], str(exc)


def _apply_model_choice(model: str) -> None:
    """Make the chosen model the one the app uses, and remember it."""
    set_active_model(model)
    settings.set_selected_model(model)


def _render_model_picker() -> str:
    """Model picker rendered in the top bar. Returns the active model."""
    from tapal.config import MODEL_NAME

    models, problem = _available_models()
    remembered = settings.selected_model()

    if not models:
        st.markdown(
            f'<div class="tp-status"><span class="tp-led warn"></span>'
            f'{_esc(MODEL_PROVIDER)} offline</div>',
            unsafe_allow_html=True,
        )
        if problem:
            st.caption(problem)
        return remembered

    # Preference order: the choice the user made, then the configured
    # default, then whatever the provider serves first.
    if remembered and remembered in models:
        current = remembered
    elif MODEL_NAME and MODEL_NAME in models:
        current = MODEL_NAME
    else:
        current = models[0]

    column = st.columns([1, 5, 1])
    with column[0]:
        chosen = st.selectbox(
            "Model",
            models,
            index=models.index(current),
            key="model_picker",
            label_visibility="collapsed",
        )
    if chosen != st.session_state.get("applied_model"):
        _apply_model_choice(chosen)
        st.session_state["applied_model"] = chosen
    return chosen


# ------------------------------------------------------------------ top bar


def _render_topbar(headline: str, model: str) -> None:
    health = None
    for entry in provider_status()["health"]:
        if entry.provider == MODEL_PROVIDER:
            health = entry
            break
    state = "on" if health and health.ok else ("warn" if health else "")
    label = MODEL_PROVIDER
    if health and not health.ok:
        label = f"{MODEL_PROVIDER} offline"

    ticker = ""
    if headline:
        ticker = (
            '<span class="tp-live"></span><b>Now</b> &nbsp;'
            + _esc(headline)
        )

    left, middle, right = st.columns([1, 5, 1])
    with left:
        st.markdown(
            f"""
            <div class="tp-top" style="border-bottom-left-radius:0;border-top-right-radius:0;
                                        border-right:0;height:100%;align-items:center;">
              <div class="tp-brand">Tapal <em>Goa</em></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with middle:
        st.markdown(
            f"""
            <div class="tp-top" style="border-bottom-left-radius:0;border-top-right-radius:0;
                                        border-left:0;border-right:0;height:100%;align-items:center;">
              <div class="tp-ticker">{ticker}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(
            f"""
            <div class="tp-top" style="border-bottom-right-radius:0;border-top-left-radius:0;
                                        border-left:0;height:100%;align-items:center;
                                        justify-content:flex-end;">
              <div class="tp-status">
                <span class="tp-led {state}"></span>{_esc(label)}
                {_esc(model)}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ------------------------------------------------------------------ sidebar


def _render_progress_strip() -> None:
    summary = progress.progress_summary(_xp())
    badges = "".join(
        f'<span class="tp-badge {"on" if b["earned"] else ""}" '
        f'title="{_esc(b["hint"])}">{_esc(b["label"])}</span>'
        for b in summary["badges"]
    )
    st.markdown(
        f"""
        <div class="tp-progress">
          <div class="tp-lvl"><b>L{summary['level']} {_esc(summary['level_name'])}</b>
          <span>{summary['xp']} XP</span></div>
          <div class="tp-bar"><i style="width:{summary['level_pct']}%"></i></div>
          <div class="tp-meta"><span>🔥 {summary['streak']}d</span>
          <span>📍 {summary['localities']}</span>
          <span>📰 {summary['articles_opened']}</span></div>
          <div class="tp-badges">{badges}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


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


def _render_sidebar(places) -> None:
    with st.sidebar:
        _render_progress_strip()
        st.markdown('<div class="tp-label" style="margin-top:1rem">Filters</div>',
                    unsafe_allow_html=True)

        cats = distinct(column="category")
        dists = distinct(column="district")
        talukas = sorted({p["taluka"] for p in places if p.get("taluka")})

        st.multiselect(
            "Category", options=[c for c in CATEGORIES if c in cats], key="category",
            format_func=lambda c: f"{CATEGORY_ICON.get(c, '○')}  {c.replace('_', ' ').title()}",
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
            key="time_range_label",
        )
        st.session_state.time_range = dict(TIME_OPTIONS)[st.session_state.time_range_label]
        st.text_input("Search", key="search", placeholder="Search headlines…")

        c1, c2 = st.columns(2)
        with c1:
            st.button("Reset", width="stretch", on_click=_reset_filters)
        with c2:
            if st.button(
                "Scrape", width="stretch", type="primary", disabled=DEMO_MODE,
            ):
                _run_scrape()
        st.caption(DISCLAIMER)


# -------------------------------------------------------------- stat rail


def _render_stat_rail(snapshot: dict) -> None:
    overview = snapshot["overview"]
    mix = snapshot["category_mix"]
    stats = [
        ("Stories", f"{overview['total']:,}"),
        ("Places", f"{overview['localities']:,}"),
        ("Sources", f"{overview['sources']:,}"),
        ("Pinned", f"{overview['located_pct']:.0f}%"),
        ("Latest", (overview["latest"] or "—")[:10]),
    ]
    cards = "".join(
        f'<div class="tp-stat"><div class="v">{_esc(v)}</div>'
        f'<div class="k">{_esc(k)}</div></div>'
        for k, v in stats
    )
    bar = "".join(
        f'<span style="width:{r["pct"]}%;background:{_category_colour(r["category"])}"></span>'
        for r in mix
    )
    st.markdown(
        f'<div class="tp-stats">{cards}</div><div class="tp-mix">{bar}</div>',
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------- story card


def _story_card(a) -> None:
    cat = a.get("category") or "other"
    colour = _category_colour(cat)
    loc = a.get("locality") or "Goa-wide"
    title = _esc(a["title"])
    if len(title) > 124:
        title = title[:121] + "…"
    hook = _esc(hook_line(a))
    source = _esc(a.get("source") or "")
    when = _esc(_relative_time(a.get("published")))
    active = st.session_state.get("selected_article_id") == a.get("id")
    cls = "tp-card active" if active else "tp-card"

    with st.container():
        st.markdown(
            f"""
            <div class="{cls}">
              <div class="tp-card-head">
                <span class="tp-dot" style="background:{colour}"></span>
                <span class="tp-cat" style="color:{colour}">{_category_mark(cat)} {_esc(cat.replace("_", " "))}</span>
                <span class="tp-when">{when}</span>
              </div>
              <p class="tp-title">{title}</p>
              {f'<p class="tp-hook">{hook}</p>' if hook else ''}
              <div class="tp-foot">
                <span class="tp-chip">{source}</span>
                <span class="tp-chip">📍 {_esc(loc)}</span>
                {'<span class="tp-chip live">● On the map</span>' if active else ''}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        c1, c2 = st.columns([1, 1])
        with c1:
            if st.button(
                "Show on map", key=f"map_{a['id']}", width="stretch",
                type="primary" if active else "secondary",
            ):
                _select_article(a["id"], loc)
        with c2:
            if st.button("Read story", key=f"read_{a['id']}", width="stretch"):
                _record("article")
                st.session_state.selected_article_id = a["id"]
                st.markdown(
                    f'<div class="tp-panel" style="margin-top:.4rem">'
                    f'<div class="tp-label">Headline</div>'
                    f'<b style="color:var(--ink);line-height:1.45">{_esc(a["title"])}</b>'
                    f'<div style="margin-top:.55rem">'
                    f'<a href="{_esc(a.get("link") or "#")}" target="_blank" '
                    f'style="font-weight:600">Open at source →</a>'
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


# --------------------------------------------------------------- map figure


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
    # locality that is missing from places.json must never crash the map.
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
            x = lon * cos
            fig.update_xaxes(range=[x - span, x + span])
            fig.update_yaxes(range=[lat - span, lat + span], scaleanchor="x")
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


# ---------------------------------------------------------------- side panels


def _render_insights(snapshot: dict) -> None:
    col1, col2 = st.columns(2)
    with col1:
        rows = "".join(
            f'<div class="tp-row"><span>{_esc(r["taluka"])}</span>'
            f'<b style="color:{_category_colour(r["category"])}">{r["count"]}</b></div>'
            for r in snapshot["hotspots"]
        ) or '<div class="tp-empty">No taluka data yet</div>'
        st.markdown(
            '<div class="tp-panel"><div class="tp-label">Hotspots</div>'
            f'{rows}</div>',
            unsafe_allow_html=True,
        )
    with col2:
        rows = "".join(
            f'<div class="tp-row"><span>{_esc(r["source"])}</span>'
            f'<b>{r["count"]}</b></div>'
            for r in snapshot["sources"]
        ) or '<div class="tp-empty">No sources yet</div>'
        st.markdown(
            '<div class="tp-panel"><div class="tp-label">Source health</div>'
            f'{rows}</div>',
            unsafe_allow_html=True,
        )


def _render_briefing() -> None:
    """Briefing rendered as styled cards: one short hook line per story."""
    from tapal.brief import briefing_payload

    payload = briefing_payload()
    if not payload["groups"]:
        st.markdown(
            '<div class="tp-empty">No articles yet — run <b>tapal scrape</b> '
            'or use <b>tapal demo</b>.</div>',
            unsafe_allow_html=True,
        )
        return
    _record("briefing", once_per="briefing")
    st.markdown(
        f'<div class="tp-label">{payload["total"]} stories · '
        f'{len(payload["groups"])} categories</div>',
        unsafe_allow_html=True,
    )
    for group in payload["groups"]:
        colour = _category_colour(group["category"])
        items = "".join(
            f'<a class="tp-brief-item" href="{_esc(item["link"])}" target="_blank">'
            f'<b>{_esc(item["title"])}</b>'
            + (f'<i>{_esc(item["hook"])}</i>' if item["hook"] else "")
            + f'<small>{_esc(item["source"])} · {_esc(item["when"])} · '
              f'📍 {_esc(item["locality"])}</small></a>'
            for item in group["items"]
        )
        st.markdown(
            f'<div class="tp-panel" style="margin-bottom:.55rem">'
            f'<div class="tp-brief-head">'
            f'<span style="color:{colour}">{_category_mark(group["category"])}</span>'
            f'<span>{_esc(group["category"].replace("_", " "))}</span>'
            f'<span style="margin-left:auto">{group["count"]}</span>'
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

    # The model the user picked is applied before anything calls the LLM.
    remembered = settings.selected_model()
    if remembered and remembered != st.session_state.get("applied_model"):
        set_active_model(remembered)
        st.session_state["applied_model"] = remembered
    headline = ""
    if not snapshot["overview"]["total"]:
        headline = "No stories yet — press Scrape to pull the latest from Goa."
    else:
        recent = get_articles(order_by="published DESC")
        if not recent.empty:
            headline = str(recent.iloc[0]["title"])

    _render_topbar(headline, st.session_state.get("applied_model") or remembered)
    _render_model_picker()

    _render_stat_rail(snapshot)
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

    tab_map, tab_brief, tab_pulse, tab_ask = st.tabs(
        ["Map", "Briefing", "Pulse", "Ask"]
    )

    with tab_map:
        map_col, panel_col = st.columns([3, 2], vertical_alignment="top")
        with map_col:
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
                st.markdown(
                    f'<div class="tp-label">Dispatch</div>'
                    f'<div style="font-size:1.22rem;font-weight:700;letter-spacing:-.02em;'
                    f'color:var(--ink);margin-bottom:.15rem">📍 {_esc(selected)}</div>'
                    f'<div style="font-size:.72rem;color:var(--ink-faint);margin-bottom:.7rem">'
                    f'{_esc(breadcrumb(selected, places))}</div>',
                    unsafe_allow_html=True,
                )
                sub = df[df["locality"] == selected]
                st.markdown(
                    f'<div class="tp-label">{len(sub)} stories pinned here</div>',
                    unsafe_allow_html=True,
                )
                for _, article in sub.iterrows():
                    _story_card(article)
                if st.button("Clear selection", key="clear_sel", width="stretch"):
                    st.session_state.selected_locality = None
                    st.session_state.selected_article_id = None
                    st.session_state.zoom_level = "state"
                    st.rerun()
            else:
                st.markdown(
                    '<div class="tp-label">Latest dispatches</div>',
                    unsafe_allow_html=True,
                )
                recent = df[df["locality"] != "Goa-wide"].head(12)
                if recent.empty:
                    st.markdown(
                        '<div class="tp-empty">No articles yet — run '
                        '<b>tapal scrape</b> or <b>tapal demo</b>.</div>',
                        unsafe_allow_html=True,
                    )
                for _, article in recent.iterrows():
                    _story_card(article)

        goa_wide = df[df["locality"] == "Goa-wide"]
        if not goa_wide.empty:
            st.markdown(
                '<div class="tp-panel" style="margin-top:.8rem">'
                '<div class="tp-label">Statewide</div>'
                '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));'
                'gap:.35rem">'
                + "".join(
                    f'<a class="tp-brief-item" href="{_esc(article["link"])}" target="_blank">'
                    f'<b>{_esc(article["title"])}</b>'
                    f'<small>{_esc(article.get("source") or "")} · '
                    f'{_esc(article.get("published") or "")}</small></a>'
                    for _, article in goa_wide.head(9).iterrows()
                )
                + '</div></div>',
                unsafe_allow_html=True,
            )

    with tab_brief:
        _render_briefing()

    with tab_pulse:
        _render_insights(snapshot)
        timeline = snapshot["timeline"]
        peak = max((t["count"] for t in timeline), default=0) or 1
        bars = "".join(
            f'<div style="flex:1;display:flex;flex-direction:column;align-items:center;gap:.35rem">'
            f'<div style="width:100%;height:{max(6, int(t["count"] / peak * 74))}px;'
            f'border-radius:5px 5px 2px 2px;'
            f'background:linear-gradient(180deg,#38bdf8,#1e293b)"></div>'
            f'<span style="font-size:.6rem;color:#64748b">{t["day"][5:]}</span></div>'
            for t in timeline
        )
        st.markdown(
            '<div class="tp-panel" style="margin-top:.6rem">'
            '<div class="tp-label">7-day activity</div>'
            f'<div style="display:flex;gap:.45rem;align-items:flex-end;height:96px;'
            f'margin-top:.6rem">{bars}</div></div>',
            unsafe_allow_html=True,
        )
        sentiment = snapshot["sentiment"]
        total_sent = sum(sentiment.values()) or 1
        sent_rows = "".join(
            f'<div class="tp-row"><span>{name.title()}</span>'
            f'<b>{value} <small style="color:#64748b">'
            f'({value / total_sent * 100:.0f}%)</small></b></div>'
            for name, value in sentiment.items()
        )
        st.markdown(
            '<div class="tp-panel"><div class="tp-label">Sentiment mix</div>'
            f'{sent_rows}</div>',
            unsafe_allow_html=True,
        )

    with tab_ask:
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
                f'<div class="tp-panel" style="padding:.55rem .8rem;margin-bottom:.7rem">'
                f'<span class="tp-label" style="margin:0">Route</span> '
                f'<b style="color:var(--accent);font-size:.78rem">{_esc(route)}</b></div>',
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
                                        f'<div class="tp-card-head"><span>◆</span><div>'
                                        f'<p class="tp-title">'
                                        f'{_esc(meta.get("title") or "")}</p></div></div>',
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


if __name__ == "__main__":
    main()
