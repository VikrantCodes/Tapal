"""Tapal - Goa's news, dispatched on a map.

The dashboard is a map-first news desk.  The map is the document and the
stories are pinned to it; everything else is quiet chrome around that.

Two themes, one set of tokens
-----------------------------
``tapal.theme`` holds both palettes.  Dark mode is pitch black with white
text, light mode is pure white with black text.  The same tokens drive the
CSS and the map figure, so switching the theme restyles both at once and
they can never drift apart.

Layout
------
    header     wordmark | ticker | refresh | theme | model | provider health
    strip      a thin scrolling headline strip, latest story first
    sidebar    filters and corpus metrics
    canvas     Map / Briefing / Pulse / Ask
"""

from __future__ import annotations

import html
import math
from collections import Counter
from datetime import datetime, timezone

import streamlit as st

from tapal import index, insights, router, settings, sqlqa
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
from tapal.store import (
    backfill_locations,
    clean_and_store,
    distinct,
    get_articles,
    repair_summaries,
)
from tapal.theme import Theme, get_theme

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
    st.session_state.setdefault("dark_mode", True)
    st.session_state.setdefault("model_choices", None)
    st.session_state.setdefault("refresh_log", "")


def _theme() -> Theme:
    return get_theme(bool(st.session_state.get("dark_mode", True)))


def _esc(text: object) -> str:
    return html.escape(str(text if text is not None else ""))


def _category_colour(cat: str | None) -> str:
    return CATEGORY_COLOURS.get(cat or "other", "#9A9A9A")


def _category_mark(cat: str | None) -> str:
    return CATEGORY_ICON.get(cat or "other", "○")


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


# ----------------------------------------------------------------- css system


def _inject_css(theme: Theme) -> None:
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Playfair+Display:wght@600;700&family=JetBrains+Mono:wght@400;500&display=swap');

        :root {{
          {theme.css_variables()}
        }}

        html, body, [class*="css"] {{ font-family: 'Inter', system-ui, sans-serif; }}

        /* ---------- canvas ---------- */
        /* The whole chain is painted, so no white shows through anywhere:
           html, body, the app container and the view container. */
        html, body {{
          background: {theme.bg} !important;
          color: {theme.text};
          color-scheme: {theme.name};
        }}
        [data-testid="stAppViewContainer"],
        [data-testid="stAppViewContainer"] > .main,
        section.main, .main {{
          background: {theme.bg} !important;
          color: {theme.text};
        }}
        .stApp {{
          background: {theme.bg} !important;
          color: {theme.text};
        }}
        .stApp h1, .stApp h2, .stApp h3, .stApp h4 {{ color: {theme.text}; letter-spacing: -0.02em; }}
        .stApp p, .stApp span, .stApp label, .stApp li {{ color: {theme.muted}; }}
        .stApp a {{ color: {theme.text}; text-decoration: none; }}
        .stApp a:hover {{ opacity: .75; }}

        /* Streamlit chrome: hide the header/toolbar so no white bar bleeds in. */
        [data-testid="stHeader"] {{ background: transparent; height: 0; visibility: hidden; }}
        [data-testid="stToolbar"] {{ display: none; }}
        [data-testid="stDecoration"] {{ display: none; }}
        [data-testid="stStatusWidget"] {{ display: none; }}
        [data-testid="stMainBlockContainer"] {{ padding-top: 1.1rem; padding-bottom: 2rem; }}

        section[data-testid="stSidebar"],
        section[data-testid="stSidebar"] > div,
        section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {{
          background: {theme.bg} !important;
          border-right: 1px solid {theme.border};
        }}
        section[data-testid="stSidebar"] .stRadio label,
        section[data-testid="stSidebar"] .stSelectbox label,
        section[data-testid="stSidebar"] .stMultiSelect label,
        section[data-testid="stSidebar"] .stTextInput label {{ color: {theme.muted}; }}
        hr {{ border-color: {theme.border}; }}
        .stCaption {{ color: {theme.muted}; }}

        /* ---------- widgets ---------- */
        .stTextInput input,
        .stTextArea textarea {{
          background: {theme.surface} !important;
          border: 1px solid {theme.border} !important;
          color: {theme.text} !important;
          border-radius: 9px !important;
        }}
        .stTextInput input::placeholder {{ color: {theme.muted}; opacity: .75; }}
        .stTextInput input:focus {{
          border-color: {theme.border_strong} !important;
          box-shadow: 0 0 0 1px {theme.border_strong} !important;
        }}
        div[data-baseweb="select"] > div {{
          background: {theme.surface} !important;
          border: 1px solid {theme.border} !important;
          border-radius: 9px !important;
          color: {theme.text} !important;
        }}
        div[data-baseweb="select"] svg {{ fill: {theme.muted}; }}
        div[data-baseweb="popover"] [role="listbox"],
        [data-testid="stSelectboxVirtualDropdown"] [role="listbox"] {{
          background: {theme.surface} !important;
          border: 1px solid {theme.border_strong} !important;
          color: {theme.text} !important;
        }}
        [data-testid="stSelectboxVirtualDropdown"] [role="option"] {{ color: {theme.text} !important; }}
        [data-testid="stSelectboxVirtualDropdown"] [role="option"]:hover {{ background: {theme.surface_alt} !important; }}
        [data-testid="stMultiSelect"] [data-baseweb="select"] > div {{
          background: {theme.surface} !important;
          border: 1px solid {theme.border} !important;
        }}
        [data-testid="stMultiSelect"] [data-baseweb="tag"] {{
          background: {theme.surface_alt} !important;
          border: 1px solid {theme.border_strong} !important;
          color: {theme.text} !important;
        }}
        [data-testid="stMultiSelect"] svg {{ fill: {theme.muted}; }}

        .stButton button, .stLinkButton a, .stDownloadButton button {{
          background: {theme.surface} !important;
          border: 1px solid {theme.border} !important;
          color: {theme.text} !important;
          border-radius: 9px !important;
          font-weight: 600 !important;
          font-size: .78rem !important;
          transition: all .16s cubic-bezier(.22,.61,.36,1);
        }}
        .stButton button:hover, .stLinkButton a:hover {{
          border-color: {theme.border_strong} !important;
          color: {theme.text} !important;
          transform: translateY(-1px);
        }}
        .stButton button[kind="primary"], .stLinkButton a[kind="primary"] {{
          background: {theme.text} !important;
          border-color: {theme.text} !important;
          color: {theme.bg} !important;
        }}
        .stButton button[kind="primary"]:hover {{ opacity: .88; }}
        .stButton button:disabled {{ opacity: .38; }}

        .stTabs [data-baseweb="tab-list"] {{ gap: .1rem; border-bottom: 1px solid {theme.border}; }}
        .stTabs [data-baseweb="tab"] {{
          background: transparent; color: {theme.muted};
          padding: .42rem .95rem; font-weight: 600; font-size: .86rem;
        }}
        .stTabs [aria-selected="true"] {{ color: {theme.text}; background: {theme.surface}; }}
        .stTabs [data-baseweb="tab-highlight"] {{ background: {theme.text}; }}
        div[data-testid="stMetricValue"] {{ font-weight: 700; color: {theme.text}; }}
        div[data-testid="stMetricLabel"] {{ color: {theme.muted}; }}
        [data-testid="stDataFrame"] {{ border: 1px solid {theme.border}; border-radius: 10px; }}
        div[data-testid="stExpander"] {{
          border: 1px solid {theme.border}; border-radius: 12px; background: {theme.surface};
        }}
        [data-testid="stPopoverBody"],
        [data-testid="stPopoverHeader"] {{
          background: {theme.surface} !important;
          color: {theme.text} !important;
          border: 1px solid {theme.border_strong};
        }}
        [data-testid="stTooltipHoverTarget"] {{
          background: {theme.surface} !important;
          color: {theme.text} !important;
          border: 1px solid {theme.border_strong} !important;
        }}

        /* ---------- header ---------- */
        .tp-header {{
          display: flex; align-items: center; gap: 1rem;
          padding: .62rem .95rem; margin-bottom: .5rem;
          background: {theme.surface};
          border: 1px solid {theme.border};
          border-radius: 14px;
        }}
        .tp-brand {{
          font-family: 'Playfair Display', Georgia, serif;
          font-size: 1.42rem; font-weight: 700; color: {theme.text};
          letter-spacing: -0.01em; line-height: 1;
          display: flex; align-items: baseline; gap: .5rem; flex: none;
        }}
        .tp-brand em {{
          font-style: normal; font-family: 'Inter', sans-serif;
          font-size: .58rem; font-weight: 700; letter-spacing: .2em;
          text-transform: uppercase; color: {theme.muted};
        }}
        .tp-summary {{
          flex: 1; min-width: 0; font-size: .8rem; color: {theme.muted};
          white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
        }}
        .tp-summary b {{ color: {theme.text}; font-weight: 600; }}
        .tp-health {{
          display: inline-flex; align-items: center; gap: .4rem;
          font-size: .68rem; font-weight: 600; letter-spacing: .05em;
          text-transform: uppercase; color: {theme.muted}; white-space: nowrap;
        }}
        .tp-led {{ width: 7px; height: 7px; border-radius: 50%; background: {theme.muted}; flex: none; }}
        .tp-led.on {{ background: #22C55E; box-shadow: 0 0 8px rgba(34,197,94,.7); }}
        .tp-led.off {{ background: #EF4444; }}

        /* ---------- headline strip ---------- */
        .tp-strip {{
          display: flex; align-items: center; gap: .8rem;
          height: 30px; margin-bottom: .75rem; padding: 0 .85rem;
          background: {theme.surface};
          border: 1px solid {theme.border};
          border-radius: 10px; overflow: hidden;
        }}
        .tp-strip-label {{
          font-size: .56rem; font-weight: 800; letter-spacing: .18em;
          text-transform: uppercase; color: {theme.text};
          display: inline-flex; align-items: center; gap: .35rem; flex: none;
        }}
        .tp-strip-label i {{
          width: 5px; height: 5px; border-radius: 50%; background: {theme.text};
          animation: tpPulse 2.2s ease-in-out infinite;
        }}
        @keyframes tpPulse {{ 0%,100% {{ opacity: 1; }} 50% {{ opacity: .3; }} }}
        .tp-marquee {{ flex: 1; min-width: 0; overflow: hidden; }}
        .tp-marquee-track {{
          display: inline-flex; gap: 2.4rem; white-space: nowrap;
          animation: tpScroll 64s linear infinite;
          will-change: transform;
        }}
        .tp-marquee:hover .tp-marquee-track {{ animation-play-state: paused; }}
        @keyframes tpScroll {{ from {{ transform: translateX(0); }} to {{ transform: translateX(-50%); }} }}
        .tp-marquee-item {{
          font-size: .74rem; color: {theme.muted}; pointer-events: none;
          display: inline-flex; align-items: center; gap: .45rem;
        }}
        .tp-marquee-item b {{ color: {theme.text}; font-weight: 600; }}
        .tp-marquee-item.latest b {{ color: {theme.text}; }}
        .tp-marquee-item.latest::before {{
          content: 'LATEST'; font-size: .52rem; font-weight: 800; letter-spacing: .14em;
          color: {theme.bg}; background: {theme.text}; padding: .08rem .3rem; border-radius: 4px;
        }}

        /* ---------- sidebar ---------- */
        .tp-label {{
          font-size: .58rem; font-weight: 700; letter-spacing: .16em;
          text-transform: uppercase; color: {theme.muted}; margin-bottom: .45rem;
        }}
        .tp-metrics {{ border: 1px solid {theme.border}; border-radius: 13px; overflow: hidden; }}
        .tp-metric {{
          display: flex; align-items: baseline; justify-content: space-between;
          gap: .6rem; padding: .48rem .75rem;
          border-bottom: 1px solid {theme.border};
          font-size: .78rem; color: {theme.muted};
        }}
        .tp-metric:last-child {{ border-bottom: none; }}
        .tp-metric b {{
          color: {theme.text}; font-weight: 600; font-variant-numeric: tabular-nums;
        }}

        /* ---------- story cards ---------- */
        .tp-card {{
          position: relative;
          background: {theme.surface};
          border: 1px solid {theme.border};
          border-radius: 14px;
          padding: .85rem .95rem .85rem 1rem;
          margin-bottom: .55rem;
          transition: border-color .2s, background .2s, transform .2s cubic-bezier(.22,.61,.36,1);
          animation: tpIn .45s cubic-bezier(.22,.61,.36,1) both;
        }}
        .tp-card::before {{
          content: ''; position: absolute; left: 0; top: 12px; bottom: 12px; width: 2px;
          border-radius: 0 2px 2px 0; background: var(--tp-cat, {theme.muted}); opacity: .9;
        }}
        .tp-card:hover {{
          border-color: {theme.border_strong};
          transform: translateY(-2px);
        }}
        .tp-card.active {{ border-color: {theme.text}; }}
        @keyframes tpIn {{ from {{ opacity: 0; transform: translateY(8px); }} to {{ opacity: 1; transform: translateY(0); }} }}
        .tp-card-head {{ display: flex; align-items: center; gap: .5rem; margin-bottom: .4rem; }}
        .tp-dot {{ width: 6px; height: 6px; border-radius: 50%; flex: none; }}
        .tp-cat {{
          font-size: .6rem; font-weight: 700; letter-spacing: .13em; text-transform: uppercase;
        }}
        .tp-when {{ margin-left: auto; font-size: .66rem; color: {theme.muted}; font-variant-numeric: tabular-nums; }}
        .tp-title {{
          margin: 0 0 .35rem; font-size: .98rem; font-weight: 600;
          line-height: 1.34; color: {theme.text}; letter-spacing: -0.01em;
        }}
        .tp-hook {{
          margin: 0 0 .5rem; font-size: .85rem; line-height: 1.5;
          color: {theme.muted}; font-style: italic;
          padding-left: .55rem; border-left: 1px solid {theme.border};
        }}
        .tp-foot {{ display: flex; align-items: center; gap: .45rem; flex-wrap: wrap; font-size: .7rem; color: {theme.muted}; }}
        .tp-chip {{
          display: inline-flex; align-items: center; gap: .28rem;
          padding: .13rem .45rem; border-radius: 999px;
          background: {theme.surface_alt}; border: 1px solid {theme.border};
          font-size: .66rem; color: {theme.muted};
        }}
        .tp-chip.live {{ background: {theme.text}; border-color: {theme.text}; color: {theme.bg}; }}

        /* ---------- panels ---------- */
        .tp-panel {{
          background: {theme.surface}; border: 1px solid {theme.border};
          border-radius: 14px; padding: .9rem 1rem;
        }}
        .tp-panel + .tp-panel {{ margin-top: .5rem; }}
        .tp-row {{
          display: flex; align-items: center; justify-content: space-between;
          gap: .6rem; padding: .32rem 0; border-bottom: 1px solid {theme.border};
          font-size: .78rem; color: {theme.muted};
        }}
        .tp-row:last-child {{ border-bottom: none; }}
        .tp-row b {{ color: {theme.text}; font-weight: 600; font-variant-numeric: tabular-nums; }}
        .tp-empty {{
          text-align: center; padding: 2.2rem 1rem; color: {theme.muted};
          border: 1px dashed {theme.border_strong}; border-radius: 14px; font-size: .84rem;
        }}
        .tp-demo {{
          display: flex; align-items: center; gap: .5rem;
          font-size: .68rem; font-weight: 600; letter-spacing: .06em; text-transform: uppercase;
          color: {theme.bg}; background: {theme.text};
          border-radius: 8px; padding: .3rem .6rem; margin-bottom: .6rem;
        }}

        /* ---------- briefing ---------- */
        .tp-brief-head {{
          display: flex; align-items: center; gap: .5rem;
          font-size: .62rem; font-weight: 700; letter-spacing: .15em; text-transform: uppercase;
          color: {theme.muted}; padding-bottom: .4rem; margin-bottom: .45rem;
          border-bottom: 1px solid {theme.border};
        }}
        .tp-brief-item {{
          display: block; text-decoration: none; color: inherit;
          padding: .45rem .55rem; border-radius: 10px; margin-bottom: .1rem;
          transition: background .16s, transform .16s cubic-bezier(.22,.61,.36,1);
        }}
        .tp-brief-item:hover {{ background: {theme.surface_alt}; transform: translateX(5px); }}
        .tp-brief-item b {{ display: block; font-size: .88rem; color: {theme.text}; line-height: 1.36; font-weight: 500; }}
        .tp-brief-item i {{ display: block; font-style: italic; font-size: .78rem; color: {theme.muted}; margin-top: .12rem; }}
        .tp-brief-item small {{ color: {theme.muted}; font-size: .66rem; }}

        /* ---------- legend (outside the map) ---------- */
        .tp-legend {{ display: flex; flex-wrap: wrap; gap: .3rem .8rem; }}
        .tp-legend-item {{
          display: inline-flex; align-items: center; gap: .35rem;
          font-size: .7rem; color: {theme.muted}; white-space: nowrap;
        }}
        .tp-legend-item i {{ width: 8px; height: 8px; border-radius: 50%; display: inline-block; }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# ------------------------------------------------------- headline strip + sync


def _render_headline_strip(headlines: list[str]) -> None:
    """A thin strip of scrolling headlines; the latest one is highlighted."""
    if not headlines:
        return

    def item(title: str, latest: bool) -> str:
        return (
            f'<span class="tp-marquee-item{" latest" if latest else ""}">'
            f"<b>{_esc(title)}</b></span>"
        )

    # The track is duplicated so the loop is seamless, but only the first
    # copy carries the LATEST marker - otherwise it would show twice.
    first = "".join(item(t, i == 0) for i, t in enumerate(headlines))
    second = "".join(item(t, False) for t in headlines)
    st.markdown(
        f"""
        <div class="tp-strip">
          <span class="tp-strip-label"><i></i>Latest</span>
          <div class="tp-marquee"><div class="tp-marquee-track">{first}{second}</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_sync_bridge() -> None:
    """Client-side bridge: hovering or scrolling a card highlights its pin.

    The script runs inside a same-origin iframe, so it can reach the page
    DOM.  It only touches Plotly directly - no Streamlit rerun is triggered,
    so scrolling stays smooth.
    """
    import streamlit.components.v1 as components

    components.html(
        """
        <script>
        (function () {
          // The iframe is same-origin with the page, so the script can reach
          // the parent DOM and the parent's Plotly instance.  Everything here
          // is client side: no Streamlit rerun is triggered, so scrolling
          // stays smooth.
          const parentDoc = window.parent.document;
          const parentWin = window.parent;
          if (!parentDoc) return;
          if (parentDoc.getElementById("tapal-sync-ready")) return;
          const marker = parentDoc.createElement("div");
          marker.id = "tapal-sync-ready";
          marker.style.display = "none";
          parentDoc.body.appendChild(marker);

          function plots() {
            return Array.from(parentDoc.querySelectorAll(".js-plotly-plot"));
          }

          function pinIndex(plot, locality) {
            const data = plot.data || [];
            for (let i = 0; i < data.length; i++) {
              const custom = data[i].customdata;
              if (!custom) continue;
              for (let j = 0; j < custom.length; j++) {
                const row = custom[j];
                if (row && row[0] === locality) return {curve: i, point: j};
              }
            }
            return null;
          }

          function emphasise(locality) {
            if (!locality || !parentWin.Plotly || !parentWin.Plotly.Fx) return;
            plots().forEach(function (plot) {
              const found = pinIndex(plot, locality);
              if (!found) return;
              try {
                parentWin.Plotly.Fx.hover(plot, [
                  {curveNumber: found.curve, pointNumber: found.point}
                ]);
              } catch (e) { /* the plot may not be ready yet */ }
            });
          }

          function clearEmphasis() {
            if (!parentWin.Plotly || !parentWin.Plotly.Fx) return;
            plots().forEach(function (plot) {
              try { parentWin.Plotly.Fx.unhover(plot); } catch (e) { /* ignore */ }
            });
          }

          parentDoc.addEventListener("mouseover", function (event) {
            const target = event.target;
            const card = target && target.closest ? target.closest("[data-locality]") : null;
            if (!card) return;
            emphasise(card.getAttribute("data-locality"));
          }, true);

          parentDoc.addEventListener("mouseout", function (event) {
            const target = event.target;
            const card = target && target.closest ? target.closest("[data-locality]") : null;
            if (!card) return;
            clearEmphasis();
          }, true);

          // Scroll focus: a card that fills the viewport highlights its pin.
          if (parentWin.IntersectionObserver) {
            const observer = new parentWin.IntersectionObserver(function (entries) {
              entries.forEach(function (entry) {
                if (!entry.isIntersecting) return;
                emphasise(entry.target.getAttribute("data-locality"));
              });
            }, {threshold: 0.7});
            // Cards are replaced on every rerun, so keep re-binding them.
            parentWin.setInterval(function () {
              parentDoc.querySelectorAll("[data-locality]").forEach(function (el) {
                if (!el.dataset.tapalObserved) {
                  el.dataset.tapalObserved = "1";
                  observer.observe(el);
                }
              });
            }, 800);
          }
        })();
        </script>
        """,
        height=0,
    )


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


# --------------------------------------------------------------------- header


def _render_header(snapshot: dict, headline: str) -> None:
    """One row: brand, summary, refresh, theme, model, provider health."""
    overview = snapshot["overview"]
    updated = (overview.get("latest") or "")[:16].replace("T", " ")
    summary = (
        f"<b>{overview['total']:,}</b> stories · <b>{overview['sources']:,}</b> sources"
        f" · <b>{overview['localities']:,}</b> places"
        + (f" · updated {updated}" if updated else "")
    )

    health = None
    for entry in provider_status()["health"]:
        if entry.provider == MODEL_PROVIDER:
            health = entry
            break
    state = "on" if health and health.ok else "off"
    label = MODEL_PROVIDER if health and health.ok else f"{MODEL_PROVIDER} offline"

    brand_col, summary_col, controls_col = st.columns([2, 5, 4])
    with brand_col:
        st.markdown(
            f'<div class="tp-header" style="padding:.55rem .8rem;">'
            f'<div class="tp-brand">Tapal <em>Goa</em></div></div>',
            unsafe_allow_html=True,
        )
    with summary_col:
        st.markdown(
            f'<div class="tp-header" style="padding:.55rem .8rem;border-left:none;'
            f'border-right:none;border-radius:0;">'
            f'<div class="tp-summary">{summary}</div></div>',
            unsafe_allow_html=True,
        )
    with controls_col:
        c1, c2, c3, c4 = st.columns([1.15, 1, 1.5, 1])
        with c1:
            if st.button("Refresh data", width="stretch", type="primary"):
                _run_refresh()
        with c2:
            mode = st.radio(
                "Theme", ["Dark", "Light"], horizontal=True,
                index=0 if st.session_state.get("dark_mode", True) else 1,
                key="theme_toggle", label_visibility="collapsed",
            )
            if (mode == "Dark") != bool(st.session_state.get("dark_mode", True)):
                st.session_state.dark_mode = mode == "Dark"
                settings.set_setting("dark_mode", "1" if mode == "Dark" else "0")
                st.rerun()
        with c3:
            models, problem = _available_models()
            if models:
                remembered = settings.selected_model()
                current = (
                    remembered if remembered in models
                    else st.session_state.get("applied_model")
                    if st.session_state.get("applied_model") in models
                    else models[0]
                )
                chosen = st.selectbox(
                    "Model", models, index=models.index(current),
                    key="model_picker", label_visibility="collapsed",
                )
                if chosen != st.session_state.get("applied_model"):
                    _apply_model_choice(chosen)
                    st.session_state["applied_model"] = chosen
            else:
                st.markdown(
                    f'<div class="tp-health" style="height:38px;align-items:center;">'
                    f'<span class="tp-led off"></span>{_esc(problem or "no model")}</div>',
                    unsafe_allow_html=True,
                )
        with c4:
            st.markdown(
                f'<div class="tp-health" style="height:38px;justify-content:flex-end;">'
                f'<span class="tp-led {state}"></span>{_esc(label)}</div>',
                unsafe_allow_html=True,
            )


# ------------------------------------------------------------------- refresh


def _run_refresh() -> None:
    """Scrape -> backfill -> enrich -> index, then refresh the view."""
    log: list[str] = []
    with st.spinner("Refreshing Goan news…"):
        try:
            articles = run_all(limit=12)
            inserted = clean_and_store(articles)
            log.append(f"scraped {len(articles)} ({len(inserted)} new)")
        except Exception as exc:  # noqa: BLE001
            st.error(f"Scrape failed: {exc}")
            st.session_state["refresh_log"] = "; ".join(log)
            return
        try:
            located = backfill_locations()
            repaired = repair_summaries()
            log.append(f"backfilled {located}, repaired {repaired}")
        except Exception as exc:  # noqa: BLE001
            log.append(f"backfill skipped ({exc})")
        try:
            tagged = enrich()
            log.append(f"enriched {tagged}")
        except Exception as exc:  # noqa: BLE001
            log.append(f"enrich skipped ({exc})")
        try:
            indexed, _count, _metric = index.rebuild()
            log.append(f"indexed {indexed}")
        except Exception as exc:  # noqa: BLE001
            log.append(f"index skipped ({exc})")
    st.session_state["refresh_log"] = "; ".join(log)
    st.success("Refresh complete — " + "; ".join(log))
    st.rerun()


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


def _render_corpus_metrics(snapshot: dict) -> None:
    """Grounded numbers about the corpus - no scores, no badges."""
    overview = snapshot["overview"]
    rows = [
        ("Stories", f"{overview['total']:,}"),
        ("Active sources", f"{overview['sources']:,}"),
        ("Places covered", f"{overview['localities']:,}"),
        ("Geocoded", f"{overview['located_pct']:.0f}%"),
        ("Last updated", (overview.get("latest") or "—")[:16].replace("T", " ") or "—"),
    ]
    body = "".join(
        f'<div class="tp-metric"><span>{_esc(k)}</span><b>{_esc(v)}</b></div>'
        for k, v in rows
    )
    st.markdown(f'<div class="tp-metrics">{body}</div>', unsafe_allow_html=True)


def _render_sidebar(places) -> None:
    with st.sidebar:
        st.markdown('<div class="tp-label">Corpus</div>', unsafe_allow_html=True)
        _render_corpus_metrics(insights.dashboard_snapshot())
        st.markdown(
            '<div class="tp-label" style="margin-top:1rem">Filters</div>',
            unsafe_allow_html=True,
        )

        cats = distinct(column="category")
        dists = distinct(column="district")
        talukas = sorted({p["taluka"] for p in places if p.get("taluka")})

        st.multiselect(
            "Category", options=[c for c in CATEGORIES if c in cats], key="category",
            format_func=lambda c: f"{CATEGORY_ICON.get(c, '○')}  {c.replace('_', ' ').title()}",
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
        ("Geocoded", f"{overview['located_pct']:.0f}%"),
        ("Latest", (overview["latest"] or "—")[:10]),
    ]
    cards = "".join(
        f'<div class="tp-panel" style="padding:.55rem .75rem;flex:1;min-width:112px">'
        f'<div style="font-size:1.22rem;font-weight:700;color:var(--tp-text);line-height:1.1">'
        f'{_esc(v)}</div>'
        f'<div class="tp-label" style="margin:.15rem 0 0">{_esc(k)}</div></div>'
        for k, v in stats
    )
    bar = "".join(
        f'<span style="width:{r["pct"]}%;background:{_category_colour(r["category"])}"></span>'
        for r in mix
    )
    st.markdown(
        f'<div style="display:flex;gap:.5rem;margin-bottom:.5rem">{cards}</div>'
        f'<div class="tp-panel" style="padding:.35rem;margin-bottom:.8rem">'
        f'<div style="display:flex;height:5px;border-radius:99px;overflow:hidden">{bar}</div>'
        f'</div>',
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
    demo_tag = (
        '<span class="tp-chip live">Demo record</span>'
        if str(a.get("title") or "").lower().startswith("demo:")
        else ""
    )

    with st.container():
        st.markdown(
            f"""
            <div class="{cls}" data-locality="{_esc(loc)}" data-article="{_esc(a.get("id"))}"
                 style="--tp-cat:{colour}">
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
                {demo_tag}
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
                st.session_state.selected_article_id = a["id"]
                st.markdown(
                    f'<div class="tp-panel" style="margin-top:.4rem">'
                    f'<div class="tp-label">Headline</div>'
                    f'<b style="color:var(--tp-text);line-height:1.45">{_esc(a["title"])}</b>'
                    f'<div style="margin-top:.5rem">'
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
    st.rerun()


# --------------------------------------------------------------- map figure


def _map_figure(df, places, highlighted_taluka, selected_locality, zoom_level,
                dark_mode: bool):
    """Build the Plotly figure for the current filtered frame."""
    taluka_counts: dict[str, int] = {}
    taluka_colour: dict[str, str] = {}
    taluka_df = df[df["taluka"].notna()]
    if not taluka_df.empty:
        for tk, group in taluka_df.groupby("taluka"):
            cats = [c for c in group["category"].dropna() if c in CATEGORY_COLOURS]
            dominant = Counter(cats).most_common(1)[0][0] if cats else "other"
            taluka_counts[tk] = len(group)
            taluka_colour[tk] = CATEGORY_COLOURS.get(dominant, "#9A9A9A")

    stats: dict[str, dict] = {}
    for loc, group in df.groupby(df["locality"].fillna("Goa-wide")):
        loc = loc or "Goa-wide"
        cats = [c for c in group["category"].dropna() if c in CATEGORY_COLOURS]
        dominant = Counter(cats).most_common(1)[0][0] if cats else "other"
        stats[loc] = {
            "n": len(group), "category": dominant,
            "colour": CATEGORY_COLOURS.get(dominant, "#9A9A9A"),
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
    place_details: dict[str, str] = {}
    for name in pin_locs:
        place = place_by_name(name, places)
        if not place:
            continue
        lat, lon = place.get("lat"), place.get("lon")
        if lat is None or lon is None:
            continue
        place_lat[name] = float(lat)
        place_lon[name] = float(lon)
        bits = [place.get("taluka"), place.get("district")]
        place_details[name] = " · ".join(str(b) for b in bits if b)
    place_counts = {l: place_counts[l] for l in place_lat}
    place_colour = {l: place_colour[l] for l in place_lat}
    place_hover = {l: place_hover[l] for l in place_lat}
    place_details = {l: place_details[l] for l in place_lat}
    pin_locs = list(place_lat)

    fig = goa_map_figure(
        taluka_counts, taluka_colour, place_counts, place_colour, place_hover,
        place_lat, place_lon, highlighted_taluka, selected_locality,
        place_details=place_details, dark_mode=dark_mode,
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


def _render_legend() -> None:
    """The category legend, drawn outside the map so it never covers water."""
    items = "".join(
        f'<span class="tp-legend-item">'
        f'<i style="background:{colour}"></i>{_esc(cat.replace("_", " "))}</span>'
        for cat, colour in CATEGORY_COLOURS.items()
    )
    st.markdown(
        f'<div class="tp-panel" style="padding:.55rem .8rem;margin-bottom:.55rem">'
        f'<div class="tp-label" style="margin-bottom:.35rem">Category</div>'
        f'<div class="tp-legend">{items}</div></div>',
        unsafe_allow_html=True,
    )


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
            f'<div class="tp-panel" style="margin-bottom:.5rem">'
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
            st.success(f"Scraped {len(articles)} articles, {len(inserted)} new.")
        except Exception as exc:  # noqa: BLE001
            st.error(f"Scrape failed: {exc}")
    st.rerun()


# --------------------------------------------------------------------- main


def main() -> None:
    _init_state()

    # Restore the saved theme before anything is drawn.
    saved_theme = settings.get_setting("dark_mode", "1")
    if "theme_toggle" not in st.session_state:
        st.session_state.dark_mode = saved_theme != "0"
    theme = _theme()
    _inject_css(theme)

    query_params = st.query_params
    if query_params.get("category") and not st.session_state.category:
        st.session_state.category = [query_params.get("category")]
    if query_params.get("locality") and st.session_state.selected_locality is None:
        st.session_state.selected_locality = query_params.get("locality")

    places = load_places()
    snapshot = insights.dashboard_snapshot()

    remembered = settings.selected_model()
    if remembered and remembered != st.session_state.get("applied_model"):
        set_active_model(remembered)
        st.session_state["applied_model"] = remembered

    recent = get_articles(order_by="published DESC")
    headlines = [str(t) for t in recent["title"].head(12).tolist()] if not recent.empty else []
    headline = headlines[0] if headlines else ""

    _render_header(snapshot, headline)
    _render_headline_strip(headlines)
    _render_sync_bridge()

    if DEMO_MODE:
        st.markdown(
            '<div class="tp-demo">⚠ Demo data — synthetic records, not live reporting</div>',
            unsafe_allow_html=True,
        )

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
        dark_mode=theme.name == "dark",
    )

    tab_map, tab_brief, tab_pulse, tab_ask = st.tabs(
        ["Map", "Briefing", "Pulse", "Ask"]
    )

    with tab_map:
        map_col, panel_col = st.columns([3, 2], vertical_alignment="top")
        with map_col:
            _render_legend()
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
                        st.rerun()
        with panel_col:
            selected = st.session_state.selected_locality
            if selected:
                place = place_by_name(selected, places)
                st.markdown(
                    f'<div class="tp-label">Dispatch</div>'
                    f'<div style="font-size:1.18rem;font-weight:700;letter-spacing:-.02em;'
                    f'color:var(--tp-text);margin-bottom:.15rem">📍 {_esc(selected)}</div>'
                    f'<div style="font-size:.7rem;color:var(--tp-muted);margin-bottom:.6rem">'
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
                latest = df[df["locality"] != "Goa-wide"].head(12)
                if latest.empty:
                    st.markdown(
                        '<div class="tp-empty">No articles yet — run '
                        '<b>tapal scrape</b> or <b>tapal demo</b>.</div>',
                        unsafe_allow_html=True,
                    )
                for _, article in latest.iterrows():
                    _story_card(article)

        goa_wide = df[df["locality"] == "Goa-wide"]
        if not goa_wide.empty:
            st.markdown(
                '<div class="tp-panel" style="margin-top:.7rem">'
                '<div class="tp-label">Statewide</div>'
                '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));'
                'gap:.3rem">'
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
            f'border-radius:5px 5px 2px 2px;background:var(--tp-text);opacity:.75"></div>'
            f'<span style="font-size:.6rem;color:var(--tp-muted)">{t["day"][5:]}</span></div>'
            for t in timeline
        )
        st.markdown(
            '<div class="tp-panel" style="margin-top:.5rem">'
            '<div class="tp-label">7-day activity</div>'
            f'<div style="display:flex;gap:.45rem;align-items:flex-end;height:96px;'
            f'margin-top:.6rem">{bars}</div></div>',
            unsafe_allow_html=True,
        )
        sentiment = snapshot["sentiment"]
        total_sent = sum(sentiment.values()) or 1
        sent_rows = "".join(
            f'<div class="tp-row"><span>{name.title()}</span>'
            f'<b>{value} <small style="color:var(--tp-muted)">'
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
                f'<div class="tp-panel" style="padding:.5rem .75rem;margin-bottom:.6rem">'
                f'<span class="tp-label" style="margin:0">Route</span> '
                f'<b style="color:var(--tp-text);font-size:.78rem">{_esc(route)}</b></div>',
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
