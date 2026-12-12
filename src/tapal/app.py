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
import os

import pandas as pd
from collections import Counter
from datetime import datetime, timedelta, timezone

import streamlit as st

from tapal import index, insights, router, settings, sqlqa
from tapal.config import (
    CATEGORIES,
    DEMO_MODE,
    SENTIMENTS,
    category_colours,
)
from tapal.enrich import enrich
from tapal.bridge import script as bridge_script
from tapal.hooks import hook_line
from tapal.llm import llm_available, provider_status
from tapal.mapview import empty_figure, goa_map_figure
from tapal.places import load_places, place_by_name
from tapal import config, providers
from tapal.providers import (
    ProviderError,
    clear_health_cache,
    get_provider,
    provider_health,
    set_active_model,
)
from tapal.scrapers import run_all
from tapal.store import (
    backfill_locations,
    clean_and_store,
    distinct,
    get_articles,
    repair_mojibake,
    repair_snippets,
    repair_summaries,
)
from tapal.theme import Theme, get_theme

DISCLAIMER = (
    "AI summaries may be inaccurate; other text comes from the source. "
    "Check the source link before acting on any news."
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
    st.session_state.setdefault("theme_preference", "System")
    st.session_state.setdefault("model_choices", None)
    st.session_state.setdefault("refresh_log", "")


def _theme() -> Theme:
    """Resolve the theme.

    The preference is one of System, Light or Dark.  "System" follows the
    operating system: Streamlit reports the browser's colour-scheme
    preference through ``st.context.theme.type``, so the page and the map
    both match the device without a reload.
    """
    preference = st.session_state.get("theme_preference", "System")
    if preference == "Dark":
        return get_theme(True)
    if preference == "Light":
        return get_theme(False)
    context_theme = getattr(st.context, "theme", None) or {}
    system_type = (context_theme.get("type") or "").lower() if isinstance(context_theme, dict) else ""
    if system_type == "light":
        return get_theme(False)
    return get_theme(True)


def _clip_text(text: str, limit: int) -> str:
    """Cut a snippet to a limit on a word boundary."""
    text = " ".join((text or "").split())
    if len(text) <= limit:
        return text
    window = text[:limit]
    if " " in window:
        return window.rsplit(" ", 1)[0].rstrip(",;:-") + "…"
    return window[: limit - 1] + "…"


def _day_label(day: str) -> str:
    """A day as "06 Dec", the same format the timestamps use."""
    try:
        return datetime.strptime(str(day)[:10], "%Y-%m-%d").strftime("%d %b")
    except Exception:  # noqa: BLE001
        return str(day)[5:]


def _plural(count: int, singular: str, plural: str | None = None) -> str:
    """A count with the right word: 1 story, 2 stories."""
    word = singular if count == 1 else (plural or singular + "s")
    return f"{count:,} {word}"


def _esc(text: object) -> str:
    return html.escape(str(text if text is not None else ""))


def _alpha(colour: str, alpha: float) -> str:
    """A palette colour at a given opacity.

    The themes have a fixed set of tokens, so a control border is made by
    fading the muted token rather than by inventing a new colour.
    """
    value = str(colour or "").strip().lstrip("#")
    if len(value) == 3:
        value = "".join(c * 2 for c in value)
    if len(value) != 6:
        return colour
    try:
        r, g, b = (int(value[i:i + 2], 16) for i in (0, 2, 4))
    except ValueError:
        return colour
    return f"rgba({r}, {g}, {b}, {alpha})"


def _format_timestamp(value: object, *, compact: bool = False) -> str:
    """A stored timestamp as "12 Dec 05:02" (or "12 Dec 2026, 05:02").

    The stored value is "YYYY-MM-DD HH:MM:SS", but some feeds carry odd
    spacing and ISO separators.  Parsing it here means the same timestamp
    is rendered the same way everywhere, and never as "05:58 :50".
    """
    text = " ".join(str(value or "").split())
    if not text:
        return ""
    text = text.replace("T", " ").split("+")[0].strip()
    try:
        dt = datetime.strptime(text[:19], "%Y-%m-%d %H:%M:%S")
    except ValueError:
        try:
            dt = datetime.strptime(text[:16], "%Y-%m-%d %H:%M")
        except ValueError:
            return text[:19]
    if compact:
        return dt.strftime("%d %b %H:%M")
    return dt.strftime("%d %b %Y, %H:%M")


def _category_colour(cat: str | None) -> str:
    """The colour for a category in the active theme."""
    dark = _theme().name == "dark"
    palette = category_colours(dark)
    return palette.get(cat or "other", palette["other"])


def _category_mark(cat: str | None) -> str:
    return CATEGORY_ICON.get(cat or "other", "○")


def _has_time(published: str | None) -> bool:
    """False when the source published a date but no time.

    The government portal publishes dates only.  Storing midnight for them
    invents a time that was never given, so those entries are shown as the
    date alone.
    """
    if not published:
        return False
    # A date-only value is exactly "YYYY-MM-DD".  Anything longer carries a
    # time, separated by a space or a "T".
    return len(str(published).strip()) > 10


def _relative_time(published: str | None) -> str:
    if not published:
        return ""
    if not _has_time(published):
        # A date with no time: show the day, not a fabricated midnight.
        try:
            dt = datetime.strptime(str(published)[:10], "%Y-%m-%d")
            return dt.strftime("%d %b")
        except Exception:
            return str(published)[:10]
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

        /* Streamlit chrome: hide the header/toolbar so no white bar bleeds
           in.  The sidebar's own collapse and expand controls live in the
           header, so they are kept visible - otherwise a collapsed sidebar
           could never be opened again. */
        [data-testid="stHeader"] {{
          /* Transparent rather than hidden: the sidebar's collapse and
             expand buttons live here, and a zero-height header would make
             the expand button unclickable once the sidebar is closed. */
          background: transparent !important;
          pointer-events: none !important;
        }}
        [data-testid="stHeader"] > div {{ background: transparent !important; }}
        /* Only the toolbar's own menu is hidden.  The container has to stay:
           the "Expand sidebar" button lives in it, and hiding the toolbar
           made a collapsed sidebar impossible to reopen. */
        /* The toolbar sits over the top-right of the canvas, where the
           theme and settings buttons are.  It must not swallow their
           clicks; only the sidebar controls stay clickable. */
        [data-testid="stToolbar"] {{
          background: transparent !important;
          pointer-events: none !important;
        }}
        [data-testid="stMainMenu"],
        [data-testid="stMainMenuButton"],
        [data-testid="stToolbarActions"] > [data-testid="stMainMenu"],
        [data-testid="stDecoration"],
        [data-testid="stStatusWidget"] {{ display: none !important; }}
        /* The deployment controls.  Streamlit has renamed this button
           between releases, and on Community Cloud it is rendered as a
           plain link inside the toolbar, so the container and every known
           variant are hidden rather than one guessed test id. */
        [data-testid="stAppDeployButton"],
        [data-testid="stToolbarDeployButton"],
        [data-testid="stDeployButton"],
        [data-testid="stToolbarActions"] a[href*="streamlit.app"],
        [data-testid="stToolbarActions"] a[href*="/deploy"],
        [data-testid="stToolbarActions"] button[aria-label*="Deploy" i],
        [data-testid="stToolbarActions"] a[title*="Deploy" i] {{
          display: none !important;
        }}
        [data-testid="stSidebarCollapseButton"],
        [data-testid="stExpandSidebarButton"],
        [data-testid="stSidebarCollapsedContent"] button,
        [data-testid="stSidebarCollapsedContent"] {{
          visibility: visible !important;
          display: inline-flex !important;
          opacity: 1 !important;
          pointer-events: auto !important;
        }}
        /* The map view fills the viewport exactly, so the block container's
           bottom padding would leave the dashboard a little taller than the
           screen and let it scroll. */
        [data-testid="stMainBlockContainer"] {{
          padding-top: 1.1rem;
          padding-bottom: .35rem;
        }}

        section[data-testid="stSidebar"],
        section[data-testid="stSidebar"] > div,
        section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {{
          background: {theme.bg} !important;
          border-right: 1px solid {theme.border};
        }}
        /* Streamlit pads the sidebar by 3.75rem at the bottom, which pushed
           the key and the disclaimer past the frame and left the sidebar
           scrolling for 20px. */
        section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {{
          padding-bottom: .6rem !important;
        }}
        /* The widgets are 1rem apart by default, which is more than the
           sidebar needs once the key and the disclaimer are in it. */
        section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {{
          gap: .62rem !important;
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
        /* Newer Streamlit renders the selectbox and multiselect with
           react-aria instead of baseweb.  The old selector missed the
           control entirely, so the dropdown kept Streamlit's white
           background and bled a light box into the dark sidebar. */
        [data-testid="stSelectbox"] .react-aria-ComboBox > div,
        [data-testid="stMultiSelect"] .react-aria-ComboBox > div,
        [data-testid="stSelectbox"] [role="combobox"],
        [data-testid="stMultiSelect"] [role="combobox"] {{
          background: {theme.surface} !important;
          /* A 1px #1A1A1A border is 1.2:1 on the #0A0A0A surface, so the
             control read as a flat, inactive box.  The border is the muted
             token at half strength: still the palette, but clearly a
             control. */
          border: 1px solid {_alpha(theme.muted, 0.7)} !important;
          border-radius: 9px !important;
          color: {theme.text} !important;
          min-height: 40px;
        }}
        [data-testid="stSelectbox"] .react-aria-ComboBox > div:hover,
        [data-testid="stMultiSelect"] .react-aria-ComboBox > div:hover {{
          border-color: {theme.muted} !important;
        }}
        /* The open/closed state has to be visible: the border brightens and
           a focus ring appears while the listbox is open. */
        [data-testid="stSelectbox"] .react-aria-ComboBox > div:focus-within,
        [data-testid="stMultiSelect"] .react-aria-ComboBox > div:focus-within,
        [data-testid="stSelectbox"] [role="combobox"]:focus-within,
        [data-testid="stMultiSelect"] [role="combobox"]:focus-within {{
          border-color: {theme.text} !important;
          box-shadow: 0 0 0 1px {theme.text} !important;
          outline: none !important;
        }}
        [data-testid="stSelectbox"] .react-aria-ComboBox input,
        [data-testid="stMultiSelect"] .react-aria-ComboBox input {{
          color: {theme.text} !important;
          caret-color: {theme.text} !important;
        }}
        [data-testid="stSelectbox"] .react-aria-ComboBox input::placeholder,
        [data-testid="stMultiSelect"] .react-aria-ComboBox input::placeholder {{
          color: {theme.muted} !important;
          opacity: 1 !important;
        }}
        /* The placeholder the closed control shows ("Choose options") is
           not an input placeholder: it is a span, and it was painted in
           Streamlit's own text colour, so it was near invisible. */
        [data-testid="stSelectbox"] .react-aria-ComboBox [data-placeholder],
        [data-testid="stMultiSelect"] .react-aria-ComboBox [data-placeholder] {{
          color: {theme.muted} !important;
          opacity: 1 !important;
        }}
        /* The chevron is the open/close affordance, so it is drawn in the
           text colour rather than the muted one. */
        [data-testid="stSelectbox"] .react-aria-ComboBox svg,
        [data-testid="stMultiSelect"] .react-aria-ComboBox svg {{
          fill: {theme.text} !important;
        }}
        /* A chosen value is a chip, and it has to look like one. */
        [data-testid="stSelectbox"] .react-aria-ComboBox [role="button"],
        [data-testid="stMultiSelect"] .react-aria-ComboBox [role="button"] {{
          background: {theme.surface_alt} !important;
          border: 1px solid {_alpha(theme.muted, 0.7)} !important;
          border-radius: 6px !important;
          color: {theme.text} !important;
        }}
        [data-testid="stSelectbox"] .react-aria-ComboBox button,
        [data-testid="stMultiSelect"] .react-aria-ComboBox button {{
          background: transparent !important;
          color: {theme.text} !important;
          border-color: {theme.border} !important;
        }}
        [data-testid="stSelectbox"] [role="listbox"],
        [data-testid="stMultiSelect"] [role="listbox"] {{
          background: {theme.surface} !important;
          border: 1px solid {theme.border_strong} !important;
          color: {theme.text} !important;
        }}
        [data-testid="stSelectbox"] [role="option"],
        [data-testid="stMultiSelect"] [role="option"] {{ color: {theme.text} !important; }}
        [data-testid="stSelectbox"] [role="option"]:hover,
        [data-testid="stMultiSelect"] [role="option"]:hover {{
          background: {theme.surface_alt} !important;
        }}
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
        /* Streamlit marks the button variants with a test id, not with a
           "kind" attribute, so the old selector never matched and the
           primary button kept Streamlit's white background in dark mode. */
        .stButton button[kind="primary"],
        .stButton button[data-testid="stBaseButton-primary"],
        .stLinkButton a[kind="primary"],
        .stLinkButton a[data-testid="stBaseButton-primary"] {{
          background: {theme.text} !important;
          border-color: {theme.text} !important;
          color: {theme.bg} !important;
          font-weight: 600 !important;
        }}
        .stButton button[data-testid="stBaseButton-secondary"],
        .stLinkButton a[data-testid="stBaseButton-secondary"] {{
          background: {theme.surface} !important;
          border-color: {theme.border} !important;
          color: {theme.text} !important;
        }}
        /* The blanket ".stApp p" rule paints every paragraph muted, which
           includes the labels inside buttons.  They take the button's own
           colour instead. */
        .stButton button p, .stButton button span,
        .stLinkButton a p, .stLinkButton a span {{
          color: inherit !important;
        }}
        .stButton button[kind="primary"]:hover {{ opacity: .88; }}
        .stButton button:disabled {{ opacity: .38; }}
        /* The popover triggers (theme, settings) are not st.button widgets,
           so the rule above never reached them: they kept Streamlit's
           white background and, in dark mode, white text on white - an
           invisible control. */
        [data-testid="stPopoverButton"] {{
          background: {theme.surface} !important;
          border: 1px solid {theme.border} !important;
          color: {theme.text} !important;
          border-radius: 9px !important;
        }}
        [data-testid="stPopoverButton"] svg {{ fill: {theme.text} !important; }}
        [data-testid="stPopoverButton"]:hover {{
          background: {theme.surface_alt} !important;
          border-color: {theme.border_strong} !important;
        }}
        /* The sidebar collapse control is drawn in Streamlit's own text
           colour, which is dark on the dark sidebar. */
        [data-testid="stSidebarCollapseButton"],
        [data-testid="stExpandSidebarButton"] {{
          color: {theme.muted} !important;
          border-color: {theme.muted} !important;
        }}
        [data-testid="stSidebarCollapseButton"] svg,
        [data-testid="stExpandSidebarButton"] svg {{ fill: {theme.muted} !important; }}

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
          text-transform: uppercase; color: {theme.muted}; white-space: nowrap;        }}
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
        .tp-marquee {{
          flex: 1; min-width: 0; overflow: hidden;
          /* Fade the edges so text never looks cut off.  The fade is wide
             enough that an item dissolves rather than being sliced. */
          -webkit-mask-image: linear-gradient(90deg, transparent 0, #000 72px, #000 calc(100% - 72px), transparent 100%);
          mask-image: linear-gradient(90deg, transparent 0, #000 72px, #000 calc(100% - 72px), transparent 100%);
        }}
        .tp-marquee-track {{
          display: inline-flex; gap: 2.4rem; white-space: nowrap;
          padding-left: 1.2rem;
          will-change: transform;
        }}
        .tp-marquee:hover .tp-marquee-track {{ animation-play-state: paused; }}
        /* The headlines are links to the source.  "pointer-events: none"
           made them inert, so a headline could not be opened at all. */
        .tp-marquee-item {{
          font-size: .74rem; color: {theme.muted};
          display: inline-flex; align-items: center; gap: .45rem;
          padding-left: 1.1rem;
          cursor: pointer;
          text-decoration: none;
          transition: color .15s ease, opacity .15s ease;
          opacity: .85;
        }}
        .tp-marquee-item:hover {{
          opacity: 1;
          text-decoration: underline;
          text-underline-offset: 3px;
        }}
        .tp-marquee-item:hover b {{ color: {theme.text}; }}
        .tp-marquee-item:focus-visible {{
          outline: 2px solid {theme.text};
          outline-offset: 3px;
          border-radius: 3px;
          opacity: 1;
        }}
        .tp-marquee-item b {{ color: {theme.text}; font-weight: 600; }}
        .tp-marquee-item.latest b {{ color: {theme.text}; }}
        .tp-marquee-item.latest::before {{
          content: 'LATEST'; font-size: .52rem; font-weight: 800; letter-spacing: .14em;
          color: {theme.bg}; background: {theme.text}; padding: .08rem .3rem; border-radius: 4px;
        }}

        /* ---------- backend status ---------- */
        /* The provider readout is a live check, not a label: it says
           whether the server answered and which model it has loaded. */
        .tp-status {{
          display: flex; flex-direction: column; gap: .1rem;
          font-size: .74rem; line-height: 1.35;
          padding: .42rem .6rem; border-radius: 10px;
          border: 1px solid {theme.border};
          background: {theme.surface};
          color: {theme.text};
        }}
        .tp-status span {{
          font-size: .66rem; color: {theme.muted};
          overflow: hidden; text-overflow: ellipsis;
        }}
        .tp-status.ok {{ border-color: {_alpha(theme.muted, 0.7)}; }}
        .tp-status.ok b {{ color: {theme.text}; }}
        .tp-status.warn {{
          border-color: {theme.text};
        }}
        .tp-status.bad {{
          border-color: {theme.text};
          background: {theme.surface_alt};
        }}
        .tp-status.bad b {{ color: {theme.text}; }}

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
        /* The actions under a card are a small pair of buttons, not the
           main call to action: at Streamlit's default 40px they made the
           feed twice as long as it needed to be. */
        .st-key-tp_feed_pane [data-testid="stButton"] button {{
          min-height: 30px !important;
          height: 30px !important;
          padding: 0 .55rem !important;
          font-size: .74rem !important;
          border-radius: 8px !important;
        }}
        .st-key-tp_feed_pane [data-testid="stElementContainer"] {{
          margin-bottom: .1rem;
        }}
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
        /* Scoped to .stApp so it wins against the blanket ".stApp p" rule
           above, which would otherwise mute the headline. */
        .stApp .tp-title {{
          margin: 0 0 .35rem; font-size: .98rem; font-weight: 600;
          line-height: 1.34; color: {theme.text}; letter-spacing: -0.01em;
        }}
        .tp-title a {{ color: inherit; text-decoration: none; }}
        .tp-title a:hover {{ text-decoration: underline; text-underline-offset: 3px; }}
        .stApp .tp-hook {{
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
        /* A story with no pin: metadata, so it is a label and not a button. */
        .tp-nomap {{
          display: flex; align-items: center; justify-content: center;
          height: 38px; padding: 0 .5rem; border-radius: 9px;
          border: 1px dashed {theme.border};
          color: {theme.muted}; font-size: .78rem; font-weight: 600;
          background: transparent; cursor: default;
        }}

        /* ---------- segmented theme control ---------- */
        [data-testid="stSegmentedControl"], [data-testid="stButtonGroup"] {{
          display: flex !important;
          flex-wrap: nowrap !important;
          gap: 2px !important;
          background: {theme.surface} !important;
          border: 1px solid {theme.border} !important;
          border-radius: 9px !important;
          padding: 2px !important;
          width: 100%;
        }}
        [data-testid="stSegmentedControl"] button, [data-testid="stButtonGroup"] button {{
          flex: 1 1 0;
          min-width: 0;
          white-space: nowrap;
          border: none !important;
          background: transparent !important;
          color: {theme.muted} !important;
          border-radius: 7px !important;
          font-size: .82rem !important;
          padding: .22rem .3rem !important;
          transition: background .16s, color .16s;
        }}
        [data-testid="stSegmentedControl"] button:hover, [data-testid="stButtonGroup"] button:hover {{
          background: {theme.surface_alt} !important;
          color: {theme.text} !important;
        }}
        [data-testid="stSegmentedControl"] button[aria-checked="true"],
        [data-testid="stSegmentedControl"] button[aria-pressed="true"],
        [data-testid="stButtonGroup"] button[aria-checked="true"],
        [data-testid="stButtonGroup"] button[aria-pressed="true"] {{
          background: {theme.text} !important;
          color: {theme.bg} !important;
          font-weight: 700;
        }}
        [data-testid="stSegmentedControl"] svg {{ display: none; }}
        /* Streamlit renders an emoji icon next to an emoji label.  Keep the
           label, drop the duplicate glyph. */
        [data-testid="stSegmentedControl"] [data-testid="stIconEmoji"],
        [data-testid="stButtonGroup"] [data-testid="stIconEmoji"] {{
          display: none !important;
        }}

        /* ---------- popover trigger ---------- */
        /* Streamlit renders a Material "expand_more" glyph inside the
           popover button; it leaks as text next to the gear. */
        [data-testid="stPopover"] button [data-testid="stIconMaterial"],
        [data-testid="stPopover"] button .material-icons,
        [data-testid="stPopover"] button span[aria-hidden="true"]:not(:empty) {{
          font-size: 0 !important;
          width: 0 !important;
          overflow: hidden;
        }}
        [data-testid="stPopover"] button {{
          min-width: 0 !important;
          padding-left: .55rem !important;
          padding-right: .55rem !important;
        }}
        [data-testid="stPopover"] button > span:last-child {{
          font-size: 0 !important;
        }}

        /* ---------- map controls ---------- */
        .tp-mapctl-row {{
          display: flex; align-items: center; gap: .3rem;
          flex-wrap: nowrap; pointer-events: auto;
          background: {theme.legend_bg};
          border: 1px solid {theme.border};
          border-radius: 10px;
          padding: .22rem .3rem;
          backdrop-filter: blur(10px);
          box-shadow: 0 6px 18px rgba(0,0,0,.22);
        }}
        .tp-mapctl-floating {{
          position: absolute !important;
          top: 12px; left: 12px; z-index: 20;
          width: auto !important;
          margin: 0 !important;
        }}
        .tp-mapctl-label {{
          font-size: .58rem; font-weight: 700; letter-spacing: .16em;
          text-transform: uppercase; color: {theme.muted}; margin-right: .2rem;
        }}
        .tp-mapctl {{
          background: {theme.surface}; color: {theme.text};
          border: 1px solid {theme.border}; border-radius: 8px;
          min-width: 30px; height: 28px; padding: 0 .5rem;
          font-size: .78rem; font-weight: 700; cursor: pointer;
          transition: border-color .15s, background .15s, transform .15s;
          font-family: 'Inter', system-ui, sans-serif;
        }}
        .tp-mapctl:hover {{
          border-color: {theme.border_strong}; background: {theme.surface_alt};
          transform: translateY(-1px);
        }}
        /* A toggle has to show which way it is set.  The pulse button kept
           the plain control look in both states, so "Pulse: On" read the
           same as "Pulse: Off". */
        .tp-mapctl[data-state="on"] {{
          background: {theme.text};
          border-color: {theme.text};
          color: {theme.bg};
        }}
        .tp-mapctl[data-state="on"]:hover {{
          background: {theme.text};
          border-color: {theme.text};
          opacity: .88;
        }}
        .tp-mapctl:focus-visible {{
          outline: 2px solid {theme.text}; outline-offset: 2px;
        }}
        .tp-mapctl.wide {{ font-size: .7rem; font-weight: 600; }}

        /* ---------- scroll containment ---------- */
        /* Both panes are exactly as tall as the viewport, so the page does
           not scroll in the map view: the map stays put and only the
           dispatch list moves.  A sticky pane alone is not enough - it can
           only stick for as far as its parent column is taller than it. */
        .st-key-tp_map_pane, .st-key-tp_feed_pane {{
          flex: 0 0 auto !important;
          align-self: flex-start !important;
          height: calc(100vh - var(--tp-header-h, 248px));
          min-height: 320px;
        }}
        /* The chart fills the whole map pane.  Streamlit gives the chart's
           element container a fixed 450px flex basis (Plotly's default
           height), which left the map in the top half of the pane with a
           band of empty canvas below it.  The basis is dropped and the
           container is given the pane's height instead. */
        .st-key-tp_map_pane {{
          --tp-map-h: calc(100vh - var(--tp-header-h, 248px));
          display: flex;
          flex-direction: column;
        }}
        .st-key-tp_map_pane [data-testid="stElementContainer"] {{
          flex: 0 0 auto !important;
          height: var(--tp-map-h) !important;
          min-height: 320px;
        }}
        .st-key-tp_map_pane .stPlotlyChart,
        .st-key-tp_map_pane [data-testid="stPlotlyChart"] {{
          height: 100% !important;
          min-height: 320px;
          flex: 1 1 auto !important;
        }}
        .st-key-tp_map_pane {{
          position: relative;
          overflow: hidden;
        }}
        .st-key-tp_feed_pane {{
          overflow-y: auto;
          overscroll-behavior: contain;
          padding-right: .4rem;
          scrollbar-width: thin;
          scrollbar-color: {theme.border_strong} transparent;
        }}
        .st-key-tp_feed_pane::-webkit-scrollbar {{ width: 6px; }}
        .st-key-tp_feed_pane::-webkit-scrollbar-thumb {{
          background: {theme.border_strong}; border-radius: 99px;
        }}
        .st-key-tp_map_pane .js-plotly-plot {{
          width: 100% !important;
          height: 100% !important;
        }}
        /* The map labels get an outline instead of a second copy of the
           text, so nothing is drawn twice and it stays readable over both
           land and water. */
        .js-plotly-plot text {{
          paint-order: stroke !important;
          stroke: {theme.label_halo} !important;
          stroke-width: 2.4px !important;
          stroke-linejoin: round !important;
        }}

        /* ---------- active filter chips ---------- */
        .tp-count {{
          font-size: .72rem; color: {theme.muted}; margin-bottom: .4rem;
        }}
        .tp-count b {{ color: {theme.text}; font-weight: 700; }}
        /* The filter bar is the loudest line in the feed column: a filter
           narrows the map as well, and that must not be missed. */
        .tp-filterbar {{
          display: flex; align-items: center; gap: .4rem;
          font-size: .72rem; color: {theme.muted};
          padding: .34rem .55rem; margin-bottom: .4rem;
          border: 1px solid {theme.text}; border-radius: 9px;
          background: {theme.surface};
        }}
        .tp-filterbar b {{ color: {theme.text}; font-weight: 700; }}
        .tp-filterbar-dot {{
          width: 6px; height: 6px; border-radius: 50%;
          background: {theme.text}; flex: 0 0 auto;
        }}

        /* ---------- compact mode ---------- */
        /* Compact mode: the toggle adds this class to the app container. */
        [data-testid="stAppViewContainer"].tp-compact .tp-card {{
          padding: .55rem .7rem .55rem .8rem !important;
          margin-bottom: .35rem !important;
        }}
        [data-testid="stAppViewContainer"].tp-compact .tp-hook {{ display: none; }}
        [data-testid="stAppViewContainer"].tp-compact .tp-title {{
          font-size: .9rem; margin-bottom: .18rem;
        }}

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
        .stApp .tp-brief-item b {{ display: block; font-size: .88rem; color: {theme.text}; line-height: 1.36; font-weight: 500; }}
        .stApp .tp-brief-item i {{ display: block; font-style: italic; font-size: .78rem; color: {theme.muted}; margin-top: .12rem; }}
        .tp-brief-item small {{ color: {theme.muted}; font-size: .66rem; }}

        /* ---------- legend (outside the map) ---------- */
        /* Two columns: in one column the key was taller than the filter
           it belongs to and pushed the rest of the sidebar down. */
        .tp-legend {{
          display: grid;
          grid-template-columns: 1fr 1fr;
          gap: .22rem .5rem;
        }}
        .tp-legend-item {{
          display: inline-flex; align-items: center; gap: .3rem;
          font-size: .66rem; color: {theme.muted}; white-space: nowrap;
          overflow: hidden; text-overflow: ellipsis;
        }}
        .tp-legend-item i {{ width: 8px; height: 8px; border-radius: 50%; display: inline-block; flex: 0 0 auto; }}

        /* ---------- fine print ---------- */
        /* The disclaimer is a long block, so it is drawn in the text
           colour: the muted grey was too dim to read in the sidebar. */
        .tp-note {{
          font-size: .63rem; line-height: 1.45;
          color: {theme.text}; opacity: .78;
        }}
    </style>
    """,
        unsafe_allow_html=True,
    )


# ------------------------------------------------------- headline strip + sync


def _render_headline_strip(articles: list[dict]) -> None:
    """A thin strip of scrolling headlines; the latest one is highlighted.

    Each headline is a link to the source article. Clicking focuses the
    corresponding dispatch in the feed and pans the map.
    """
    if not articles:
        return

    def item(article: dict, latest: bool) -> str:
        article_id = article.get("id")
        link = _esc(article.get("link") or "#")
        title = _esc(article.get("title") or "")
        cls = "tp-marquee-item" + (" latest" if latest else "")
        # A synthetic record points at a placeholder host that does not
        # resolve, so opening it would take the reader to a dead page.  It
        # is marked instead, and the bridge brings the dispatch into view.
        demo = _is_demo_record(article)
        attrs = f'data-article-id="{article_id}"'
        if demo:
            attrs += ' data-demo="1"'
        return (
            f'<a class="{cls}" href="{link}" target="_blank" '
            f'rel="noopener noreferrer" {attrs}>'
            f"<b>{title}</b></a>"
        )

    # One copy only.  The bridge scrolls it and wraps it, so the headlines
    # are not duplicated in the DOM and a screen reader reads each one once.
    items = "".join(item(a, i == 0) for i, a in enumerate(articles))
    st.markdown(
        f"""
        <div class="tp-strip">
          <span class="tp-strip-label"><i></i>Live</span>
          <div class="tp-marquee"><div class="tp-marquee-track">{items}</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_map_controls() -> None:
    """Zoom in, zoom out, reset and a single pulse toggle.

    The buttons are plain HTML so they can sit in the map's header strip.
    The client-side bridge picks them up and drives Plotly directly, so no
    Streamlit rerun happens while the user is exploring the map.
    """
    st.markdown(
        """
        <div class="tp-mapctl-row">
          <span class="tp-mapctl-label">Map</span>
          <button class="tp-mapctl" data-mapctl="zin" title="Zoom in"
                  aria-label="Zoom in">+</button>
          <button class="tp-mapctl" data-mapctl="zout" title="Zoom out"
                  aria-label="Zoom out">&minus;</button>
          <button class="tp-mapctl wide" data-mapctl="reset" title="Reset the view"
                  aria-label="Reset the map view">Reset view</button>
          <button class="tp-mapctl wide" data-mapctl="pulse" data-state="on"
                  aria-pressed="true" aria-label="Toggle the pin pulse"
                  title="Pulse the selected pin on and off">Pulse: On</button>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_sync_bridge() -> None:
    """Inject the client-side bridge: the map follows the feed, and the
    controls work.

    See :mod:`tapal.bridge` for the rules it follows across reruns.
    """
    import streamlit.components.v1 as components

    components.html(bridge_script(), height=0)


PROVIDER_CHOICES = ("lmstudio", "ollama", "litellm")

PROVIDER_DEFAULTS = {
    "lmstudio": ("http://localhost:1234/v1", "lm-studio"),
    "ollama": ("http://localhost:11434", ""),
    "litellm": ("", ""),
}


def _canonical_provider() -> str:
    """The provider both selectors agree on."""
    return st.session_state.get("tp_provider") or providers.active_provider_name()


def _canonical_model() -> str:
    """The model both selectors agree on."""
    return (
        st.session_state.get("tp_model")
        or st.session_state.get("applied_model")
        or ""
    )


def _on_provider_change(widget_key: str) -> None:
    """A provider was picked in one of the selectors."""
    name = str(st.session_state.get(widget_key) or "")
    if not name or name == _canonical_provider():
        return
    st.session_state["tp_provider"] = name
    providers.set_active_provider(name)
    settings.set_setting("provider", name)
    # The model belongs to the provider, so it is cleared.
    st.session_state["tp_model"] = ""
    st.session_state["applied_model"] = ""
    for key in ("settings_model", "ask_model"):
        st.session_state.pop(key, None)
    # The old health report belongs to the old provider.
    clear_health_cache()


def _on_model_change(widget_key: str) -> None:
    """A model was picked in one of the selectors."""
    model = str(st.session_state.get(widget_key) or "")
    if not model or model == _canonical_model():
        return
    st.session_state["tp_model"] = model
    _apply_model_choice(model)
    st.session_state["applied_model"] = model
    # The server may not have this model loaded; the status has to say so.
    clear_health_cache()


def _on_endpoint_change() -> None:
    """The endpoint or the API key was edited."""
    url = str(st.session_state.get("settings_base_url") or "")
    key = str(st.session_state.get("settings_api_key") or "")
    providers.set_active_endpoint(url, key)
    settings.set_setting("base_url", url)
    settings.set_setting("api_key", key)
    # A different endpoint is a different server.
    clear_health_cache()


def _render_model_controls(prefix: str) -> None:
    """The provider and model selectors.

    The settings popover and the Ask tab both offer them, so they are drawn
    by one function and share one canonical value: whichever is used, the
    other follows.  Two selectors with separate widget keys otherwise fight,
    because each remembers its own value while both write the same state.

    The ``on_change`` callback is the only writer.  The body of this
    function only *displays* the canonical value: if it wrote back its own
    widget's value, the second selector rendered in the same run would put
    its stale value back and undo the first one's change.
    """
    provider = _canonical_provider()
    if provider not in PROVIDER_CHOICES:
        provider = PROVIDER_CHOICES[0]
    provider_key = f"{prefix}_provider"
    model_key = f"{prefix}_model"

    # Both widgets are brought in line with the canonical value before they
    # are drawn, so neither can overwrite it.
    if st.session_state.get(provider_key) != provider:
        st.session_state[provider_key] = provider
    st.selectbox(
        "Provider",
        list(PROVIDER_CHOICES),
        key=provider_key,
        on_change=lambda: _on_provider_change(provider_key),
        label_visibility="collapsed",
    )

    models, problem = _available_models()
    if not models:
        st.caption(problem or "Provider unreachable")
        return
    model = _canonical_model()
    if model not in models:
        model = models[0]
    if st.session_state.get(model_key) != model:
        st.session_state[model_key] = model
    st.selectbox(
        "Model",
        models,
        key=model_key,
        on_change=lambda: _on_model_change(model_key),
        label_visibility="collapsed",
    )


# -------------------------------------------------------------- model picker


def _available_models() -> tuple[list[str], str | None]:
    """Models the active provider serves, plus a message when it cannot.

    The list is asked for directly rather than taken from the health check:
    the health verdict also reports whether the *selected* model is loaded,
    and a user who has just switched provider must still be able to see the
    models the new provider offers.
    """
    try:
        provider = get_provider()
        models = provider.available_models()
        if not models and provider.model:
            models = [provider.model]
        return models, None
    except ProviderError as exc:
        return [], str(exc)
    except Exception as exc:  # noqa: BLE001
        return [], f"Provider unreachable: {exc}"


def _apply_model_choice(model: str) -> None:
    """Make the chosen model the one the app uses, and remember it."""
    set_active_model(model)
    settings.set_selected_model(model)


# --------------------------------------------------------------------- header


THEME_OPTIONS = (
    ("System", "Follow the operating system"),
    ("Light", "Always use the light theme"),
    ("Dark", "Always use the dark theme"),
)


def _set_theme(preference: str) -> None:
    """Persist the theme preference and repaint."""
    st.session_state.theme_preference = preference
    settings.set_setting("theme_preference", preference)


def _render_theme_switch() -> None:
    """One icon button that opens the theme choices.

    A three-option segmented block next to Refresh data made the toolbar
    bulky.  A single hairline icon keeps it to one control, and the choices
    live in a popover.
    """
    preference = st.session_state.get("theme_preference", "System")
    with st.popover(
        " ", key="tp_theme_popover", help="Theme: follow the system, light or dark"
    ):
        for key, label in THEME_OPTIONS:
            with st.container(key=f"tp_theme_{key}"):
                st.button(
                    key,
                    key=f"theme_btn_{key}",
                    help=label,
                    width="stretch",
                    type="primary" if preference == key else "secondary",
                    on_click=_set_theme,
                    args=(key,),
                )
    # The bridge reads this to draw the right glyph on the trigger.
    st.markdown(
        f'<div id="tapal-theme-state" data-theme="{_esc(preference)}" '
        f'style="display:none"></div>',
        unsafe_allow_html=True,
    )
    # The bridge reads this to switch the compact card layout on.
    st.markdown(
        f'<div id="tapal-compact" '
        f'data-compact="{1 if st.session_state.get("compact_cards") else 0}" '
        f'style="display:none"></div>',
        unsafe_allow_html=True,
    )


def _active_provider() -> str:
    """The provider in force right now.

    It is read live rather than from the imported configuration, because the
    settings popover can change it at run time.  Comparing against the
    frozen value would make the app re-run for ever.
    """
    return providers.active_provider_name()


def _provider_health() -> tuple[str, bool]:
    """The active provider's name and whether it is reachable."""
    active = _active_provider()
    entry = provider_health(active)
    return entry.provider, bool(entry.ok)


def _render_settings_popover() -> None:
    """The settings popover: provider, model, endpoints and data actions."""
    with st.popover(
        " ", key="tp_settings_popover", help="Provider, model and data settings"
    ):
        st.markdown("##### Inference")
        providers_list = ["lmstudio", "ollama", "litellm"]
        active = _active_provider()
        _render_model_controls("settings")

        # The endpoint and the key belong to the provider.  The values in
        # the environment describe the provider that was configured there,
        # so they are only used for that one; every other provider gets its
        # own default rather than the previous provider's address.
        provider = _active_provider()
        default_url, default_key = {
            "lmstudio": ("http://localhost:1234/v1", "lm-studio"),
            "ollama": ("http://localhost:11434", ""),
            "litellm": ("", ""),
        }.get(provider, ("", ""))
        configured = config.MODEL_PROVIDER
        url_value = default_url
        key_value = default_key
        if provider == configured:
            url_value = os.environ.get("MODEL_BASE_URL", default_url)
            key_value = os.environ.get("MODEL_API_KEY", default_key)
        # The endpoint and the key belong to the provider.  A widget keeps
        # its value by key, so the value is corrected here, in the same run
        # in which the widget is rendered - a state set in a run where the
        # widget was not rendered is discarded by Streamlit.
        if st.session_state.get("settings_endpoint_provider") != provider:
            st.session_state["settings_base_url"] = url_value
            st.session_state["settings_api_key"] = key_value
            st.session_state["settings_endpoint_provider"] = provider
        # Whatever is typed here is what the provider uses, so the inputs
        # are not decorative.
        providers.set_active_endpoint(
            st.session_state.get("settings_base_url", ""),
            st.session_state.get("settings_api_key", ""),
        )
        st.text_input(
            "Model base URL",
            key="settings_base_url",
            on_change=_on_endpoint_change,
        )
        st.text_input(
            "API key",
            key="settings_api_key",
            type="password",
            on_change=_on_endpoint_change,
        )

        st.divider()
        st.markdown("##### Data")
        if st.button("Scrape now", key="settings_scrape", width="stretch", disabled=DEMO_MODE):
            _run_scrape()
        if st.button("Refresh data", key="settings_refresh", width="stretch", type="primary"):
            _run_refresh()
        st.caption(
            f"Provider `{_active_provider()}` · "
            f"model `{st.session_state.get('applied_model') or 'default'}`"
        )


def _render_header(snapshot: dict, headline: str) -> None:
    """One clean row: wordmark, ticker, refresh, theme, settings."""
    brand_col, ticker_col, controls_col = st.columns([2, 6, 4])
    with brand_col:
        st.markdown(
            '<div class="tp-header" style="padding:.55rem .85rem;">'
            '<div class="tp-brand">Tapal <em>Goa</em></div></div>',
            unsafe_allow_html=True,
        )
    with ticker_col:
        # The headline itself lives in the strip below; repeating it here
        # would show the same story twice.  The header carries the status.
        # It counts the LOCAL stories, because those are the ones the feed
        # and the map show; the full corpus is in the tooltip.
        overview = snapshot["overview"]
        updated = _format_timestamp(overview.get("latest"), compact=True)
        local = int(overview.get("local", overview.get("total", 0)))
        corpus = int(overview.get("total", local))
        status = (
            f'<span class="tp-live"></span>'
            f"<b>{local:,}</b> local stories · "
            f"<b>{overview['sources']:,}</b> sources · "
            f"<b>{overview['localities']:,}</b> places"
            + (f" · updated {updated}" if updated else "")
        )
        st.markdown(
            '<div class="tp-header" style="padding:.55rem .85rem;border-left:none;'
            'border-right:none;border-radius:0;">'
            f'<div class="tp-summary" title="Corpus: {corpus:,} stories '
            f'({local:,} local)">{status}</div></div>',
            unsafe_allow_html=True,
        )
    with controls_col:
        c1, c2, c3 = st.columns([1.6, 1.5, 0.7])
        with c1:
            # "Refresh" rather than "Refresh data": the metadata beside it
            # was crowded on a narrow window, and the settings popover
            # carries the long label.
            if st.button(
                "Refresh", key="header_refresh", width="stretch", type="primary",
                help="Scrape, backfill, enrich and rebuild the index",
            ):
                _run_refresh()
        with c2:
            _render_theme_switch()
        with c3:
            _render_settings_popover()


def _render_corpus_metrics(snapshot: dict) -> None:
    """The corpus summary. One place only - the sidebar."""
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


def _render_ask_model_controls() -> None:
    """Compact provider / model selector, where LLM questions are asked."""
    c1, c2 = st.columns([2, 3])
    with c1:
        _render_model_controls("ask")
    with c2:
        _render_provider_status()


def _render_provider_status() -> None:
    """A live readout of the backend that will answer the question.

    A passive "Using X with Y" did not say whether the server was reachable
    or which model it actually has loaded.  The status is checked against
    the running server, so an unreachable endpoint or an unloaded model is
    visible before the question is asked.

    Only the active provider is checked: probing all three would add the
    timeout of every unreachable server to every render.
    """
    provider = _active_provider()
    model = _canonical_model() or st.session_state.get("applied_model") or "default"
    entry = provider_health(provider)
    if entry is None:
        st.markdown(
            f'<div class="tp-status warn"><b>{_esc(provider)}</b> · '
            f'{_esc(model)}<br><span>No health report for this provider.</span></div>',
            unsafe_allow_html=True,
        )
        return
    if entry.ok:
        loaded = entry.models or []
        # The model list is the server's, not ours: it says what is loaded.
        serving = (
            "model loaded" if not loaded or model in loaded
            else f"model not loaded (server has: {', '.join(loaded[:3])})"
        )
        ok_class = "ok" if (not loaded or model in loaded) else "warn"
        detail = f"· {entry.base_url} · {serving}"
        st.markdown(
            f'<div class="tp-status {ok_class}"><b>● {_esc(provider)}</b> · '
            f'{_esc(model)}<br><span>{_esc(detail)}</span></div>',
            unsafe_allow_html=True,
        )
        return
    reason = entry.error or entry.detail or "the endpoint did not answer"
    st.markdown(
        f'<div class="tp-status bad"><b>✕ {_esc(provider)} unreachable</b> · '
        f'{_esc(model)}<br><span>{_esc(reason)} — '
        f'answers fall back to keyword search.</span></div>',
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
            mojibake = repair_mojibake()
            snippets = repair_snippets()
            log.append(
                f"backfilled {located}, repaired {repaired}, "
                f"encoding {mojibake}, snippets {snippets}"
            )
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


def _active_filters() -> list[tuple[str, str, str]]:
    """The filters currently in force, as (kind, value, label) tuples."""
    chips: list[tuple[str, str, str]] = []
    for cat in st.session_state.category:
        chips.append(("category", cat, cat.replace("_", " ").title()))
    for value in st.session_state.district:
        chips.append(("district", value, value))
    for value in st.session_state.taluka:
        chips.append(("taluka", value, value))
    for value in st.session_state.sentiment:
        chips.append(("sentiment", str(value), SENTIMENT_LABEL[value]))
    if st.session_state.time_range:
        label = dict(TIME_OPTIONS).get(
            st.session_state.time_range, st.session_state.time_range
        )
        chips.append(("time_range", st.session_state.time_range, label))
    if st.session_state.search:
        chips.append(("search", st.session_state.search, st.session_state.search))
    if st.session_state.selected_locality:
        chips.append(
            ("locality", st.session_state.selected_locality,
             st.session_state.selected_locality)
        )
    return chips


def _clear_filter(kind: str, value: str) -> None:
    """Remove one active filter."""
    if kind == "category":
        st.session_state.category = [c for c in st.session_state.category if c != value]
    elif kind == "district":
        st.session_state.district = [d for d in st.session_state.district if d != value]
    elif kind == "taluka":
        st.session_state.taluka = [t for t in st.session_state.taluka if t != value]
    elif kind == "sentiment":
        st.session_state.sentiment = [
            v for v in st.session_state.sentiment if v != int(value)
        ]
    elif kind == "time_range":
        st.session_state.time_range = None
        st.session_state.time_range_label = TIME_OPTIONS[0][0]
    elif kind == "search":
        st.session_state.search = ""
    elif kind == "locality":
        st.session_state.selected_locality = None
        st.session_state.selected_article_id = None
        st.session_state.zoom_level = "state"
    # The address bar has to match the view: a link that still says
    # ?category=crime would re-apply the filter on the next reload.
    try:
        if kind in ("category", "locality") and kind in st.query_params:
            del st.query_params[kind]
    except Exception:  # noqa: BLE001
        pass
    st.rerun()


def _clear_locality() -> None:
    """Drop the selected place and reset the map view."""
    st.session_state.selected_locality = None
    st.session_state.selected_article_id = None
    st.session_state.zoom_level = "state"


def _show_more() -> None:
    """Grow the feed by a page."""
    st.session_state["feed_page_size"] = int(
        st.session_state.get("feed_page_size", 12)
    ) + 12


def _render_filter_chips(shown: int, total: int, filtered: pd.DataFrame,
                         snapshot: dict) -> None:
    """The result count and active filter chips.

    The header already carries the corpus totals (local stories, sources,
    places).  This strip therefore shows only the current view - how many
    dispatches are on screen and, when a filter narrows the list, what the
    narrowed slice contains.  Nothing is repeated.
    """
    chips = _active_filters()
    # A chosen place is a selection, not a filter: it does not narrow the
    # list, so it is not counted as one.
    narrowing = [c for c in chips if c[0] != "locality"]
    if narrowing:
        # The filter state has to be impossible to miss: the header counts
        # the whole corpus, so without this the map and the feed look like
        # they are showing all of it.
        st.markdown(
            f'<div class="tp-filterbar"><span class="tp-filterbar-dot"></span>'
            f"<b>{len(narrowing)} filter(s) active</b> · showing "
            f'<b>{shown}</b> of {total} dispatches</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="tp-count">Showing <b>{shown}</b> of {total} dispatches'
            "</div>",
            unsafe_allow_html=True,
        )
    if not narrowing:
        # Nothing is narrowed, so there is no second line to show: the
        # header already describes the whole corpus.
        return

    # The filtered slice: sources, places and geocoding coverage.  These
    # describe the narrowing, not the corpus.
    places = int(filtered["locality"].nunique()) if not filtered.empty else 0
    sources = int(filtered["source"].nunique()) if not filtered.empty else 0
    located = 0
    if not filtered.empty:
        located = int(
            sum(
                1 for lat, lon in zip(filtered["lat"], filtered["lon"])
                if not _is_missing(lat) and not _is_missing(lon)
            )
        )
    coverage = round(located / len(filtered) * 100) if len(filtered) else 0
    updated = ""
    if not filtered.empty and filtered["published"].notna().any():
        updated = str(filtered["published"].max())[:16].replace("T", " ")
    facts = (
        f'<div class="tp-count" style="margin-top:-.25rem">'
        f"filtered: <b>{_plural(sources, 'source')}</b> · "
        f"<b>{_plural(places, 'place')}</b> · "
        f"<b>{coverage}%</b> geocoded"
        + (f" · updated {updated}" if updated else "")
        + "</div>"
    )
    st.markdown(facts, unsafe_allow_html=True)
    columns = st.columns(min(len(chips), 4))
    for index, (kind, value, label) in enumerate(chips):
        with columns[index % len(columns)]:
            with st.container(key=f"tp_chip_{kind}_{value}"):
                st.button(
                    f"{label}  ×",
                    key=f"chip_{kind}_{value}",
                    help=f"Remove the {kind} filter",
                    width="stretch",
                    on_click=_clear_filter,
                    args=(kind, value),
                )


def _render_sidebar(places) -> None:
    with st.sidebar:
        # Filters and actions come first: they are what the user reaches for,
        # so they must not sit below a tall corpus block.
        st.markdown('<div class="tp-label">Filters</div>', unsafe_allow_html=True)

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
        search_col, clear_col = st.columns([4, 1])
        with search_col:
            # The placeholder has to fit a narrow sidebar: the earlier
            # "Search headlines… (press / to focus)" was clipped mid-word.
            st.text_input(
                "Search", key="search", placeholder="Search headlines…",
                help="Search the headlines (press / to focus)",
            )
        with clear_col:
            # The button only appears once there is something to clear.
            if st.session_state.search:
                with st.container(key="tp_search_clear"):
                    st.button("×", key="search_clear_btn", help="Clear the search (Esc)")

        st.toggle("Compact cards", key="compact_cards", help="Show more dispatches per screen")

        c1, c2 = st.columns(2)
        with c1:
            st.button("Reset", width="stretch", on_click=_reset_filters)
        with c2:
            if st.button(
                "Scrape", width="stretch", type="primary", disabled=DEMO_MODE,
            ):
                _run_scrape()

        st.divider()
        # The legend sits at the end of the sidebar: between the filters it
        # pushed District and Taluka out of reach, and eleven swatches in a
        # narrow column is a wall of colour.
        _render_legend()
        st.divider()
        # The disclaimer is a long block of fine print, so it is drawn in
        # the text colour rather than the muted one, which was too dim to
        # read against the sidebar.
        st.markdown(
            f'<div class="tp-note">{_esc(DISCLAIMER)}</div>',
            unsafe_allow_html=True,
        )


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


def _is_missing(value) -> bool:
    """True for a value that is absent, including pandas' NaN.

    A missing coordinate arrives from the database as NaN, and ``NaN is not
    None`` is true, so a plain None check would treat every statewide story
    as pinned.
    """
    if value is None:
        return True
    try:
        return bool(math.isnan(float(value)))
    except (TypeError, ValueError):
        return False


def _is_demo_record(a) -> bool:
    """True when a record comes from the synthetic sample data.

    The sample file marks its rows with the source "Tapal Demo" and a
    "Demo:" title prefix.  Either is enough, so a record stays
    recognisable even if one of the two is edited.
    """
    source = str(a.get("source") or "").strip().lower()
    title = str(a.get("title") or "").strip().lower()
    return "demo" in source or title.startswith("demo:") or title.startswith("tapal demo")


DEMO_SOURCE_LABEL = "Demo source"


def _source_label(record) -> str:
    """The source of a record, with synthetic outlets masked out.

    The demo banner says the records are synthetic, so attributing them to
    a real newsroom ("Herald Goa") would be misleading.  A synthetic record
    is credited to a neutral "Demo source" instead.
    """
    source = str(record.get("source") or "").strip()
    if not source:
        return ""
    if _is_demo_record(record):
        return DEMO_SOURCE_LABEL
    return source


def _corpus_is_demo(articles) -> bool:
    """True when the corpus being shown is the synthetic sample.

    The banner follows the data, not the DEMO_MODE flag: a server started
    with DEMO_MODE=1 but pointed at the live database must not claim its
    stories are synthetic.
    """
    for record in articles:
        if _is_demo_record(record):
            return True
    return False


# --------------------------------------------------------------- story card


def _story_card(a) -> None:
    cat = a.get("category") or "other"
    colour = _category_colour(cat)
    loc = a.get("locality") or "Goa-wide"
    title = _esc(a["title"])
    if len(title) > 150:
        # Cut on a word boundary so the headline never ends mid-word.
        cut = title[:150].rsplit(" ", 1)[0].rstrip(",;:-")
        title = cut + "…"
    hook = _esc(hook_line(a))
    source = _esc(_source_label(a))
    when = _esc(_relative_time(a.get("published")))
    active = st.session_state.get("selected_article_id") == a.get("id")
    cls = "tp-card active" if active else "tp-card"
    demo_tag = (
        '<span class="tp-chip live">Demo record</span>'
        if _is_demo_record(a)
        else ""
    )
    # A story with no coordinates is statewide: say so rather than inventing
    # a location for it.  A missing coordinate comes back from pandas as
    # NaN, not None, so it has to be tested with notna.
    lat, lon = a.get("lat"), a.get("lon")
    has_pin = (
        lat is not None and lon is not None
        and not _is_missing(lat) and not _is_missing(lon)
    )
    place_label = (
        f"📍 {_esc(loc)}" if has_pin else f"🌐 {_esc(loc)} · statewide"
    )
    no_pin = "" if has_pin else '<span class="tp-chip">No pin</span>'

    # The markup is assembled here rather than written as an indented block:
    # Streamlit's markdown parser turns an indented tag on a line of its own
    # into a code block, which printed the label as literal HTML.
    foot_parts = [
        f'<span class="tp-chip">{source}</span>',
        f'<span class="tp-chip">{place_label}</span>',
    ]
    if no_pin:
        foot_parts.append(no_pin)
    if demo_tag:
        foot_parts.append(demo_tag)
    if active:
        foot_parts.append('<span class="tp-chip live">● On the map</span>')

    card_html = "".join([
        f'<div class="{cls}" data-locality="{_esc(loc)}" '
        f'data-article="{_esc(a.get("id"))}" style="--tp-cat:{colour}">',
        '<div class="tp-card-head">',
        f'<span class="tp-dot" style="background:{colour}"></span>',
        f'<span class="tp-cat" style="color:{colour}">'
        f'{_category_mark(cat)} {_esc(cat.replace("_", " "))}</span>',
        f'<span class="tp-when">{when}</span>',
        "</div>",
        f'<p class="tp-title"><a href="{_esc(a.get("link") or "#")}" '
        f'target="_blank" rel="noopener noreferrer">{title}</a></p>',
        f'<p class="tp-hook">{hook}</p>' if hook else "",
        '<div class="tp-foot">',
        "".join(foot_parts),
        "</div>",
        "</div>",
    ])

    with st.container():
        st.markdown(card_html, unsafe_allow_html=True)
        c1, c2 = st.columns([1, 1])
        with c1:
            if has_pin:
                if st.button(
                    "Show on map", key=f"map_{a['id']}", width="stretch",
                    type="primary" if active else "secondary",
                ):
                    _select_article(a["id"], loc)
            else:
                # Nothing to show on the map.  This is metadata, not an
                # action, so it is a label rather than a button.
                st.markdown(
                    '<div class="tp-nomap" title="This story is not pinned '
                    'to a place">No map pin</div>',
                    unsafe_allow_html=True,
                )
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
    palette = category_colours(dark_mode)
    taluka_counts: dict[str, int] = {}
    taluka_colour: dict[str, str] = {}
    taluka_df = df[df["taluka"].notna()]
    if not taluka_df.empty:
        for tk, group in taluka_df.groupby("taluka"):
            cats = [c for c in group["category"].dropna() if c in palette]
            dominant = Counter(cats).most_common(1)[0][0] if cats else "other"
            taluka_counts[tk] = len(group)
            taluka_colour[tk] = palette.get(dominant, palette["other"])

    stats: dict[str, dict] = {}
    for loc, group in df.groupby(df["locality"].fillna("Goa-wide")):
        loc = loc or "Goa-wide"
        cats = [c for c in group["category"].dropna() if c in palette]
        dominant = Counter(cats).most_common(1)[0][0] if cats else "other"
        stats[loc] = {
            "n": len(group), "category": dominant,
            "colour": palette.get(dominant, palette["other"]),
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
    # The chart fills the pane: the height comes from CSS and Plotly simply
    # draws into its container.  A number baked into the figure went stale
    # whenever the pane changed, which left the map short.
    fig.update_layout(autosize=True, height=None)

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
    """The category key.

    It lives in the sidebar, beside the category filter, so the map area
    holds only geographic labels.  A region name on the map (GOA, ARABIAN
    SEA) can then never be mistaken for a filter control.

    The swatches are laid out in two columns: in one column the key was
    taller than the filter it belongs to.
    """
    palette = category_colours(_theme().name == "dark")
    items = "".join(
        f'<span class="tp-legend-item">'
        f'<i style="background:{colour}"></i>{_esc(cat.replace("_", " "))}</span>'
        for cat, colour in palette.items()
    )
    st.markdown(
        f'<div class="tp-panel" style="padding:.55rem .7rem;margin-top:.5rem">'
        f'<div class="tp-label" style="margin-bottom:.35rem">Pin colour</div>'
        f'<div class="tp-legend">{items}</div></div>',
        unsafe_allow_html=True,
    )


def _filtered_snapshot(snapshot: dict, filtered: pd.DataFrame) -> dict:
    """The Pulse numbers for the stories the feed is showing.

    Every aggregate the Pulse tab prints — hotspots, sources, the 7-day
    timeline and the sentiment mix — is recomputed from the filtered
    frame, so the tab cannot contradict the list above it.  An empty
    frame yields empty panels and a zeroed timeline, not the global
    numbers.
    """
    out = dict(snapshot)
    out["hotspots"] = _hotspot_counts(filtered)
    out["sources"] = _group_counts(filtered, "source")
    out["timeline"] = _filtered_timeline(filtered)
    out["sentiment"] = _filtered_sentiment(filtered)
    out["category_mix"] = _filtered_category_mix(filtered)
    return out


def _group_counts(filtered: pd.DataFrame, column: str) -> list[dict]:
    """Counts per value of a column, biggest first.

    The source column is masked for synthetic records, so the Pulse panel
    never credits a demo story to a real newsroom.
    """
    counts: Counter = Counter()
    if column in filtered.columns:
        for value in filtered[column].dropna():
            text = str(value).strip()
            if not text:
                continue
            if column == "source":
                # A demo row is not a real outlet; the label is generic.
                frame = filtered[filtered[column].astype(str).str.strip() == text]
                if not frame.empty and frame.apply(
                    lambda row: _is_demo_record(row), axis=1
                ).any():
                    text = DEMO_SOURCE_LABEL
            counts[text] += 1
    return [
        {"taluka": k, "source": k, "category": "other", "count": v}
        for k, v in counts.most_common()
    ]


def _hotspot_counts(filtered: pd.DataFrame) -> list[dict]:
    """Taluka counts with each taluka's dominant category, biggest first."""
    if "taluka" not in filtered.columns or filtered.empty:
        return []
    rows = []
    counts = Counter(
        str(v).strip() for v in filtered["taluka"].dropna() if str(v).strip()
    )
    for taluka, count in counts.most_common(5):
        cats = Counter(
            str(c) for c in filtered.loc[
                filtered["taluka"].astype(str).str.strip() == taluka, "category"
            ].dropna() if str(c).strip()
        ) if "category" in filtered.columns else Counter()
        rows.append({
            "taluka": taluka,
            "source": taluka,
            "category": cats.most_common(1)[0][0] if cats else "other",
            "count": count,
        })
    return rows


def _filtered_timeline(filtered: pd.DataFrame, days: int = 7) -> list[dict]:
    """Per-day counts over the last `days` days, from the filtered frame.

    The window matches ``insights.timeline`` (the trailing week in UTC),
    so the zero days line up with the global chart.
    """
    counts: Counter = Counter()
    if "published" in filtered.columns:
        for value in filtered["published"].dropna():
            day = str(value)[:10]
            if len(day) == 10 and day[4] == "-" and day[7] == "-":
                counts[day] += 1
    today = datetime.now(timezone.utc).date()
    out = []
    for i in range(days):
        day = (today - timedelta(days=days - 1 - i)).isoformat()
        out.append({"day": day, "count": counts.get(day, 0)})
    return out


def _filtered_sentiment(filtered: pd.DataFrame) -> dict:
    """Sentiment buckets for the filtered frame (missing counts neutral)."""
    out = {"negative": 0, "neutral": 0, "positive": 0}
    if "sentiment" not in filtered.columns:
        return out
    keys = {-1: "negative", 0: "neutral", 1: "positive"}
    for value in filtered["sentiment"].fillna(0):
        try:
            out[keys.get(int(value), "neutral")] += 1
        except (TypeError, ValueError):
            out["neutral"] += 1
    return out


def _filtered_category_mix(filtered: pd.DataFrame) -> list[dict]:
    """Category shares for the filtered frame, canonical order first."""
    if "category" not in filtered.columns or filtered.empty:
        return []
    counts = Counter(
        str(c).strip() or "other"
        for c in filtered["category"].fillna("other")
    )
    total = sum(counts.values()) or 1
    order = {cat: i for i, cat in enumerate(CATEGORIES)}
    rows = [
        {"category": cat, "count": n, "pct": round(n / total * 100, 1)}
        for cat, n in counts.items()
    ]
    rows.sort(key=lambda r: (order.get(r["category"], len(order)), -r["count"]))
    return rows


def _render_insights(snapshot: dict, filtered: pd.DataFrame | None = None) -> None:
    """The Pulse tab.

    It describes the same slice the feed shows: with a filter applied the
    hotspots, the sources and the activity follow it, so the numbers cannot
    contradict the list above.
    """
    if filtered is not None:
        snapshot = _filtered_snapshot(snapshot, filtered)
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
            f'<div style="max-height:220px;overflow-y:auto">{rows}</div></div>',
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
        chunks = []
        for item in group["items"]:
            # The briefing carries the same markers as the feed cards: a
            # statewide story says so instead of wearing a pin glyph, and
            # a synthetic row is badged as a demo record.
            if item.get("has_pin", True):
                place = f'📍 {_esc(item["locality"])}'
            else:
                place = f'🌐 {_esc(item["locality"])} · statewide · No pin'
            demo = (
                ' · <span class="tp-chip live">Demo record</span>'
                if item.get("is_demo")
                else ""
            )
            source = _esc(
                DEMO_SOURCE_LABEL if item.get("is_demo")
                else (item.get("source") or "")
            )
            chunks.append(
                f'<a class="tp-brief-item" href="{_esc(item["link"])}" '
                f'target="_blank" rel="noopener noreferrer">'
                f'<b>{_esc(item["title"])}</b>'
                + (f'<i>{_esc(item["hook"])}</i>' if item["hook"] else "")
                + f'<small>{source} · {_esc(item["when"])} · '
                  f'{place}{demo}</small></a>'
            )
        items = "".join(chunks)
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

    # Restore the saved provider and theme before anything is drawn.
    saved_provider = settings.get_setting("provider", "")
    if saved_provider:
        providers.set_active_provider(saved_provider)

    if "theme_toggle" not in st.session_state:
        saved = settings.get_setting("theme_preference", "System")
        st.session_state.theme_preference = (
            saved if saved in ("System", "Light", "Dark") else "System"
        )
    theme = _theme()
    _inject_css(theme)

    query_params = st.query_params
    # A deep link applies its filters once, when the page is opened.  It
    # used to be re-applied on every run, so clearing a filter that came
    # from the URL was undone immediately: the list became empty, the
    # parameter filled it again, and the chip appeared to do nothing.
    if not st.session_state.get("url_filters_applied"):
        st.session_state["url_filters_applied"] = True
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

    recent = get_articles(order_by="published DESC", local_only=True)
    recent_articles = recent.head(12).to_dict("records") if not recent.empty else []
    headline = recent_articles[0]["title"] if recent_articles else ""

    _render_header(snapshot, headline)
    _render_headline_strip(recent_articles)
    _render_sync_bridge()

    # The banner follows the data, not the DEMO_MODE flag: a server started
    # with DEMO_MODE=1 but pointed at the live database must not claim its
    # stories are synthetic, and a demo database must always say so.
    if _corpus_is_demo(recent_articles):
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
        local_only=True,
    )
    # The unfiltered corpus size, so the feed can say "X of Y dispatches".
    total_local = len(get_articles(local_only=True))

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
            # The keyed container lets the CSS give the map its own pane,
            # so the page never scrolls: only the dispatch list moves.
            with st.container(key="tp_map_pane"):
                event = st.plotly_chart(
                    fig, on_select="rerun", key="goamap", selection_mode="points",
                    width="stretch",
                    config={"displayModeBar": False, "scrollZoom": True},
                )
                # Rendered after the chart so the bridge can float it over
                # the canvas without moving any node Streamlit owns.
                _render_map_controls()

            if event and event.selection:
                points = event.selection.get("points", [])
                if points:
                    custom = points[0].get("customdata")
                    if custom:
                        value = (
                            custom[0]
                            if isinstance(custom, (list, tuple))
                            else custom
                        )
                        kind = (
                            custom[1]
                            if isinstance(custom, (list, tuple)) and len(custom) > 1
                            else "locality"
                        )
                        if value and kind == "taluka":
                            # A taluka click filters the feed by that taluka.
                            if value not in st.session_state.taluka:
                                st.session_state.taluka = [value]
                                st.session_state.selected_locality = None
                                st.rerun()
                        elif value and kind == "district":
                            if value not in st.session_state.district:
                                st.session_state.district = [value]
                                st.session_state.selected_locality = None
                                st.rerun()
                        elif value and value != st.session_state.selected_locality:
                            st.session_state.selected_locality = value
                            st.session_state.zoom_level = "village"
                            st.rerun()
        with panel_col:
            # The dispatch list scrolls inside its own pane, so the map
            # stays exactly where it is.
            with st.container(key="tp_feed_pane"):
                selected = st.session_state.selected_locality
                # When a place is selected the list shows only that place,
                # so the count has to say so as well.
                shown = len(df)
                if selected:
                    shown = int((df["locality"] == selected).sum())
                _render_filter_chips(shown, total_local, df, snapshot)
                if selected:
                    place = place_by_name(selected, places)
                    st.markdown(
                        f'<div class="tp-label">Dispatch</div>'
                        f'<div style="font-size:1.18rem;font-weight:700;'
                        f'letter-spacing:-.02em;color:var(--tp-text);margin-bottom:.15rem">'
                        f'📍 {_esc(selected)}</div>'
                        f'<div style="font-size:.7rem;color:var(--tp-muted);'
                        f'margin-bottom:.6rem">'
                        f'{_esc(breadcrumb(selected, places))}</div>',
                        unsafe_allow_html=True,
                    )
                    sub = df[df["locality"] == selected]
                    st.markdown(
                        f'<div class="tp-label">'
                        f'{_plural(len(sub), "story", "stories")} pinned here</div>',
                        unsafe_allow_html=True,
                    )
                    for _, article in sub.iterrows():
                        _story_card(article)
                    if sub.empty:
                        st.markdown(
                            '<div class="tp-empty">No stories here match the '
                            'current filters.</div>',
                            unsafe_allow_html=True,
                        )
                    with st.container(key="tp_clear_selection"):
                        st.button(
                            "Clear selection", key="clear_sel", width="stretch",
                            help="Clear the selected place (Esc)",
                            on_click=_clear_locality,
                        )
                else:
                    st.markdown(
                        '<div class="tp-label">Latest dispatches</div>',
                        unsafe_allow_html=True,
                    )
                    page_size = st.session_state.get("feed_page_size", 12)
                    latest = df.head(page_size)
                    if latest.empty:
                        if total_local == 0:
                            st.markdown(
                                '<div class="tp-empty">No articles yet — run '
                                '<b>tapal scrape</b> or <b>tapal demo</b>.</div>',
                                unsafe_allow_html=True,
                            )
                        else:
                            st.markdown(
                                '<div class="tp-empty">No dispatches match these '
                                'filters. Clear a chip above, or scrape more '
                                'articles.</div>',
                                unsafe_allow_html=True,
                            )
                    for _, article in latest.iterrows():
                        _story_card(article)
                    remaining = len(df) - len(latest)
                    if remaining > 0:
                        st.button(
                            f"Show more ({remaining} remaining)",
                            key="show_more",
                            width="stretch",
                            on_click=_show_more,
                        )


    with tab_brief:
        _render_briefing()

    with tab_pulse:
        # The whole tab describes the filtered slice, timeline and
        # sentiment included, so it cannot contradict the feed.
        pulse = _filtered_snapshot(snapshot, df)
        _render_insights(pulse)
        timeline = pulse["timeline"]
        peak = max((t["count"] for t in timeline), default=0) or 1

        def _bar_height(count: int) -> int:
            # A zero day draws no bar at all; a real day always draws at
            # least a stub, so 0, 1 and the peak stay distinguishable.
            if count <= 0:
                return 0
            return max(3, round(count / peak * 74))

        bars = "".join(
            f'<div style="flex:1;display:flex;flex-direction:column;'
            f'align-items:center;gap:.35rem"'
            f' title="{_day_label(t["day"])}: {t["count"]} '
            f'{"story" if t["count"] == 1 else "stories"}">'
            f'<div style="width:100%;height:{_bar_height(t["count"])}px;'
            f'border-radius:5px 5px 2px 2px;background:var(--tp-text);opacity:.75"></div>'
            f'<span style="font-size:.6rem;color:var(--tp-muted)">'
            f'{_day_label(t["day"])}</span></div>'
            for t in timeline
        )
        if sum(t["count"] for t in timeline) == 0:
            activity_body = (
                '<div class="tp-empty">No stories in this slice in the last 7 days.</div>'
            )
        else:
            activity_body = (
                f'<div style="display:flex;gap:.45rem;align-items:flex-end;'
                f'height:96px;margin-top:.6rem">{bars}</div>'
            )
        st.markdown(
            '<div class="tp-panel" style="margin-top:.5rem">'
            '<div class="tp-label">7-day activity</div>'
            f'{activity_body}</div>',
            unsafe_allow_html=True,
        )
        sentiment = pulse["sentiment"]
        total_sent = sum(sentiment.values()) or 1
        if sum(sentiment.values()) == 0:
            sent_rows = '<div class="tp-empty">No sentiment data for this slice.</div>'
        else:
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
        _render_ask_model_controls()
        if not llm_available():
            st.warning(
                "LiteLLM is not installed or failed to import — AI summaries, "
                "enrichment and SQL generation are disabled. The map, filters, "
                "briefing and insights still work."
            )
        else:
            active = provider_health(_active_provider())
            if not active.ok:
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
                sql_failed = False
                try:
                    sql, params, path = sqlqa.generate_sql(question)
                    if not sqlqa.is_select_only(sql):
                        st.error("Generated query failed the safety guard and was not run.")
                        sql_failed = True
                    else:
                        # The parameters come with the statement; without
                        # them SQLite reports a cryptic binding error.
                        columns, rows = sqlqa.run_sql(sql, params)
                        # The placeholders carry no information on their
                        # own, so the values are shown as well.
                        st.code(sqlqa.show_sql(sql, params), language="sql")
                        if rows:
                            st.dataframe(
                                [dict(zip(columns, row)) for row in rows],
                                width="stretch",
                            )
                            st.caption(
                                f"{_plural(len(rows), 'row')} returned"
                            )
                        else:
                            st.write("No results — no local stories match that query.")
                except Exception as exc:  # noqa: BLE001
                    st.error(f"SQL path failed: {exc}")
                    sql_failed = True
                if sql_failed and route == "sql":
                    # Fall back to the semantic search rather than leaving
                    # the user with nothing.
                    st.info("Falling back to a search of the article index.")
                    route = "rag"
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
                                    # The timestamp is parsed and rendered in
                                    # one place, so it never reads as
                                    # "05:58 :50", and a synthetic source is
                                    # masked here as well as on the cards.
                                    source = meta.get("source") or ""
                                    if _is_demo_record(meta):
                                        source = DEMO_SOURCE_LABEL
                                    st.caption(
                                        f"{source}  ·  "
                                        f"{meta.get('locality') or 'Goa-wide'}  ·  "
                                        f"{_format_timestamp(meta.get('published'))}"
                                    )
                                    # The indexed document opens with the
                                    # title; the card already shows it, so
                                    # do not print it twice.
                                    document = res["document"] or ""
                                    title = meta.get("title") or ""
                                    if title and document.startswith(title):
                                        document = document[len(title):].lstrip(" .:-")
                                    excerpt = _clip_text(document, 500)
                                    st.write(excerpt)
                                    if excerpt and not excerpt.endswith(("…", ".", "!", "?")):
                                        # A sentence that stops mid-way is an
                                        # excerpt, and says so.
                                        st.caption("Excerpt ends here — open the source for the full report.")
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
