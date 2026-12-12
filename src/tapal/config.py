"""Tapal configuration: env, categories, colours, sources, thresholds."""

from __future__ import annotations

import os
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()

# --- LLM / LiteLLM ---------------------------------------------------------
NVIDIA_NIM_API_KEY = os.getenv("NVIDIA_NIM_API_KEY", "")
CHAT_MODEL = os.getenv("CHAT_MODEL", "nvidia_nim/meta/llama-3.1-70b-instruct")
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "10"))
TOP_K = int(os.getenv("TOP_K", "5"))

# --- Model provider abstraction --------------------------------------------
# The active inference provider is chosen purely by environment variables, so
# no business logic has to change when the model server changes.
#
#   MODEL_PROVIDER=lmstudio   OpenAI-compatible server (LM Studio by default)
#   MODEL_PROVIDER=ollama     Ollama native /api/chat
#   MODEL_PROVIDER=litellm    LiteLLM passthrough (NVIDIA NIM and friends)
#
# MODEL_NAME is the model id the server knows.  LM Studio reports the model
# in its "publisher/name" form, e.g. "google/gemma-4-e2b"; Ollama uses a
# tag such as "lfm3:1.7b".
MODEL_PROVIDER = os.getenv("MODEL_PROVIDER", "lmstudio").strip().lower()
MODEL_NAME = os.getenv("MODEL_NAME", "google/gemma-4-e2b").strip()
MODEL_BASE_URL = os.getenv("MODEL_BASE_URL", "http://localhost:1234/v1").rstrip("/")
# LM Studio accepts any non-empty key; the value is never checked remotely.
MODEL_API_KEY = os.getenv("MODEL_API_KEY", "lm-studio")
# Reasoning effort for hybrid reasoning models (Gemma 4, Qwen3, ...).
# Tapal never surfaces a model's chain of thought - it would leak the prompt
# into the UI - so the default is "none".  Use "" to leave the server's
# default alone.
MODEL_REASONING_EFFORT = os.getenv("MODEL_REASONING_EFFORT", "none").strip()

# Ollama (local, default provider). TAG default is the Liquid LFM model.
# OLLAMA_BASE_URL is the new name; OLLAMA_API_BASE is kept as a fallback so
# existing .env files keep working.
def _resolve_ollama_base_url(env: dict) -> str:
    """Pick the Ollama base URL.

    ``OLLAMA_BASE_URL`` is the current name and wins when both are present.
    ``OLLAMA_API_BASE`` is the legacy name and is still honoured.
    """
    return (
        env.get("OLLAMA_BASE_URL")
        or env.get("OLLAMA_API_BASE")
        or "http://localhost:11434"
    ).rstrip("/")


OLLAMA_BASE_URL = _resolve_ollama_base_url(os.environ)
OLLAMA_API_BASE = OLLAMA_BASE_URL
OLLAMA_TAG = os.getenv("OLLAMA_TAG", "lfm3:1.7b")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", OLLAMA_TAG).strip()

# Per-role model overrides. Empty means "use the provider's default model",
# which keeps the provider abstraction meaningful: a role is never tied to a
# concrete backend.
ENRICH_MODEL = os.getenv("ENRICH_MODEL", "").strip()
ROUTER_MODEL = os.getenv("ROUTER_MODEL", "").strip()
ANSWER_MODEL = os.getenv("ANSWER_MODEL", "").strip()
FALLBACK_MODEL = os.getenv("FALLBACK_MODEL", "").strip()
LLM_TIMEOUT = int(os.getenv("LLM_TIMEOUT", "120"))
# A health check runs while the page is rendering, so it has to fail fast:
# an unreachable server must not hold the dashboard for the generation
# timeout.
HEALTH_TIMEOUT = float(os.getenv("HEALTH_TIMEOUT", "3"))
EMBED_PROVIDER = os.getenv("EMBED_PROVIDER", "default")  # default | ollama

# RAG distance thresholds (cosine distance, 0..2, lower = more similar).
# A hit is accepted if distance <= RAG_STRICT, OR distance <= RAG_LOOSE AND at
# least one content word of the query appears as a whole word in the hit's
# title/snippet (hybrid vector + keyword acceptance).
RAG_STRICT = float(os.getenv("RAG_STRICT", "0.45"))
RAG_LOOSE = float(os.getenv("RAG_LOOSE", "0.70"))

# --- Paths -----------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(BASE_DIR, "data")
GOA_STATE = os.path.join(DATA_DIR, "goa_state.geojson")
GOA_DISTRICTS = os.path.join(DATA_DIR, "goa_districts.geojson")
GOA_TALUKAS = os.path.join(DATA_DIR, "goa_talukas.geojson")
# Maharashtra and Karnataka, clipped to a window around Goa: map context only.
GOA_CONTEXT_STATES = os.path.join(DATA_DIR, "goa_context_states.geojson")
# The national highways through Goa, clipped to the map window.
GOA_HIGHWAYS = os.path.join(DATA_DIR, "goa_highways.geojson")
PLACES_PATH = os.path.join(DATA_DIR, "places.json")

DEMO_MODE = os.getenv("DEMO_MODE") == "1"
DEMO_DB = os.getenv("DEMO_DB", os.path.join(BASE_DIR, ".cache", "demo.db"))
DEMO_SAMPLE = os.path.join(DATA_DIR, "sample_articles.csv")


def db_path() -> str:
    """Return the active database path.

    When DEMO_MODE=1, the demo database is used so that demo data never
    mixes with live scraped data.  An explicit DB_PATH env var always wins.
    """
    explicit = os.environ.get("DB_PATH")
    if explicit:
        return explicit
    if DEMO_MODE:
        return DEMO_DB
    return os.path.join(BASE_DIR, ".cache", "tapal.db")


def chroma_dir() -> str:
    return os.environ.get("CHROMA_DIR", os.path.join(BASE_DIR, ".cache", "chroma"))

# --- Categories ------------------------------------------------------------
CATEGORIES = [
    "crime",
    "accident",
    "govt_scheme",
    "tourism",
    "civic",
    "environment",
    "politics",
    "economy",
    "weather",
    "culture_sports",
    "other",
]

CATEGORY_COLOURS = {
    "crime": "#ef4444",
    "accident": "#f97316",
    "govt_scheme": "#3b82f6",
    "tourism": "#22c55e",
    "civic": "#a855f7",
    "weather": "#06b6d4",
    "politics": "#818cf8",
    "economy": "#9f7aea",
    "environment": "#14b8a6",
    "culture_sports": "#f6bd60",
    "other": "#94a3b8",
}

# The same categories for a light background.  The bright shades above are
# unreadable on a white panel, so light mode uses the darker step of each
# ramp; every one clears 4.5:1 against the #F7F7F7 surface.
CATEGORY_COLOURS_LIGHT = {
    "crime": "#b91c1c",
    "accident": "#c2410c",
    "govt_scheme": "#1d4ed8",
    "tourism": "#15803d",
    "civic": "#7e22ce",
    "weather": "#0f766e",
    "politics": "#4338ca",
    "economy": "#6b21a8",
    "environment": "#3f6212",
    "culture_sports": "#b45309",
    "other": "#5b6472",
}


def category_colours(dark: bool = True) -> dict[str, str]:
    """Category colours for the given theme."""
    return CATEGORY_COLOURS if dark else CATEGORY_COLOURS_LIGHT

SENTIMENTS = [-1, 0, 1]

# --- Sources ---------------------------------------------------------------
USER_AGENT = "Tapal/0.1 (portfolio project)"
REQUEST_TIMEOUT = 10
REQUEST_DELAY = 2.0  # seconds between requests

SOURCES = [
    {
        "id": "herald_goa",
        "name": "Herald Goa",
        "rss": "https://www.heraldgoa.in/feed/",
        "module": "tapal.scrapers.herald",
    },
    {
        "id": "the_goan",
        "name": "The Goan",
        "rss": "https://thegoan.net.in/feed/",
        "module": "tapal.scrapers.thegoan",
    },
    {
        "id": "navhind_times",
        "name": "Navhind Times",
        "rss": "https://www.navhindtimes.in/feed/",
        "module": "tapal.scrapers.navhind",
    },
    {
        "id": "toi_goa",
        "name": "Times of India Goa",
        "rss": "https://timesofindia.indiatimes.com/rssfeeds/296589292.cms",
        "module": "tapal.scrapers.toi_goa",
    },
    {
        "id": "gov_goa",
        "name": "goa.gov.in",
        "rss": None,
        "module": "tapal.scrapers.govgoa",
    },
]

# --- Map -------------------------------------------------------------------
GOA_LAT_MIN, GOA_LAT_MAX = 14.9, 15.8
GOA_LON_MIN, GOA_LON_MAX = 73.6, 74.4
GOA_CENTER_LAT = 15.35
GOA_CENTER_LON = 74.0
LAND_COLOUR = "#f5f1e6"
BORDER_COLOUR = "#888888"
SEA_COLOUR = "#dbeafe"
DEFAULT_ZOOM = 1.6

# --- Immersive map palette -------------------------------------------------
# Deep-ocean backdrop with a teal horizon glow, a warm sand landmass and a
# luminous coastline.  The map draws its own depth: a stacked land extrusion,
# a soft outer halo, luminous pins and an animated pulse on the active pin.
SEA_DEEP = "#071a3d"
SEA_MID = "#0d2f5e"
SEA_HORIZON = "#155e8a"
SEA_SHALLOW = "#1b7fa8"
LAND_TOP = "#f7ecd4"
LAND_MID = "#ead7ae"
LAND_DEEP = "#c9ad7d"
LAND_EDGE = "#a8875a"
COAST_GLOW = "#38bdf8"
COAST_GLOW_SOFT = "rgba(56,189,248,0.18)"
TALUKA_LINE = "rgba(255,255,255,0.22)"
TALUKA_LINE_STRONG = "rgba(255,255,255,0.45)"
DISTRICT_LINE = "#7dd3fc"
LABEL_INK = "#e2e8f0"
LABEL_INK_DIM = "rgba(226,232,240,0.55)"
PIN_RING = "#f8fafc"
PIN_SELECT = "#fbbf24"


@lru_cache
def config() -> dict:
    return {
        "CHAT_MODEL": CHAT_MODEL,
        "BATCH_SIZE": BATCH_SIZE,
        "TOP_K": TOP_K,
        "DB_PATH": db_path(),
        "CHROMA_DIR": chroma_dir(),
    }
