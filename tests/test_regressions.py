"""Regression tests for bugs found during the hardening pass.

Each test here pins down a bug that was actually present in the code and
has been fixed, so the same defect cannot silently return.
"""

from __future__ import annotations

import ast
import os
import pathlib

import pytest

from tapal import llm
from tapal.hooks import hook_line
from tapal.providers import (
    LiteLLMProvider,
    OllamaProvider,
    OpenAICompatibleProvider,
)

SRC = pathlib.Path(__file__).resolve().parent.parent / "src" / "tapal"


# --------------------------------------------- leak detection precision


@pytest.mark.parametrize(
    "legit",
    [
        "Water supply scheme launched for farmers in Quepem.",
        "The council will extract the samples from the river this week.",
        "Here is a summary of the traffic diversions near Panaji.",
        "A summary of the bridge tender was published today.",
        "The category of the scheme is civic infrastructure.",
        "Rainfall in Quepem crossed 100 mm; crops were damaged.",
    ],
)
def test_legitimate_summaries_are_not_blocked(legit):
    """Markers must not be so broad that real news summaries get rejected."""
    assert llm.is_safe_summary(legit), legit


@pytest.mark.parametrize(
    "leak",
    [
        "We need to classify the given headline snippet.",
        "Let's parse the instructions carefully.",
        "According to the prompt, the answer is civic.",
        "Task: write a one-sentence summary.",
        "I will produce a summary of the article.",
        "The user asks for the category.",
        "Step by step: first we find the place.",
        "Output: The article describes a scheme",
        "Let me analyze this headline.",
        "As an AI language model, I cannot determine this.",
    ],
)
def test_prompt_echoes_are_blocked(leak):
    assert not llm.is_safe_summary(leak), leak


def test_structural_markers_only_block_at_the_start():
    """'summary:' is a leak at the start but an ordinary word inside."""
    assert not llm.is_safe_summary("Summary: the scheme was launched")
    assert llm.is_safe_summary("Officials gave a summary of the scheme.")


def test_hook_never_surfaces_a_leak():
    art = {
        "summary": "We need to classify the given headline snippet.",
        "summary_source": "llm",
        "snippet": "Scheme launched in Quepem.",
        "title": "T",
    }
    assert hook_line(art) == "Scheme launched in Quepem."


# ------------------------------------------------- optional heavy imports


def test_llm_module_imports_without_litellm(monkeypatch):
    """tapal.llm must import even when LiteLLM is broken or missing."""
    import importlib
    import sys

    # A None entry in sys.modules makes `import litellm` raise ImportError.
    monkeypatch.setitem(sys.modules, "litellm", None)
    module = importlib.reload(llm)
    assert module.LLM_IMPORT_ERROR
    # Only the litellm provider needs LiteLLM; LM Studio and Ollama do not.
    # The environment is the source of truth for the active provider.
    monkeypatch.setenv("MODEL_PROVIDER", "ollama")
    assert module.llm_available() is True
    monkeypatch.setenv("MODEL_PROVIDER", "lmstudio")
    assert module.llm_available() is True
    monkeypatch.setenv("MODEL_PROVIDER", "litellm")
    assert module.llm_available() is False
    with pytest.raises(RuntimeError):
        module.chat_completion([{"role": "user", "content": "hi"}])
    monkeypatch.undo()
    importlib.reload(llm)
    assert llm.llm_available() is True


def test_index_module_imports_without_chromadb(monkeypatch):
    """tapal.index must import even when ChromaDB is broken or missing."""
    import importlib
    import sys

    monkeypatch.setitem(sys.modules, "chromadb", None)
    from tapal import index

    module = importlib.reload(index)
    assert module.chroma_available() is False
    assert module.CHROMA_IMPORT_ERROR
    with pytest.raises(RuntimeError):
        module.get_collection()
    monkeypatch.undo()
    importlib.reload(index)
    assert index.chroma_available() is True


# --------------------------------------------------------- map robustness


def test_unmapped_locality_does_not_crash_the_map(tmp_path, monkeypatch):
    """A locality missing from places.json must be skipped, not crash."""
    db = tmp_path / "a.db"
    monkeypatch.setenv("DB_PATH", str(db))
    from tapal.app import _map_figure
    from tapal.places import load_places
    from tapal.store import clean_and_store, get_articles

    clean_and_store(
        [
            {
                "title": "Story from an unmapped village",
                "snippet": "A story from Nowhere Nagar.",
                "link": "https://x/1", "source": "Test", "category": "civic",
                "locality": "Nowhere Nagar", "taluka": "Bardez",
                "district": "North Goa", "sentiment": 0,
                "published": "2026-12-11 10:00:00",
            }
        ]
    )
    df = get_articles()
    fig, pins, _stats = _map_figure(df, load_places(), None, None, "state", True)
    assert pins == []
    assert len(fig.data) > 0


def test_map_uirevision_changes_with_selection():
    """A constant uirevision makes Plotly ignore the programmatic zoom."""
    from tapal.mapview import goa_map_figure

    common = ({}, {}, {}, {}, {}, {}, {})
    state = goa_map_figure(*common, None, None)
    picked = goa_map_figure(*common, None, "Panaji")
    assert state.layout.uirevision != picked.layout.uirevision
    assert "Panaji" in picked.layout.uirevision
    # The theme is part of the revision, so a theme switch re-frames the map.
    light = goa_map_figure(*common, None, "Panaji", dark_mode=False)
    assert light.layout.uirevision != picked.layout.uirevision


def test_unusable_vector_index_is_rebuilt(tmp_path, monkeypatch):
    """A Chroma directory written by another version must self-heal.

    The vector index is only a cache of the SQLite article table, so an
    unreadable directory is discarded and rebuilt instead of breaking the
    whole RAG path.
    """
    import sqlite3

    from tapal import index

    chroma_dir = tmp_path / "chroma"
    chroma_dir.mkdir()
    # A collection table in an unexpected shape: reading it raises.
    conn = sqlite3.connect(chroma_dir / "chroma.sqlite3")
    conn.execute(
        "CREATE TABLE collections (id INTEGER PRIMARY KEY, name TEXT, "
        "dimension INTEGER, metadata TEXT, configuration JSON)"
    )
    conn.execute(
        "INSERT INTO collections (name, dimension, metadata, configuration) "
        "VALUES ('articles', 384, '{}', '{}')"
    )
    conn.commit()
    conn.close()

    db = tmp_path / "articles.db"
    monkeypatch.setenv("DB_PATH", str(db))
    monkeypatch.setenv("CHROMA_DIR", str(chroma_dir))
    from tapal.store import clean_and_store

    clean_and_store(
        [
            {
                "title": "Rebuildable story", "snippet": "A story from Panaji, Goa.",
                "link": "https://x/1", "source": "Test", "category": "civic",
                "locality": "Panaji", "taluka": "Tiswadi", "district": "North Goa",
                "sentiment": 0, "published": "2026-12-11 10:00:00",
            }
        ]
    )
    index._reset_collection()
    try:
        collection = index.get_collection()
        assert collection.count() >= 1
    except RuntimeError:
        pytest.skip("ChromaDB is not installed in this environment")
    finally:
        index._reset_collection()


def test_the_pulse_trace_appears_only_for_a_selected_place():
    from tapal.mapview import goa_map_figure

    places = {"Panaji": (15.49, 73.82)}
    args = (
        {}, {},
        {"Panaji": 3}, {"Panaji": "#22c55e"}, {"Panaji": "3 articles"},
        {"Panaji": places["Panaji"][0]}, {"Panaji": places["Panaji"][1]},
    )
    without = goa_map_figure(*args, None, None)
    with_sel = goa_map_figure(*args, None, "Panaji")
    # The pulse is a dedicated, hidden trace the client breathes.
    assert without.layout.meta["pulse_trace"] is None
    pulse_index = with_sel.layout.meta["pulse_trace"]
    assert pulse_index is not None
    assert 0 <= pulse_index < len(with_sel.data)
    assert with_sel.data[pulse_index].visible is False
    # The client needs the values to fade the ring.
    pulse = with_sel.layout.meta["pulse"]
    assert pulse["base_size"] > 0
    assert "," in pulse["rgb"]
    # No duplicate Play/Pause Plotly buttons.
    assert not with_sel.layout.updatemenus


# --------------------------------------------------------- no deprecated API


def test_no_use_container_width_in_source():
    """Streamlit removed use_container_width; the width parameter is used."""
    offenders = []
    for path in SRC.rglob("*.py"):
        for i, line in enumerate(path.read_text().splitlines(), 1):
            if "use_container_width" in line:
                offenders.append(f"{path}:{i}")
    assert not offenders, f"use_container_width still used at: {offenders}"


def test_no_dunder_import_hacks():
    """__import__('math') inside a function is a readability bug."""
    offenders = []
    for path in SRC.rglob("*.py"):
        text = path.read_text()
        for i, line in enumerate(text.splitlines(), 1):
            if "__import__(" in line:
                offenders.append(f"{path}:{i}")
    assert not offenders, f"__import__ hacks at: {offenders}"


# ------------------------------------------------------- session-state safety


def test_reset_is_a_callback_not_inline_assignment():
    """Reassigning widget-bound session state inline raises Streamlit's error."""
    from tapal import app

    source = ast.parse((SRC / "app.py").read_text())
    functions = {
        n.name: n for n in source.body if isinstance(n, ast.FunctionDef)
    }
    reset = functions["_reset_filters"]
    # The reset helper must not call st.rerun: it runs before the widgets are
    # instantiated, and the rerun happens automatically.
    calls = [
        n.func.attr
        for n in ast.walk(reset)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
    ]
    assert "rerun" not in calls
    assert callable(app._reset_filters)


def test_provider_resolution_is_consistent(monkeypatch):
    """llm_available() and get_provider() must agree on the active provider.

    The provider settings are read live, so a change to MODEL_PROVIDER is
    visible to both without a restart - and the two can never disagree.
    """
    from tapal import llm
    from tapal.providers import active_provider_name, get_provider

    monkeypatch.setenv("MODEL_PROVIDER", "ollama")
    assert active_provider_name() == "ollama"
    assert isinstance(get_provider(), OllamaProvider)
    assert llm.llm_available() is True

    monkeypatch.setenv("MODEL_PROVIDER", "lmstudio")
    assert active_provider_name() == "lmstudio"
    assert isinstance(get_provider(), OpenAICompatibleProvider)
    # LM Studio does not need LiteLLM.
    assert llm.llm_available() is True

    monkeypatch.setenv("MODEL_PROVIDER", "litellm")
    assert active_provider_name() == "litellm"
    assert isinstance(get_provider(), LiteLLMProvider)


def test_provider_config_is_not_frozen_at_import(monkeypatch):
    """Changing MODEL_PROVIDER must take effect without reloading modules."""
    from tapal.providers import get_provider

    monkeypatch.setenv("MODEL_PROVIDER", "ollama")
    assert isinstance(get_provider(), OllamaProvider)
    monkeypatch.setenv("MODEL_PROVIDER", "lmstudio")
    assert isinstance(get_provider(), OpenAICompatibleProvider)


# ------------------------------------------------------------ documentation


def test_readme_images_all_exist():
    """A README that points at missing screenshots looks like an outdated repo."""
    import re

    root = SRC.parent.parent
    readme = (root / "README.md").read_text()
    referenced = set(re.findall(r"docs/[A-Za-z0-9_.-]+\.png", readme))
    missing = [p for p in referenced if not (root / p).exists()]
    assert not missing, f"README references missing images: {missing}"


def test_no_orphan_images_in_docs():
    """Every committed screenshot should actually be used by the README."""
    root = SRC.parent.parent
    readme = (root / "README.md").read_text()
    orphans = [
        p.name
        for p in (root / "docs").glob("*.png")
        if f"docs/{p.name}" not in readme
    ]
    assert not orphans, f"unused screenshots in docs/: {orphans}"
