"""Persisted user settings for the dashboard.

A tiny JSON file next to the other local state.  It holds the choices the
user makes in the UI - currently the selected model - so the dashboard comes
back the way it was left after a restart.

Every function degrades gracefully: if the file cannot be read or written the
dashboard keeps working with the defaults.
"""

from __future__ import annotations

import json
import os
from typing import Any

SETTINGS_FILE = "settings.json"

DEFAULT_SETTINGS: dict[str, Any] = {
    "model": "",
    "provider": "",
    "dark_mode": "1",
}


def settings_path() -> str:
    """Where the settings file lives."""
    from tapal.config import db_path

    return os.path.join(os.path.dirname(os.path.abspath(db_path())), SETTINGS_FILE)


def load_settings() -> dict[str, Any]:
    """Read the settings, falling back to the defaults."""
    settings = dict(DEFAULT_SETTINGS)
    try:
        with open(settings_path(), encoding="utf-8") as fh:
            stored = json.load(fh)
    except Exception:  # noqa: BLE001
        return settings
    if isinstance(stored, dict):
        settings.update(stored)
    return settings


def save_settings(settings: dict[str, Any]) -> bool:
    """Write the settings. Returns True when they were stored."""
    try:
        path = settings_path()
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(settings, fh, indent=2)
        return True
    except Exception:  # noqa: BLE001
        return False


def get_setting(key: str, default: str = "") -> str:
    """Read one setting."""
    value = load_settings().get(key, default)
    return str(value) if value is not None else default


def set_setting(key: str, value: str) -> bool:
    """Write one setting, keeping the others."""
    settings = load_settings()
    settings[key] = value
    return save_settings(settings)


def selected_model() -> str:
    """The model the user last chose in the dashboard ("" when unset)."""
    return get_setting("model", "")


def set_selected_model(model: str | None) -> bool:
    """Remember the model's choice."""
    return set_setting("model", (model or "").strip())
