"""Capture README screenshots from the running dashboard.

Usage:  python scripts/shoot_screenshots.py <base_url> <out_dir>

The script drives the real Streamlit app with Playwright so the images in
README.md always show the interface that is actually in the repository.
"""

from __future__ import annotations

import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

WIDTH, HEIGHT = 1680, 1180
TABLIST = '[role="tablist"]'


def settle(page, seconds: float = 3.0) -> None:
    """Wait for Streamlit to finish re-running."""
    page.wait_for_timeout(int(seconds * 1000))


def shot(page, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    page.screenshot(path=str(out / name), full_page=False)
    print(f"  wrote {name}")


def open_tab(page, label: str) -> bool:
    """Click a Streamlit tab by its visible label (emoji included)."""
    try:
        page.get_by_role("tab", name=label, exact=True).first.click()
        settle(page, 4.0)
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"  (tab {label!r} not found: {str(exc).splitlines()[0]})")
        return False


def set_theme(page, theme: str) -> bool:
    """Switch the dashboard to a theme through its own popover."""
    try:
        page.locator(".st-key-tp_theme_popover button").first.click()
        settle(page, 1.5)
        page.locator(f".st-key-tp_theme_{theme} button").first.click()
        settle(page, 4.0)
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"  (theme {theme!r} not switched: {str(exc).splitlines()[0]})")
        return False


def pick_category(page, name: str = "Crime") -> bool:
    """Select one value in the first sidebar multiselect.

    The option label carries an emoji prefix ("🚨 Crime"), so the option is
    matched by role with a loose name pattern.
    """
    import re

    try:
        box = page.locator('[data-testid="stMultiSelect"]').first
        box.click()
        settle(page, 1.5)
        page.get_by_role("option", name=re.compile(rf"\b{re.escape(name)}\b")).first.click()
        settle(page, 1.5)
        page.keyboard.press("Escape")
        settle(page, 4.0)
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"  (category filter skipped: {str(exc).splitlines()[0]})")
        return False


def main() -> int:
    base = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8522"
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "docs").resolve()

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(
            viewport={"width": WIDTH, "height": HEIGHT}, device_scale_factor=2
        )
        page.goto(base, wait_until="networkidle", timeout=90_000)
        settle(page, 7.0)

        # The dark theme is the default look of the dashboard.
        if set_theme(page, "Dark"):
            page.reload(wait_until="networkidle")
            settle(page, 6.0)

        # 1. Map tab, all categories, nothing selected.
        shot(page, out, "map_all.png")

        # 2. Map tab with a category filter applied.
        if pick_category(page, "Crime"):
            shot(page, out, "map_demo.png")

        # 3. The briefing tab.
        if open_tab(page, "Briefing"):
            shot(page, out, "ui_briefing.png")

        # 4. The pulse tab.
        if open_tab(page, "Pulse"):
            shot(page, out, "ui_pulse.png")

        # 5. Back to the map with a locality selected.
        if open_tab(page, "Map"):
            try:
                page.get_by_role("button", name="Show on map").first.click()
                settle(page, 5.0)
                shot(page, out, "ui_state.png")
            except Exception as exc:  # noqa: BLE001
                print(f"  (locality selection skipped: {str(exc).splitlines()[0]})")

        # 6. The same views in light mode, so the README shows both palettes.
        if set_theme(page, "Light"):
            page.reload(wait_until="networkidle")
            settle(page, 6.0)
            shot(page, out, "map_all_light.png")
            try:
                page.get_by_role("button", name="Show on map").first.click()
                settle(page, 5.0)
                shot(page, out, "ui_state_light.png")
            except Exception as exc:  # noqa: BLE001
                print(f"  (light selection skipped: {str(exc).splitlines()[0]})")

        browser.close()
    print("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
