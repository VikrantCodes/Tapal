"""Inline SVG icons.

The toolbar used OS emoji (🖥, ☀, 🌙, ⚙️).  Emoji render differently on
every platform, carry their own colours and cannot be styled, so they clash
with a monochrome interface.  These are drawn from scratch: one hairline
stroke, ``currentColor``, no fills, so they inherit the theme exactly.
"""

from __future__ import annotations

_STROKE = (
    'fill="none" stroke="currentColor" stroke-width="1.5" '
    'stroke-linecap="round" stroke-linejoin="round"'
)


def _svg(body: str, size: int = 17) -> str:
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" {_STROKE} '
        f'aria-hidden="true" focusable="false">{body}</svg>'
    )


#: A monitor: the theme follows the operating system.
SYSTEM = _svg(
    '<rect x="3" y="4" width="18" height="12" rx="2"/>'
    '<path d="M8 20h8M12 16v4"/>'
)

#: A sun with rays.
LIGHT = _svg(
    '<circle cx="12" cy="12" r="4"/>'
    '<path d="M12 2v2M12 20v2M2 12h2M20 12h2'
    'M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4'
    'M19.1 4.9l-1.4 1.4M6.3 17.7l-1.4 1.4"/>'
)

#: A crescent moon.
DARK = _svg(
    '<path d="M20.5 14.8A8.6 8.6 0 0 1 9.2 3.5a8.6 8.6 0 1 0 11.3 11.3z"/>'
)

#: A sun-and-moon mark, used when the preference is "System".
AUTO = _svg(
    '<circle cx="8" cy="8" r="3.2"/>'
    '<path d="M15.6 16.2A5 5 0 1 0 10.2 7.6a4.2 4.2 0 0 0 5.4 8.6z"/>'
)

#: Three sliders, for the settings button.
SETTINGS = _svg(
    '<path d="M4 7h16M4 12h16M4 17h16"/>'
    '<circle cx="9.5" cy="7" r="2.1"/>'
    '<circle cx="15" cy="12" r="2.1"/>'
    '<circle cx="8" cy="17" r="2.1"/>'
)

#: A magnifier, for the search field.
SEARCH = _svg(
    '<circle cx="10.5" cy="10.5" r="6.5"/>'
    '<path d="M15.5 15.5L21 21"/>'
)

#: A small cross, for clearing a filter chip.
CLOSE = _svg('<path d="M6 6l12 12M18 6L6 18"/>', size=13)

#: A pin, used in the active-locality chip.
PIN = _svg(
    '<path d="M12 21s7-6.1 7-11a7 7 0 1 0-14 0c0 4.9 7 11 7 11z"/>'
    '<circle cx="12" cy="10" r="2.4"/>', size=13
)

ALL = {
    "system": SYSTEM,
    "light": LIGHT,
    "dark": DARK,
    "auto": AUTO,
    "settings": SETTINGS,
    "search": SEARCH,
    "close": CLOSE,
    "pin": PIN,
}
