"""The two themes, in one place.

The dashboard and the map draw from the same tokens, so switching the theme
restyles both at once and they can never drift apart.

Dark mode is pitch black with white text; light mode is pure white with
black text.  The map palette follows the same rule: the sea is the primary
background, the land is the surface colour, and the borders are the border
colour.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Theme:
    """A complete set of colour tokens."""

    name: str

    # --- interface ---
    bg: str
    surface: str
    surface_alt: str
    border: str
    border_strong: str
    text: str
    muted: str
    accent: str
    accent_soft: str

    # --- map ---
    sea: str
    sea_deep: str
    sea_shallow: str
    coast: str
    land: str
    land_top: str
    land_edge: str
    context: tuple[str, str]
    district: tuple[str, str]
    taluka_fill: str
    taluka_line: str
    district_line: str
    label: str
    label_dim: str
    label_halo: str
    pin_ring: str
    pin_select: str
    legend_bg: str
    # --- map strokes ---
    # The boundaries are drawn as hairlines, not as heavy outlines.  A pure
    # black or pure white coastline reads as a cut-out on the opposite theme.
    state_stroke: str
    state_stroke_width: float
    coast_width: float
    district_width: float
    taluka_width: float
    # The national highways, drawn as context under the pins.
    road: str
    road_width: float

    def css_variables(self) -> str:
        """The tokens as CSS custom properties."""
        return (
            f"--tp-bg: {self.bg};"
            f"--tp-surface: {self.surface};"
            f"--tp-surface-alt: {self.surface_alt};"
            f"--tp-border: {self.border};"
            f"--tp-border-strong: {self.border_strong};"
            f"--tp-text: {self.text};"
            f"--tp-muted: {self.muted};"
            f"--tp-accent: {self.accent};"
            f"--tp-accent-soft: {self.accent_soft};"
        )


DARK = Theme(
    name="dark",
    bg="#000000",
    surface="#0A0A0A",
    surface_alt="#121212",
    border="#1A1A1A",
    border_strong="#2A2A2A",
    text="#FFFFFF",
    muted="#9A9A9A",
    accent="#FFFFFF",
    accent_soft="rgba(255,255,255,0.10)",
    sea="#000000",
    sea_deep="#000000",
    sea_shallow="#080808",
    coast="#FFFFFF",
    # Goa has to read as a shape of its own: the neighbouring states are
    # drawn around it, and with the same tone the whole area looked like
    # one polygon.
    land="#121212",
    land_top="#181818",
    land_edge="#222222",
    context=("#060606", "#040404"),
    district=("#101010", "#0B0B0B"),
    taluka_fill="rgba(255,255,255,0.018)",
    # The internal boundaries have to be perceptible: #1A1A1A on the #0A0A0A
    # land is 1.2:1, so the talukas read as one undifferentiated shape.
    taluka_line="#303030",
    district_line="#4A4A4A",
    label="#FFFFFF",
    label_dim="#7A7A7A",
    label_halo="#000000",
    pin_ring="#FFFFFF",
    pin_select="#FFFFFF",
    legend_bg="rgba(10,10,10,0.92)",
    state_stroke="#333333",
    state_stroke_width=0.7,
    coast_width=1.0,
    district_width=1.0,
    taluka_width=0.9,
    road="#4A4A4A",
    road_width=1.6,
)

LIGHT = Theme(
    name="light",
    bg="#FFFFFF",
    surface="#F7F7F7",
    surface_alt="#EFEFEF",
    border="#E2E2E2",
    border_strong="#CFCFCF",
    text="#000000",
    muted="#525252",
    accent="#000000",
    accent_soft="rgba(0,0,0,0.06)",
    sea="#FFFFFF",
    sea_deep="#FFFFFF",
    sea_shallow="#FAFAFA",
    coast="#000000",
    # Goa is white and its neighbours are grey, so the state reads as a
    # shape of its own rather than as one shaded polygon.
    land="#FFFFFF",
    land_top="#FFFFFF",
    land_edge="#E4E4E4",
    context=("#E0E0E0", "#E8E8E8"),
    district=("#FFFFFF", "#FAFAFA"),
    taluka_fill="rgba(0,0,0,0.012)",
    # #EAEAEA on the #F7F7F7 land is 1.1:1: the talukas disappeared and
    # Goa read as a single shaded shape.
    taluka_line="#C4C4C4",
    district_line="#9E9E9E",
    label="#000000",
    label_dim="#6B6B6B",
    label_halo="#FFFFFF",
    pin_ring="#000000",
    pin_select="#000000",
    legend_bg="rgba(255,255,255,0.94)",
    state_stroke="#D0D0D0",
    state_stroke_width=0.7,
    coast_width=1.0,
    district_width=1.1,
    taluka_width=0.9,
    road="#9E9E9E",
    road_width=1.8,
)

THEMES = {"dark": DARK, "light": LIGHT}


def get_theme(dark: bool = True) -> Theme:
    """Return the theme for a boolean flag."""
    return DARK if dark else LIGHT
