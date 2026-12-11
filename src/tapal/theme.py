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
    land="#0A0A0A",
    land_top="#121212",
    land_edge="#2A2A2A",
    context=("#070707", "#050505"),
    district=("#101010", "#0B0B0B"),
    taluka_fill="rgba(255,255,255,0.018)",
    taluka_line="#242424",
    district_line="#3C3C3C",
    label="#FFFFFF",
    label_dim="#7A7A7A",
    label_halo="#000000",
    pin_ring="#FFFFFF",
    pin_select="#FFFFFF",
    legend_bg="rgba(10,10,10,0.92)",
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
    land="#F7F7F7",
    land_top="#FFFFFF",
    land_edge="#C9C9C9",
    context=("#F1F1F1", "#F5F5F5"),
    district=("#FFFFFF", "#FAFAFA"),
    taluka_fill="rgba(0,0,0,0.012)",
    taluka_line="#DCDCDC",
    district_line="#B8B8B8",
    label="#000000",
    label_dim="#6B6B6B",
    label_halo="#FFFFFF",
    pin_ring="#000000",
    pin_select="#000000",
    legend_bg="rgba(255,255,255,0.94)",
)

THEMES = {"dark": DARK, "light": LIGHT}


def get_theme(dark: bool = True) -> Theme:
    """Return the theme for a boolean flag."""
    return DARK if dark else LIGHT
