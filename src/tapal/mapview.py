"""Immersive Plotly map of Goa: drawn boundary, luminous coast, glowing pins.

No map tiles and no external map services: every pixel is drawn from the
public Census 2011 GeoJSON boundaries in ``data/``.

Rendering layers (bottom to top):
  1. Ocean backdrop   - deep-sea plate, horizon glow, depth contours.
  2. Land extrusion   - the state polygon stacked in N offset slices so the
                        landmass reads as a raised plateau with a shadow.
  3. Coast halo       - a wide, low-opacity luminous stroke around the land.
  4. Talukas          - translucent fills tinted by dominant category plus
                        luminous internal borders.
  5. Districts        - brighter border lines for the North/South divide.
  6. Pin halos        - concentric glow rings behind each locality pin.
  7. Pins             - solid cores sized by article count.
  8. Labels           - taluka names always; locality labels only for the
                        selected place and the busiest pins (decluttering).
  9. Pulse animation  - Plotly frames that breathe the selected pin when a
                        locality is active.
"""

from __future__ import annotations

import math
from typing import Any

import plotly.graph_objects as go

from tapal.config import (
    CATEGORY_COLOURS,
    COAST_GLOW,
    COAST_GLOW_SOFT,
    DISTRICT_LINE,
    LABEL_INK,
    LABEL_INK_DIM,
    LAND_DEEP,
    LAND_MID,
    LAND_TOP,
    PIN_RING,
    PIN_SELECT,
    SEA_DEEP,
    SEA_HORIZON,
    SEA_MID,
    SEA_SHALLOW,
    TALUKA_LINE,
    TALUKA_LINE_STRONG,
)
from tapal.geo import load_districts, load_state, load_talukas, projected_rings, project

# Land extrusion: how many stacked slices and how far each is pushed down.
EXTRUSION_SLICES = 9
EXTRUSION_DROP = 0.0075
# Halo rings behind a pin: (size multiplier, opacity).
PIN_GLOW = ((2.9, 0.05), (2.15, 0.10), (1.55, 0.18))
# Pulse animation timing.
PULSE_FRAMES = 22
PULSE_INTERVAL_MS = 55


def _polygon_centroid(ring: list[tuple[float, float]]) -> tuple[float, float]:
    """Simple centroid of a closed ring (lon, lat)."""
    pts = ring[:-1] if ring and ring[0] == ring[-1] else ring
    if not pts:
        return 0.0, 0.0
    lx = sum(p[0] for p in pts) / len(pts)
    ly = sum(p[1] for p in pts) / len(pts)
    return lx, ly


def _lerp_hex(a: str, b: str, t: float) -> str:
    """Blend two hex colours; t=0 -> a, t=1 -> b."""
    t = max(0.0, min(1.0, t))

    def _rgb(h: str) -> tuple[int, int, int]:
        h = h.lstrip("#")
        return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)

    ar, ag, ab = _rgb(a)
    br, bg, bb = _rgb(b)
    return "#%02x%02x%02x" % (
        round(ar + (br - ar) * t),
        round(ag + (bg - ag) * t),
        round(ab + (bb - ab) * t),
    )


def _rgba(hex_colour: str, alpha: float) -> str:
    h = hex_colour.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


def _rings_lonlat(feature: dict[str, Any]) -> list[list[tuple[float, float]]]:
    """Outer rings [(lon, lat), ...] from a single feature (Polygon/MultiPolygon)."""
    from tapal.geo import _rings_from_geometry

    return _rings_from_geometry(feature.get("geometry", {}))


def _nudge(points: list[list[float]], min_dist: float = 0.028) -> list[list[float]]:
    """Nudge label points apart so overlapping labels separate (simple pass)."""
    nudged = [list(p) for p in points]
    step = 0.010
    for i in range(len(nudged)):
        for j in range(i + 1, len(nudged)):
            dx = nudged[i][0] - nudged[j][0]
            dy = nudged[i][1] - nudged[j][1]
            if (dx * dx + dy * dy) ** 0.5 < min_dist:
                nudged[j][1] -= step
                nudged[j][0] += step * 0.6
    return nudged


def _rect(cx: float, cy: float, half_w: float, half_h: float) -> tuple[list[float], list[float]]:
    """Closed rectangle path as separate x and y coordinate lists."""
    xs = [cx - half_w, cx + half_w, cx + half_w, cx - half_w, cx - half_w]
    ys = [cy - half_h, cy - half_h, cy + half_h, cy + half_h, cy - half_h]
    return xs, ys


def _scale_rings(
    rings: list[tuple[list[float], list[float]]],
    factor: float,
    cx: float,
    cy: float,
) -> list[tuple[list[float], list[float]]]:
    """Scale every ring outward from (cx, cy)."""
    out = []
    for xs, ys in rings:
        out.append((
            [cx + (x - cx) * factor for x in xs],
            [cy + (y - cy) * factor for y in ys],
        ))
    return out


def _depth_contours(state_b: dict[str, float]) -> list[tuple[list[float], list[float]]]:
    """Concentric rounded rectangles used as abyssal depth contours."""
    cx = (state_b["xmin"] + state_b["xmax"]) / 2
    cy = (state_b["ymin"] + state_b["ymax"]) / 2
    half_w = (state_b["xmax"] - state_b["xmin"]) / 2
    half_h = (state_b["ymax"] - state_b["ymin"]) / 2
    return [
        _rect(cx, cy, half_w * factor, half_h * factor)
        for factor in (1.25, 1.55, 1.9, 2.35, 2.9)
    ]


def _pulse_frames(
    sel_x: float,
    sel_y: float,
    base_size: float,
    colour: str,
) -> list[go.Frame]:
    """Frames that breathe a ring around the selected pin."""
    frames: list[go.Frame] = []
    for i in range(PULSE_FRAMES):
        phase = i / PULSE_FRAMES
        # ease-out expansion then reset, so the loop feels like a heartbeat
        scale = 1.0 + 1.9 * (1 - (1 - phase) ** 2)
        opacity = max(0.0, 0.55 * (1 - phase) ** 1.4)
        frames.append(
            go.Frame(
                data=[
                    go.Scatter(
                        x=[sel_x], y=[sel_y],
                        mode="markers",
                        marker=dict(
                            size=base_size * scale,
                            color=_rgba(colour, opacity),
                            line=dict(color=_rgba(PIN_SELECT, opacity * 0.9), width=2),
                            symbol="circle",
                        ),
                        hoverinfo="skip",
                        showlegend=False,
                    )
                ],
                name=f"pulse{i}",
            )
        )
    return frames


def goa_map_figure(
    taluka_counts: dict[str, int],
    taluka_colour: dict[str, str],
    place_counts: dict[str, int],
    place_colour: dict[str, str],
    place_hover: dict[str, str],
    place_lat: dict[str, float],
    place_lon: dict[str, float],
    highlighted_taluka: str | None = None,
    selected_locality: str | None = None,
    top_labels: int = 8,
    show_animation: bool = True,
) -> go.Figure:
    """Build the immersive Goa map figure.

    Args:
        taluka_counts: article count per taluka.
        taluka_colour: dominant category colour per taluka.
        place_counts: article count per locality.
        place_colour: dominant category colour per locality.
        place_hover: hover text per locality.
        place_lat / place_lon: coordinates per locality.
        highlighted_taluka: taluka under an active filter.
        selected_locality: locality to highlight (glowing, pulsing).
        top_labels: how many non-selected pins get a text label.
        show_animation: build the pulse animation frames.
    """
    state_feats = load_state()
    district_feats = load_districts()
    taluka_feats = load_talukas()

    # Projected bounds of the state for axis ranges.
    state_pr = projected_rings(state_feats)
    all_x = [v for xs, _ in state_pr for v in xs]
    all_y = [v for _, ys in state_pr for v in ys]
    state_b = {
        "xmin": min(all_x), "xmax": max(all_x),
        "ymin": min(all_y), "ymax": max(all_y),
    }

    fig = go.Figure()

    # ------------------------------------------------------------------ 1. sea
    cx = (state_b["xmin"] + state_b["xmax"]) / 2
    cy = (state_b["ymin"] + state_b["ymax"]) / 2
    state_rings = projected_rings(state_feats)

    # The ocean is built from scaled copies of the land polygon so the water
    # follows Goa's real coastline: a bright turquoise rim in the shallows
    # that grades out into abyssal blue.
    ocean_ramp = (
        (3.00, SEA_DEEP),
        (2.20, _lerp_hex(SEA_DEEP, SEA_MID, 0.7)),
        (1.78, SEA_MID),
        (1.50, _lerp_hex(SEA_MID, SEA_HORIZON, 0.75)),
        (1.30, SEA_HORIZON),
        (1.175, _lerp_hex(SEA_HORIZON, SEA_SHALLOW, 0.65)),
        (1.10, SEA_SHALLOW),
        (1.055, _lerp_hex(SEA_SHALLOW, COAST_GLOW, 0.45)),
        (1.025, _lerp_hex(SEA_SHALLOW, COAST_GLOW, 0.8)),
    )
    for factor, colour in ocean_ramp:
        for xs, ys in _scale_rings(state_rings, factor, cx, cy):
            fig.add_trace(go.Scatter(
                x=xs, y=ys,
                mode="lines", fill="toself",
                fillcolor=colour,
                line=dict(width=0),
                hoverinfo="skip", showlegend=False,
            ))
    # Abyssal contours for depth.
    for i, (xs, ys) in enumerate(_depth_contours(state_b)):
        fig.add_trace(go.Scatter(
            x=xs, y=ys,
            mode="lines",
            line=dict(color=_rgba(SEA_MID, 0.45 - i * 0.07), width=1.2),
            fill="toself",
            fillcolor="rgba(0,0,0,0)",
            hoverinfo="skip", showlegend=False,
        ))

    # ------------------------------------------------- 2. land extrusion (depth)
    # Stacked slices: bottom (deep, offset down) to top (sand).
    for i in range(EXTRUSION_SLICES, 0, -1):
        t = i / EXTRUSION_SLICES
        colour = _lerp_hex(LAND_DEEP, LAND_TOP, (1 - t) ** 0.85)
        offset = -(EXTRUSION_DROP * (i - 1))
        for xs, ys in state_rings:
            fig.add_trace(go.Scatter(
                x=[x + 0.006 for x in xs],
                y=[y + offset for y in ys],
                mode="lines", fill="toself",
                fillcolor=colour,
                line=dict(color=_rgba(LAND_DEEP, 0.55), width=0.6),
                hoverinfo="skip", showlegend=False,
            ))

    # ------------------------------------------------------- 3. luminous coast
    # Outer beach rim, then the glow, then the crisp shoreline.
    for xs, ys in state_rings:
        fig.add_trace(go.Scatter(
            x=[x + 0.004 for x in xs],
            y=[y - 0.004 for y in ys],
            mode="lines",
            line=dict(color=_rgba(SEA_SHALLOW, 0.85), width=7),
            hoverinfo="skip", showlegend=False,
        ))
    for xs, ys in state_rings:
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="lines",
            line=dict(color=COAST_GLOW_SOFT, width=11),
            hoverinfo="skip", showlegend=False,
        ))
    for xs, ys in state_rings:
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="lines",
            line=dict(color=_rgba(COAST_GLOW, 0.9), width=2.4),
            hoverinfo="skip", showlegend=False,
        ))

    # ------------------------------------------------------------- 4. talukas
    for feat in taluka_feats:
        props = feat.get("properties", {})
        name = props.get("sdtname") or props.get("name") or ""
        if not name:
            continue
        count = taluka_counts.get(name, 0)
        tint = taluka_colour.get(name)
        if highlighted_taluka == name:
            fill = _rgba(PIN_SELECT, 0.34)
            line_colour = PIN_SELECT
        elif count and tint:
            fill = _rgba(tint, 0.20)
            line_colour = TALUKA_LINE
        else:
            fill = _rgba(LAND_TOP, 0.10)
            line_colour = TALUKA_LINE
        for xs, ys in projected_rings([feat], tol=0.0005):
            fig.add_trace(go.Scatter(
                x=xs, y=ys, mode="lines", fill="toself",
                fillcolor=fill,
                line=dict(color=line_colour, width=1.1),
                hovertemplate=(
                    f"<b>{name}</b><br>"
                    f"Articles: {count}<br>"
                    f"{'Active filter' if highlighted_taluka == name else 'Tap to filter'}"
                    "<extra></extra>"
                ),
                showlegend=False,
            ))

    # ----------------------------------------------------------- 5. districts
    for xs, ys in projected_rings(district_feats):
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="lines",
            line=dict(color=_rgba(DISTRICT_LINE, 0.85), width=2.4),
            hoverinfo="skip", showlegend=False,
        ))

    # ---------------------------------------------------- 6/7. pin halos + pins
    pin_x: list[float] = []
    pin_y: list[float] = []
    pin_colour: list[str] = []
    pin_size: list[float] = []
    pin_custom: list[list[Any]] = []
    pin_name: list[str] = []
    max_count = max(place_counts.values()) if place_counts else 1

    for name, count in place_counts.items():
        if count <= 0:
            continue
        x, y = project(place_lon[name], place_lat[name])
        colour = place_colour.get(name, "#94a3b8")
        is_selected = name == selected_locality
        # sqrt scaling keeps big locations from swallowing the map.
        size = 11 + 22 * math.sqrt(count / max_count)
        if is_selected:
            size *= 1.12
        pin_x.append(x)
        pin_y.append(y)
        pin_colour.append(colour)
        pin_size.append(size)
        pin_custom.append([name, place_hover.get(name, "")])
        pin_name.append(name)

    # Glow halos: one trace per ring size keeps opacities independent.
    for mult, opacity in PIN_GLOW:
        fig.add_trace(go.Scatter(
            x=pin_x, y=pin_y,
            mode="markers",
            marker=dict(
                size=[s * mult for s in pin_size],
                color=[_rgba(c, opacity) for c in pin_colour],
                line=dict(width=0),
                symbol="circle",
            ),
            hoverinfo="skip",
            showlegend=False,
        ))

    fig.add_trace(go.Scatter(
        x=pin_x, y=pin_y,
        mode="markers",
        marker=dict(
            size=pin_size,
            color=pin_colour,
            line=dict(color=PIN_RING, width=2.0),
            symbol="circle",
        ),
        customdata=pin_custom,
        hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]}<extra></extra>",
        name="localities",
        showlegend=False,
    ))

    # ------------------------------------------------- 8. labels (decluttered)
    ordered = sorted(place_counts.items(), key=lambda kv: -kv[1])
    labelled: list[tuple[str, float, float]] = []
    for name, count in ordered:
        if count <= 0:
            continue
        if name == selected_locality:
            labelled.append((name, place_lon[name], place_lat[name]))
    for name, count in ordered:
        if len(labelled) > top_labels:
            break
        if count <= 0 or name == selected_locality:
            continue
        labelled.append((name, place_lon[name], place_lat[name]))

    if labelled:
        pts = []
        names = []
        for name, lon, lat in labelled:
            x, y = project(lon, lat)
            pts.append([x + 0.012, y + 0.010])
            names.append(name)
        nudged = _nudge(pts)
        # Shadow pass then bright pass: readable text over any background.
        fig.add_trace(go.Scatter(
            x=[p[0] + 0.005 for p in nudged],
            y=[p[1] + 0.005 for p in nudged],
            mode="text", text=names,
            textposition="middle center",
            textfont=dict(color="rgba(2,6,23,0.85)", size=11),
            hoverinfo="skip", showlegend=False,
        ))
        sel_idx = [i for i, (n, _lo, _la) in enumerate(labelled) if n == selected_locality]
        text_colours = [PIN_SELECT if i in sel_idx else LABEL_INK for i in range(len(names))]
        for i, colour in enumerate(text_colours):
            fig.add_trace(go.Scatter(
                x=[nudged[i][0]], y=[nudged[i][1]],
                mode="text", text=[names[i]],
                textposition="middle center",
                textfont=dict(color=colour, size=12 if i in sel_idx else 11),
                hoverinfo="skip", showlegend=False,
            ))

    # Taluka names.
    label_x, label_y, label_text = [], [], []
    for feat in taluka_feats:
        props = feat.get("properties", {})
        name = props.get("sdtname") or props.get("name") or ""
        if not name:
            continue
        rings = _rings_lonlat(feat)
        if not rings:
            continue
        lon, lat = _polygon_centroid(rings[0])
        x, y = project(lon, lat)
        label_x.append(x)
        label_y.append(y)
        label_text.append(name)
    if label_text:
        fig.add_trace(go.Scatter(
            x=label_x, y=label_y,
            mode="text", text=label_text,
            textposition="middle center",
            textfont=dict(color=LABEL_INK_DIM, size=9),
            hoverinfo="skip", showlegend=False,
        ))

    # ------------------------------------------------------ 9. pulse animation
    frames: list[go.Frame] = []
    sel_size = None
    sel_colour = PIN_SELECT
    if selected_locality and selected_locality in place_counts:
        sel_x, sel_y = project(place_lon[selected_locality], place_lat[selected_locality])
        sel_size = 11 + 22 * math.sqrt(
            place_counts[selected_locality] / (max_count or 1)
        ) * 1.12
        sel_colour = place_colour.get(selected_locality, PIN_SELECT)
        if show_animation:
            frames = _pulse_frames(sel_x, sel_y, sel_size, sel_colour)

    # --------------------------------------------------------- legend + layout
    for cat, colour in CATEGORY_COLOURS.items():
        fig.add_trace(go.Scatter(
            x=[None], y=[None],
            mode="markers",
            marker=dict(color=colour, size=9, line=dict(color=PIN_RING, width=1)),
            name=cat.replace("_", " ").title(),
            showlegend=True,
            hoverinfo="skip",
        ))

    layout = dict(
        width=760,
        height=620,
        showlegend=True,
        legend=dict(
            title=dict(text="<b>CATEGORY</b>", font=dict(size=10, color=LABEL_INK)),
            bgcolor="rgba(7,26,61,0.62)",
            bordercolor="rgba(125,211,252,0.28)",
            borderwidth=1,
            font=dict(size=10, color=LABEL_INK),
            itemsizing="constant",
            orientation="h",
            yanchor="bottom", y=-0.02,
            xanchor="left", x=0,
        ),
        margin=dict(l=0, r=0, t=6, b=26),
        plot_bgcolor=SEA_DEEP,
        paper_bgcolor=SEA_DEEP,
        font=dict(color=LABEL_INK),
        hoverlabel=dict(
            bgcolor="rgba(2,6,23,0.92)",
            bordercolor=COAST_GLOW,
            font=dict(color="#f8fafc", size=12),
        ),
        xaxis=dict(
            visible=False,
            range=[state_b["xmin"] - 0.06, state_b["xmax"] + 0.06],
            scaleratio=1,
            fixedrange=False,
        ),
        yaxis=dict(
            visible=False,
            range=[state_b["ymin"] - 0.06, state_b["ymax"] + 0.06],
            scaleanchor="x",
            fixedrange=False,
        ),
        transition=dict(duration=650, easing="cubic-in-out"),
        dragmode="pan",
        # uirevision keeps a manual pan/zoom alive across filter changes, but
        # it must change when the selection changes so the programmatic
        # zoom-to-locality is actually applied instead of being overridden.
        uirevision=f"tapal-{selected_locality or 'state'}",
    )

    if frames:
        layout["updatemenus"] = [
            {
                "type": "buttons",
                "direction": "left",
                "showactive": False,
                "x": 1.0,
                "y": 1.06,
                "xanchor": "right",
                "yanchor": "top",
                "buttons": [
                    {
                        "label": "❚❚ Pulse",
                        "method": "animate",
                        "args": [None, {
                            "mode": "immediate",
                            "frame": {"duration": PULSE_INTERVAL_MS, "redraw": False},
                            "transition": {"duration": 0, "easing": "linear"},
                            "fromcurrent": True,
                        }],
                    },
                    {
                        "label": "▶ Pulse",
                        "method": "animate",
                        "args": [None, {
                            "mode": "immediate",
                            "frame": {"duration": PULSE_INTERVAL_MS, "redraw": False},
                            "transition": {"duration": 0, "easing": "linear"},
                            "fromcurrent": True,
                        }],
                    },
                ],
            }
        ]
        layout["sliders"] = []

    fig.update_layout(**layout)
    if frames:
        fig.frames = frames
    return fig


def empty_figure() -> go.Figure:
    """Return a figure with just the Goa state outline, no pins."""
    return goa_map_figure({}, {}, {}, {}, {}, {}, {})
