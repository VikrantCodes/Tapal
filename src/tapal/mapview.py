"""The map: Goa in its geographic context, drawn from public boundary data.

No map tiles and no external map services.  Every polygon is drawn from the
GeoJSON in ``data/``.

Layers, bottom to top:
  1. **Sea** - the viewport as the Arabian Sea (and the water beyond Goa).
  2. **Neighbouring land** - Maharashtra to the north and Karnataka to the
     east and south, in muted tones so they read as context, not as data.
  3. **Goa landmass** - the state polygon stacked in offset slices so it
     reads as a raised plateau with a shadow.
  4. **Districts** - North Goa and South Goa, faintly tinted apart.
  5. **Talukas** - the twelve sub-districts, with their boundaries.
  6. **Coast** - the shoreline and a soft halo along the west.
  7. **Pins** - glow halos and solid cores, one per locality with stories.
  8. **Labels** - districts, talukas and key towns, thinned out so they do
     not crowd each other.

Everything is themed: the same :mod:`tapal.theme` tokens drive the CSS and
this figure, so the map and the page always agree.
"""

from __future__ import annotations

import math
import re
from typing import Any

import plotly.graph_objects as go

from tapal.config import CATEGORY_COLOURS
from tapal.geo import (
    load_context_states,
    load_districts,
    load_state,
    load_talukas,
    project,
    projected_rings,
)
from tapal.theme import Theme, get_theme

# Key towns that get their own label, so the map reads as a place map and
# not just a pin diagram.
KEY_TOWNS: dict[str, tuple[float, float]] = {
    "Panaji": (15.4909, 73.8278),
    "Vasco da Gama": (15.3959, 73.8158),
    "Margao": (15.2753, 73.9651),
    "Mapusa": (15.2167, 73.8333),
    "Ponda": (15.2619, 73.8652),
    "Bicholim": (15.3645, 73.8077),
    "Canacona": (15.0897, 74.0103),
    "Pernem": (15.5093, 73.8000),
    "Valpoi": (15.2289, 73.7451),
    "Quepem": (15.2219, 73.8319),
    "Sanguem": (15.2300, 74.0100),
    "Curchorem": (15.3147, 74.0139),
}

# The window the map frames: Goa plus the neighbouring land around it.
MAP_BOUNDS = {"lon_min": 73.35, "lon_max": 75.05, "lat_min": 14.35, "lat_max": 15.95}

EXTRUSION_SLICES = 9
EXTRUSION_DROP = 0.0075
PIN_GLOW = ((2.25, 0.05), (1.72, 0.09), (1.34, 0.16))
PULSE_FRAMES = 22
PULSE_INTERVAL_MS = 55


def _rgba(hex_colour: str, alpha: float) -> str:
    h = hex_colour.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


def _polygon_centroid(ring: list[tuple[float, float]]) -> tuple[float, float]:
    """Simple centroid of a closed ring (lon, lat)."""
    pts = ring[:-1] if ring and ring[0] == ring[-1] else ring
    if not pts:
        return 0.0, 0.0
    return (
        sum(p[0] for p in pts) / len(pts),
        sum(p[1] for p in pts) / len(pts),
    )


def _rings_lonlat(feature: dict[str, Any]) -> list[list[tuple[float, float]]]:
    """Outer rings [(lon, lat), ...] from a single feature."""
    from tapal.geo import _rings_from_geometry

    return _rings_from_geometry(feature.get("geometry", {}))


def _nudge(points: list[list[float]], min_dist: float = 0.028) -> list[list[float]]:
    """Nudge label points apart so overlapping labels separate."""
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


def _label_key(text: str) -> str:
    """Normalised label text, so the same place is never labelled twice."""
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


# A label is a box, not a point: its width depends on the text and its height
# on the font size.  Pin markers are circles.  Colliding the two shapes is
# what stops a caption from landing on a marker.
# Units per pixel at the default zoom (the map spans ~2.16 projected units
# over ~724 pixels).
UNITS_PER_PIXEL = 0.003
LABEL_CHAR_WIDTH = 5.6
LABEL_LINE_HEIGHT = 13.0


def _label_box(text: str, size: int) -> tuple[float, float]:
    """Half-width and half-height of a label, in projected units."""
    half_w = (len(text) * LABEL_CHAR_WIDTH / 2) * UNITS_PER_PIXEL
    half_h = (LABEL_LINE_HEIGHT / 2) * UNITS_PER_PIXEL * (size / 10.0)
    return half_w, half_h


def _box_hits_point(
    x: float, y: float, half_w: float, half_h: float, px: float, py: float
) -> bool:
    """True when a label box contains a point."""
    dx = px - x
    dy = py - y
    nearest_x = max(-half_w, min(half_w, dx))
    nearest_y = max(-half_h, min(half_h, dy))
    return (dx - nearest_x) ** 2 + (dy - nearest_y) ** 2 <= 1e-12


def _boxes_overlap(
    x1: float, y1: float, hw1: float, hh1: float,
    x2: float, y2: float, hw2: float, hh2: float,
) -> bool:
    """True when two label boxes overlap."""
    return abs(x1 - x2) < (hw1 + hw2) and abs(y1 - y2) < (hh1 + hh2)


def _place_labels(
    candidates: list[tuple[float, float, str, int]],
    min_dist: float = 0.075,
    occupied: list[tuple[float, float, float]] | None = None,
    pin_clearance: float = 0.030,
) -> list[tuple[float, float, str, int]]:
    """Place map labels without collisions.

    ``candidates`` are ``(x, y, text, priority)`` tuples, lower priority
    first.  A label is kept only when its text has not been used yet and its
    box does not overlap another label's box or a pin's marker.  A label
    blocked by a pin is nudged aside first, so no place disappears from the
    map.  The result is deterministic.
    """
    placed: list[tuple[float, float, str, int]] = []
    boxes: list[tuple[float, float, float, float]] = []
    used: set[str] = set()
    for x, y, text, priority in sorted(candidates, key=lambda c: (c[3], -len(c[2]))):
        key = _label_key(text)
        if not key or key in used:
            continue
        size = 12 if priority == 3 else (11 if priority <= 1 else 10)
        half_w, half_h = _label_box(text, size)

        def clashes(px: float, py: float) -> bool:
            if any(
                _boxes_overlap(px, py, half_w, half_h, bx, by, bhw, bhh)
                for bx, by, bhw, bhh in boxes
            ):
                return True
            for ox, oy, radius in occupied or []:
                if _box_hits_point(px, py, half_w, half_h, ox, oy):
                    return True
                if ((px - ox) ** 2 + (py - oy) ** 2) ** 0.5 < radius + pin_clearance:
                    return True
            return False

        if clashes(x, y):
            nudged = None
            # Search outwards for a clear spot rather than dropping the
            # label: a missing place is worse than a moved one.
            for radius in (0.024, 0.034, 0.046, 0.060, 0.076, 0.094, 0.114):
                for angle in range(0, 360, 30):
                    rad = math.radians(angle)
                    nx = x + radius * math.cos(rad)
                    ny = y + radius * math.sin(rad)
                    if not clashes(nx, ny):
                        nudged = (nx, ny)
                        break
                if nudged:
                    break
            if nudged is None:
                continue
            x, y = nudged

        placed.append((x, y, text, priority))
        boxes.append((x, y, half_w, half_h))
        used.add(key)
    return placed


def _spread_pins(
    points: list[tuple[float, float]], min_sep: float = 0.026, max_shift: float = 0.030
) -> list[tuple[float, float]]:
    """Push coincident pins apart ("spiderfy") so none hides another.

    Colva and Margao sit a few kilometres apart and their markers overlap at
    the default zoom.  Each close pair is separated symmetrically along the
    line between them, by at most ``max_shift``.
    """
    moved = [list(p) for p in points]
    for _ in range(3):
        changed = False
        for i in range(len(moved)):
            for j in range(i + 1, len(moved)):
                dx = moved[j][0] - moved[i][0]
                dy = moved[j][1] - moved[i][1]
                distance = math.hypot(dx, dy)
                if distance >= min_sep:
                    continue
                if distance < 1e-9:
                    # Exactly coincident: separate along a fixed direction.
                    dx, dy, distance = 0.01, 0.006, math.hypot(0.01, 0.006)
                shift = (min_sep - distance) / 2
                ux, uy = dx / distance, dy / distance
                shift = min(shift, max_shift)
                moved[i][0] -= ux * shift
                moved[i][1] -= uy * shift
                moved[j][0] += ux * shift
                moved[j][1] += uy * shift
                changed = True
        if not changed:
            break
    return [(p[0], p[1]) for p in moved]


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


def _pulse_frames(
    sel_x: float, sel_y: float, base_size: float, colour: str, theme: Theme
) -> list[go.Frame]:
    """Frames that breathe a ring around the selected pin."""
    frames: list[go.Frame] = []
    for i in range(PULSE_FRAMES):
        phase = i / PULSE_FRAMES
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
                            line=dict(color=_rgba(theme.pin_select, opacity * 0.9), width=2),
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
    place_details: dict[str, str] | None = None,
    dark_mode: bool = True,
    top_labels: int = 8,
    show_animation: bool = True,
) -> go.Figure:
    """Build the map figure.

    Args:
        taluka_counts: article count per taluka.
        taluka_colour: dominant category colour per taluka.
        place_counts: article count per locality.
        place_colour: dominant category colour per locality.
        place_hover: short hover line per locality.
        place_lat / place_lon: coordinates per locality.
        highlighted_taluka: taluka under an active filter.
        selected_locality: locality to highlight (glowing, pulsing).
        place_details: extra hover lines per locality (taluka, district).
        dark_mode: pick the dark or the light palette.
        top_labels: how many non-selected pins get a text label.
        show_animation: build the pulse animation frames.
    """
    theme = get_theme(dark_mode)
    state_feats = load_state()
    district_feats = load_districts()
    taluka_feats = load_talukas()
    context_feats = load_context_states()

    state_pr = projected_rings(state_feats)
    all_x = [v for xs, _ in state_pr for v in xs]
    all_y = [v for _, ys in state_pr for v in ys]
    state_b = {
        "xmin": min(all_x), "xmax": max(all_x),
        "ymin": min(all_y), "ymax": max(all_y),
    }

    # The viewport: Goa plus a margin of neighbouring land.
    cos_lat = math.cos(math.radians(theme and 15.35))
    view_x0 = MAP_BOUNDS["lon_min"] * cos_lat
    view_x1 = MAP_BOUNDS["lon_max"] * cos_lat
    view_y0 = MAP_BOUNDS["lat_min"]
    view_y1 = MAP_BOUNDS["lat_max"]

    fig = go.Figure()

    # ------------------------------------------------------------- 1. sea
    fig.add_trace(go.Scatter(
        x=[view_x0, view_x1, view_x1, view_x0, view_x0],
        y=[view_y0, view_y0, view_y1, view_y1, view_y0],
        mode="lines", fill="toself",
        fillcolor=theme.sea,
        line=dict(width=0),
        hoverinfo="skip", showlegend=False,
    ))

    # ---------------------------------------------- 2. neighbouring land
    # The shallow shelf is drawn first, as slightly enlarged copies of the
    # coastlines, so the water hugs the land instead of flooding the frame.
    shelf_sources = list(projected_rings(state_feats))
    for feature in context_feats:
        shelf_sources.extend(projected_rings([feature], tol=0.0004))
    for factor in (1.028, 1.058):
        for xs, ys in _scale_rings(shelf_sources, factor, state_b["xmin"] + (
            state_b["xmax"] - state_b["xmin"]
        ) / 2, state_b["ymin"] + (state_b["ymax"] - state_b["ymin"]) / 2):
            fig.add_trace(go.Scatter(
                x=xs, y=ys, mode="lines", fill="toself",
                fillcolor=theme.sea_shallow,
                line=dict(width=0),
                hoverinfo="skip", showlegend=False,
            ))

    for index, feature in enumerate(context_feats):
        props = feature.get("properties", {})
        name = props.get("name") or props.get("STNAME") or "neighbour"
        fill = theme.context[index % len(theme.context)]
        for xs, ys in projected_rings([feature], tol=0.0004):
            fig.add_trace(go.Scatter(
                x=xs, y=ys, mode="lines", fill="toself",
                fillcolor=fill,
                line=dict(color=theme.land_edge, width=1.1),
                hovertemplate=f"<b>{name}</b><br>Neighbouring state<extra></extra>",
                showlegend=False,
            ))

    # ------------------------------------------------- 3. Goa landmass
    state_rings = projected_rings(state_feats)
    for i in range(EXTRUSION_SLICES, 0, -1):
        t = i / EXTRUSION_SLICES
        colour = theme.land_edge if t > 0.72 else theme.land_top
        offset = -(EXTRUSION_DROP * (i - 1))
        for xs, ys in state_rings:
            fig.add_trace(go.Scatter(
                x=[x + 0.006 for x in xs],
                y=[y + offset for y in ys],
                mode="lines", fill="toself",
                fillcolor=colour,
                line=dict(color=theme.land_edge, width=0.6),
                hoverinfo="skip", showlegend=False,
            ))

    # --------------------------------------------------------- 4. districts
    district_names = []
    district_x, district_y, district_text = [], [], []
    for feature in district_feats:
        props = feature.get("properties", {})
        name = props.get("dtname") or props.get("name") or ""
        if not name:
            continue
        index = len(district_names)
        district_names.append(name)
        fill = theme.district[index % len(theme.district)]
        for xs, ys in projected_rings([feature], tol=0.0004):
            fig.add_trace(go.Scatter(
                x=xs, y=ys, mode="lines", fill="toself",
                fillcolor=fill,
                line=dict(color=theme.district_line, width=1.6),
                customdata=[[name, name]],
                hovertemplate=f"<b>{name} district</b><extra></extra>",
                showlegend=False,
            ))
        rings = _rings_lonlat(feature)
        if rings:
            lon, lat = _polygon_centroid(rings[0])
            district_x.append(lon * cos_lat)
            district_y.append(lat)
            district_text.append(name.upper())

    # ----------------------------------------------------------- 5. talukas
    taluka_x, taluka_y, taluka_text = [], [], []
    for feature in taluka_feats:
        props = feature.get("properties", {})
        name = props.get("sdtname") or props.get("name") or ""
        if not name:
            continue
        count = taluka_counts.get(name, 0)
        tint = taluka_colour.get(name)
        if highlighted_taluka == name:
            fill = _rgba(theme.pin_select, 0.22)
            line_colour = theme.pin_select
        elif count and tint:
            fill = _rgba(tint, 0.14)
            line_colour = theme.taluka_line
        else:
            fill = theme.taluka_fill
            line_colour = theme.taluka_line
        for xs, ys in projected_rings([feature], tol=0.0004):
            fig.add_trace(go.Scatter(
                x=xs, y=ys, mode="lines", fill="toself",
                fillcolor=fill,
                line=dict(color=line_colour, width=1.0),
                customdata=[[name, props.get("dtname") or "Goa"]],
                hovertemplate=(
                    f"<b>{name}</b><br>"
                    f"Taluka · {props.get('dtname') or 'Goa'}<br>"
                    f"Stories: {count}"
                    "<extra></extra>"
                ),
                showlegend=False,
            ))
        rings = _rings_lonlat(feature)
        if rings:
            lon, lat = _polygon_centroid(rings[0])
            taluka_x.append(lon * cos_lat)
            taluka_y.append(lat)
            taluka_text.append(name)

    # ------------------------------------------------------------- 6. coast
    for xs, ys in state_rings:
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="lines",
            line=dict(color=_rgba(theme.coast, 0.22), width=10),
            hoverinfo="skip", showlegend=False,
        ))
    for xs, ys in state_rings:
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="lines",
            line=dict(color=theme.coast, width=2.0),
            hoverinfo="skip", showlegend=False,
        ))

    # ------------------------------------------------------- 7. pins
    pin_x: list[float] = []
    pin_y: list[float] = []
    pin_colour: list[str] = []
    pin_size: list[float] = []
    pin_custom: list[list[Any]] = []
    max_count = max(place_counts.values()) if place_counts else 1

    raw_points: list[tuple[float, float]] = []
    for name, count in place_counts.items():
        if count <= 0:
            continue
        x, y = project(place_lon[name], place_lat[name])
        raw_points.append((x, y))
    # Neighbouring towns (Colva and Margao, Panaji and Taleigao) sit within
    # a few kilometres of each other and their markers overlap.  Spread them
    # apart so every pin stays visible and clickable.
    spread = _spread_pins(raw_points)

    for (name, count), (x, y) in zip(
        [(n, c) for n, c in place_counts.items() if c > 0], spread
    ):
        colour = place_colour.get(name, theme.muted)
        is_selected = name == selected_locality
        size = 11 + 22 * math.sqrt(count / max_count)
        if is_selected:
            size *= 1.12
        pin_x.append(x)
        pin_y.append(y)
        pin_colour.append(colour)
        pin_size.append(size)
        details = (place_details or {}).get(name, "")
        pin_custom.append([name, place_hover.get(name, ""), details])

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
            line=dict(color=theme.pin_ring, width=2.0),
            symbol="circle",
        ),
        customdata=pin_custom,
        hovertemplate=(
            "<b>%{customdata[0]}</b><br>"
            "%{customdata[2]}<br>"
            "%{customdata[1]}"
            "<extra></extra>"
        ),
        name="localities",
        showlegend=False,
    ))

    # --------------------------------------------------------- 8. labels
    # One label engine for every layer, so nothing is drawn twice and
    # nothing overlaps: districts, talukas, key towns and story localities
    # compete for the same space, in that order of importance.
    candidates: list[tuple[float, float, str, int]] = []
    for i, name in enumerate(district_text):
        candidates.append((district_x[i], district_y[i], name, 0))
    for i, name in enumerate(taluka_text):
        candidates.append((taluka_x[i], taluka_y[i], name, 1))
    for name, (lat, lon) in KEY_TOWNS.items():
        x, y = project(lon, lat)
        # Offset town labels a little: towns often have a pin, and a label
        # sitting exactly on its marker reads as a jumble.
        candidates.append((x + 0.013, y + 0.011, name, 2))

    ordered = sorted(place_counts.items(), key=lambda kv: -kv[1])
    story_names = {
        name for name, count in ordered if count > 0
    }
    for name in story_names:
        x, y = project(place_lon[name], place_lat[name])
        candidates.append((x + 0.010, y + 0.008, name, 3))

    # Pin positions are occupied: no label may land on a marker.  The
    # radius follows the marker size, so a busy pin reserves more room.
    occupied = [
        (x, y, size * UNITS_PER_PIXEL)
        for x, y, size in zip(pin_x, pin_y, pin_size)
    ]
    placed = _place_labels(candidates, occupied=occupied)
    # The selected place always gets its label, even if it is crowded.
    if selected_locality and selected_locality in story_names:
        key = _label_key(selected_locality)
        if not any(_label_key(t) == key for _x, _y, t, _p in placed):
            x, y = project(place_lon[selected_locality], place_lat[selected_locality])
            placed.append((x + 0.010, y + 0.008, selected_locality, 3))

    if placed:
        # A dark halo under each label keeps it readable over land and sea.
        fig.add_trace(go.Scatter(
            x=[x + 0.005 for x, _y, _t, _pr in placed],
            y=[y + 0.005 for x, _y, _t, _pr in placed],
            mode="text", text=[t for _x, _y, t, _pr in placed],
            textposition="middle center",
            textfont=dict(color=theme.label_halo, size=11),
            hoverinfo="skip", showlegend=False,
        ))
        # One trace per style class, rather than one per label.
        styles: dict[tuple[str, int], list[tuple[float, float, str]]] = {}
        for x, y, text, priority in placed:
            selected = text == selected_locality
            if selected:
                style = (theme.pin_select, 12)
            elif priority == 0:
                style = (theme.muted, 11)
            elif priority <= 1:
                style = (theme.label, 10)
            else:
                style = (theme.label_dim, 10)
            styles.setdefault(style, []).append((x, y, text))
        for (colour, size), items in styles.items():
            fig.add_trace(go.Scatter(
                x=[x for x, _y, _t in items],
                y=[y for _x, y, _t in items],
                mode="text", text=[t for _x, _y, t in items],
                textposition="middle center",
                textfont=dict(color=colour, size=size),
                hoverinfo="skip", showlegend=False,
            ))
    # The Arabian Sea, named.
    fig.add_trace(go.Scatter(
        x=[view_x0 + 0.04], y=[(view_y0 + view_y1) / 2],
        mode="text", text=["ARABIAN SEA"],
        textposition="middle center",
        textfont=dict(color=theme.label_dim, size=11),
        hoverinfo="skip", showlegend=False,
    ))

    # ------------------------------------------------------ 9. pulse
    frames: list[go.Frame] = []
    sel_size = None
    sel_colour = theme.pin_select
    if selected_locality and selected_locality in place_counts:
        sel_x, sel_y = project(
            place_lon[selected_locality], place_lat[selected_locality]
        )
        sel_size = 11 + 22 * math.sqrt(
            place_counts[selected_locality] / (max_count or 1)
        ) * 1.12
        sel_colour = place_colour.get(selected_locality, theme.pin_select)
        if show_animation:
            frames = _pulse_frames(sel_x, sel_y, sel_size, sel_colour, theme)

    layout = dict(
        width=880,
        height=660,
        showlegend=False,
        margin=dict(l=0, r=0, t=4, b=4),
        plot_bgcolor=theme.sea,
        paper_bgcolor=theme.sea,
        font=dict(color=theme.text),
        hoverlabel=dict(
            bgcolor=theme.surface,
            bordercolor=theme.border_strong,
            font=dict(color=theme.text, size=12),
        ),
        xaxis=dict(
            visible=False,
            range=[view_x0, view_x1],
            scaleratio=1,
            fixedrange=False,
        ),
        yaxis=dict(
            visible=False,
            range=[view_y0, view_y1],
            scaleanchor="x",
            fixedrange=False,
        ),
        transition=dict(duration=650, easing="cubic-in-out"),
        dragmode="pan",
        uirevision=f"tapal-{selected_locality or 'state'}-{theme.name}",
    )

    # The home range lets the client-side bridge reset the view without a
    # Streamlit rerun, and the pulse trace index lets it toggle the animation.
    layout["meta"] = {
        "home_range": {"x": [view_x0, view_x1], "y": [view_y0, view_y1]},
        "pulse_trace": len(fig.data),
        "pulse_interval_ms": PULSE_INTERVAL_MS,
    }

    fig.update_layout(**layout)
    if frames:
        fig.frames = frames
    return fig


def empty_figure(dark_mode: bool = True) -> go.Figure:
    """Return a figure with just the Goa state outline, no pins."""
    return goa_map_figure({}, {}, {}, {}, {}, {}, {}, dark_mode=dark_mode)
