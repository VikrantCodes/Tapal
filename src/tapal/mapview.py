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
import hashlib
from typing import Any

import plotly.graph_objects as go

from tapal.config import category_colours
from tapal.geo import (
    load_context_states,
    load_districts,
    load_highways,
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
# The window is deliberately close to the shape of the state - Goa is taller
# than it is wide - so the landmass fills the pane instead of floating in a
# wide band of empty sea.
MAP_BOUNDS = {"lon_min": 73.50, "lon_max": 74.80, "lat_min": 14.70, "lat_max": 15.95}

EXTRUSION_SLICES = 9
EXTRUSION_DROP = 0.0075
PIN_GLOW = ((2.25, 0.05), (1.72, 0.09), (1.34, 0.16))
# The pulse is one breath of the ring, in milliseconds.
PULSE_CYCLE_MS = 1800


def _rgba(hex_colour: str, alpha: float) -> str:
    h = hex_colour.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


# Label levels of detail.  Each level is placed on its own and only the
# levels that fit the current zoom are shown, so a dense area is not crowded
# out at full zoom - its names appear when the user zooms in.
LOD_STATE = "state"        # always visible: the state itself
LOD_DISTRICT = "district"  # North Goa, South Goa
LOD_TALUKA = "taluka"      # the twelve sub-districts
LOD_DETAIL = "detail"      # towns and the localities that have stories

# Zoom bands, as a fraction of the full map width.  The client-side bridge
# reads these and shows the matching levels.
LOD_BANDS = {
    "taluka": 0.55,   # zoomed in to half the map: the talukas appear
    "detail": 0.24,   # closer still: towns and localities appear
}


def _interior_points(
    ring: list[tuple[float, float]], count: int = 4, pull: float = 0.55
) -> list[tuple[float, float]]:
    """Points inside a polygon, spread around its centroid.

    A label is placed at the first candidate that fits, so a taluka whose
    centroid is crowded - Tiswadi sits right beside Bardez and Panaji -
    can still be labelled from an interior point.
    """
    pts = ring[:-1] if ring and ring[0] == ring[-1] else ring
    if not pts:
        return []
    cx = sum(x for x, _ in pts) / len(pts)
    cy = sum(y for _, y in pts) / len(pts)
    out = [(cx, cy)]
    if len(pts) < count:
        return out
    step = max(1, len(pts) // count)
    for index in range(0, len(pts), step):
        if len(out) > count:
            break
        px, py = pts[index]
        out.append((cx + (px - cx) * pull, cy + (py - cy) * pull))
    return out


def _place_labels_by_level(
    levels: dict[str, list[tuple[float, float, str, int]]],
    occupied: list[tuple[float, float, float]],
) -> dict[str, list[tuple[float, float, str, int]]]:
    """Place each level of detail independently.

    Levels are placed separately so a town label is not forced to dodge a
    district label that is hidden at that zoom.  Within a level the usual
    collision rules apply: one label per place, no boxes overlapping, and
    nothing landing on a pin.

    Each level is placed at the scale it will be *read* at.  A label is a
    fixed number of pixels tall, so at 24% zoom it covers a quarter of the
    map units it covers at full zoom; the spacing is scaled to match.  That
    is what lets the dense North Goa talukas - Tiswadi, Bardez - find a
    spot instead of being crowded out.
    """
    scale = {
        LOD_STATE: 1.0,
        LOD_DISTRICT: 1.0,
        LOD_TALUKA: LOD_BANDS["taluka"],
        LOD_DETAIL: LOD_BANDS["detail"],
    }
    placed: dict[str, list[tuple[float, float, str, int]]] = {}
    for name, candidates in levels.items():
        factor = scale.get(name, 1.0)
        placed[name] = _place_labels(
            candidates,
            # The spacing, the pin clearance and the label box all scale
            # with the zoom the level is read at; the nudge distance stays
            # absolute, because a crowded label must be able to travel far
            # enough to escape.
            min_dist=0.075 * factor,
            pin_clearance=0.030 * factor,
            scale=factor,
            occupied=occupied,
        )
    return placed


def _polygon_centroid(ring: list[tuple[float, float]]) -> tuple[float, float]:
    """Simple centroid of a closed ring (lon, lat)."""
    pts = ring[:-1] if ring and ring[0] == ring[-1] else ring
    if not pts:
        return 0.0, 0.0
    return (
        sum(p[0] for p in pts) / len(pts),
        sum(p[1] for p in pts) / len(pts),
    )


def _rgb_triplet(colour: str) -> str:
    """"r,g,b" for a hex colour, so the client can fade it."""
    h = colour.lstrip("#")
    return f"{int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)}"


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
    nudge: float = 0.026,
    scale: float = 1.0,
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
        # A label is a fixed number of pixels tall, so at 24% zoom it covers
        # a quarter of the map units it covers at full zoom.
        half_w, half_h = _label_box(text, size)
        half_w *= scale
        half_h *= scale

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
            for radius in (
                nudge * 0.92, nudge * 1.31, nudge * 1.77, nudge * 2.31,
                nudge * 2.92, nudge * 3.62, nudge * 4.38,
            ):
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


def _esc_road(name: str) -> str:
    """A highway name, safe to put in a hover template."""
    import html as _html

    return _html.escape(str(name or ""))


def _context_label_point(
    rings: list[tuple[list[float], list[float]]],
    avoid_x: float,
    avoid_y: float,
) -> tuple[float | None, float | None]:
    """Where to name a neighbouring state.

    The point of its outline that is furthest from the centre of Goa: the
    label then sits well outside the state, where nothing else is drawn.
    """
    best = None
    best_distance = -1.0
    for xs, ys in rings:
        for x, y in zip(xs, ys):
            distance = math.hypot(x - avoid_x, y - avoid_y)
            if distance > best_distance:
                best_distance = distance
                best = (x, y)
    if best is None:
        return None, None
    # Pull it a little towards the polygon, so the name sits on the land
    # rather than exactly on its edge.
    x, y = best
    centre_x = sum(sum(xs) / len(xs) for xs, _ in rings) / max(1, len(rings))
    centre_y = sum(sum(ys) / len(ys) for _, ys in rings) / max(1, len(rings))
    return (
        x + (centre_x - x) * 0.12,
        y + (centre_y - y) * 0.12,
    )


def _pin_size(count: int, max_count: int, selected: bool = False) -> float:
    """The diameter of a pin, in pixels.

    A state-wide map carries a pin for every place with a story, so the
    markers are kept small: a big marker for a busy place would swallow
    its neighbours in the dense coastal clusters.  The count is in the
    hover card, not in the size.
    """
    size = 8 + 15 * math.sqrt(max(1, count) / max(1, max_count))
    if selected:
        size *= 1.12
    return size


def _spread_pins(
    points: list[tuple[float, float]],
    radii: list[float] | None = None,
    gap_px: float = 9.0,
    max_shift: float = 0.08,
) -> list[tuple[float, float]]:
    """Push coincident pins apart ("spiderfy") so none hides another.

    Colva and Margao sit a few kilometres apart and their markers overlap at
    the default zoom.  The separation is measured in *pixels*: two markers
    are pushed at least ``r1 + r2 + gap`` apart, so a large pin and a small
    pin do not land on one another either.  A fixed distance in map units
    left the big markers overlapping, because the pin size scales with the
    story count.
    """
    radii = list(radii) if radii else [8.0] * len(points)
    moved = [list(p) for p in points]
    for _ in range(12):
        changed = False
        for i in range(len(moved)):
            for j in range(i + 1, len(moved)):
                dx = moved[j][0] - moved[i][0]
                dy = moved[j][1] - moved[i][1]
                distance = math.hypot(dx, dy)
                need = (radii[i] + radii[j] + gap_px) * UNITS_PER_PIXEL
                if distance >= need:
                    continue
                if distance < 1e-9:
                    # Exactly coincident: separate along a fixed direction.
                    dx, dy, distance = 0.01, 0.006, math.hypot(0.01, 0.006)
                shift = (need - distance) / 2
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
    highway_feats = load_highways()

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

    # The centre of the state: the neighbouring states are named at the
    # point furthest from it, so their labels never sit on Goa.
    state_cx, state_cy = project(74.05, 15.40)

    for index, feature in enumerate(context_feats):
        props = feature.get("properties", {})
        name = props.get("name") or props.get("STNAME") or "neighbour"
        fill = theme.context[index % len(theme.context)]
        rings = projected_rings([feature], tol=0.0004)
        for xs, ys in rings:
            fig.add_trace(go.Scatter(
                x=xs, y=ys, mode="lines", fill="toself",
                fillcolor=fill,
                line=dict(color=theme.state_stroke, width=theme.state_stroke_width),
                hovertemplate=f"<b>{name}</b><br>Neighbouring state<extra></extra>",
                showlegend=False,
            ))
        # The neighbouring states were drawn but never named, so the land
        # around Goa read as anonymous.  The label goes on the point of the
        # neighbour that is furthest from Goa, so it never sits on top of
        # the state or on a district label.
        if rings:
            lx, ly = _context_label_point(rings, state_cx, state_cy)
            if lx is not None:
                fig.add_trace(go.Scatter(
                    x=[lx], y=[ly], mode="text",
                    text=[name.upper()],
                    textposition="middle center",
                    textfont=dict(color=theme.label_dim, size=11),
                    hoverinfo="skip", showlegend=False,
                    meta={"lod": LOD_STATE},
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
                # The slices are fill only: stroking each one piled nine
                # borders on top of each other and made the outline heavy.
                line=dict(width=0),
                hoverinfo="skip", showlegend=False,
            ))
    # One hairline outlines the landmass.
    for xs, ys in state_rings:
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="lines",
            line=dict(color=theme.state_stroke, width=theme.state_stroke_width),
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
                line=dict(color=theme.district_line, width=theme.district_width),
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
                line=dict(color=line_colour, width=theme.taluka_width),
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

    # ------------------------------------------------------- 5b. highways
    # The national highways through Goa.  They are context, not data: a
    # thin line, so they give the map its roads without competing with
    # the story pins.
    for feature in highway_feats:
        props = feature.get("properties", {})
        name = str(props.get("name") or "").strip()
        coords = (feature.get("geometry") or {}).get("coordinates") or []
        if not coords:
            continue
        xs = [float(point[0]) * cos_lat for point in coords]
        ys = [float(point[1]) for point in coords]
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="lines",
            line=dict(color=theme.road, width=theme.road_width),
            customdata=[[name]],
            hovertemplate=f"<b>{_esc_road(name)}</b><br>National highway<extra></extra>",
            showlegend=False,
        ))

    # ------------------------------------------------------------- 6. coast
    for xs, ys in state_rings:
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="lines",
            line=dict(color=_rgba(theme.coast, 0.14), width=9),
            hoverinfo="skip", showlegend=False,
        ))
    for xs, ys in state_rings:
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="lines",
            # A solid, full-contrast line read as a cut-out, so the
            # shoreline is a soft, half-transparent hairline.
            line=dict(color=_rgba(theme.coast, 0.55), width=theme.coast_width),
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
    locality_names = [n for n, c in place_counts.items() if c > 0]

    # The marker radius, in pixels, decides how far a pin has to be from its
    # neighbour: the size scales with the story count, so a busy pin needs
    # more room than a quiet one.
    radii: list[float] = []
    for name in locality_names:
        size = _pin_size(place_counts[name], max_count, selected_locality == name)
        radii.append(size / 2)

    # A deterministic jitter first, so two pins never start on the same
    # pixel; the spread then corrects whatever the jitter brought together.
    jittered: list[tuple[float, float]] = []
    for (x, y), name in zip(raw_points, locality_names):
        h = hashlib.sha1(name.encode()).digest()
        off = ((h[0] << 8 | h[1]) / 65536 - 0.5) * 0.012
        jittered.append((x + off, y + off))

    # Neighbouring towns (Colva and Margao, Panaji and Taleigao) sit within
    # a few kilometres of each other and their markers overlap.  Spread them
    # apart so every pin stays visible and clickable.
    spread = _spread_pins(jittered, radii)

    for (name, count), (x, y) in zip(
        [(n, c) for n, c in place_counts.items() if c > 0], spread
    ):
        colour = place_colour.get(name, theme.muted)
        is_selected = name == selected_locality
        size = _pin_size(count, max_count, is_selected)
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
    # Labels come in levels of detail.  Each level is placed on its own and
    # the bridge shows only the levels that fit the current zoom: districts
    # when the whole state is shown, the talukas as you zoom in, and towns
    # and localities when an area is focused.  A dense area is therefore
    # never crowded out - its names wait for the zoom.
    levels: dict[str, list[tuple[float, float, str, int]]] = {
        LOD_STATE: [], LOD_DISTRICT: [], LOD_TALUKA: [], LOD_DETAIL: [],
    }

    # The state itself.
    levels[LOD_STATE].append((state_cx, state_cy, "GOA", 0))

    for i, name in enumerate(district_text):
        levels[LOD_DISTRICT].append((district_x[i], district_y[i], name, 0))
    for i, name in enumerate(taluka_text):
        levels[LOD_TALUKA].append((taluka_x[i], taluka_y[i], name, 1))
        # Alternative interior positions, tried in turn if the centroid is
        # crowded.  A taluka is never dropped just because its centre is
        # next to a neighbour's.
        for feat in taluka_feats:
            props = feat.get("properties", {})
            if (props.get("sdtname") or props.get("name")) != name:
                continue
            rings = _rings_lonlat(feat)
            if not rings:
                break
            for lon, lat in _interior_points(rings[0])[1:]:
                x, y = project(lon, lat)
                levels[LOD_TALUKA].append((x, y, name, 1))
            break

    # A name belongs to the most general level that has it: Canacona is a
    # taluka, so it is not labelled again as a town.
    named_higher = {
        _label_key(name)
        for level in (LOD_STATE, LOD_DISTRICT, LOD_TALUKA)
        for _x, _y, name, _priority in levels[level]
    }

    for name, (lat, lon) in KEY_TOWNS.items():
        if _label_key(name) in named_higher:
            continue
        x, y = project(lon, lat)
        # Offset town labels a little: towns often have a pin, and a label
        # sitting exactly on its marker reads as a jumble.
        levels[LOD_DETAIL].append((x + 0.013, y + 0.011, name, 2))

    story_names = {
        name for name, count in place_counts.items() if count > 0
    }
    for name in story_names:
        if _label_key(name) in named_higher:
            continue
        x, y = project(place_lon[name], place_lat[name])
        levels[LOD_DETAIL].append((x + 0.010, y + 0.008, name, 3))

    # Pin positions are occupied: no label may land on a marker.  The
    # radius follows the marker size, so a busy pin reserves more room.
    occupied = [
        (x, y, size * UNITS_PER_PIXEL)
        for x, y, size in zip(pin_x, pin_y, pin_size)
    ]
    placed = _place_labels_by_level(levels, occupied)

    # The selected place always gets its label, even if it is crowded.
    if selected_locality and selected_locality in story_names:
        key = _label_key(selected_locality)
        if not any(
            _label_key(t) == key for _x, _y, t, _p in placed[LOD_DETAIL]
        ):
            x, y = project(place_lon[selected_locality], place_lat[selected_locality])
            placed[LOD_DETAIL].append(
                (x + 0.010, y + 0.008, selected_locality, 3)
            )

    # One trace per level per style, so the bridge can switch a whole
    # level on and off with the zoom.
    for level, items in placed.items():
        if not items:
            continue
        # The halo is a CSS stroke on the text, not a second copy of every
        # label: drawing it twice made the map read "GOA GOA".
        styles: dict[tuple[str, int], list[tuple[float, float, str]]] = {}
        for x, y, text, priority in items:
            selected = text == selected_locality
            if selected:
                style = (theme.pin_select, 12)
            elif priority == 0:
                style = (theme.muted, 11)
            elif priority == 1:
                style = (theme.label, 10)
            else:
                style = (theme.label_dim, 10)
            styles.setdefault(style, []).append((x, y, text))
        for (colour, size), group in styles.items():
            fig.add_trace(go.Scatter(
                x=[x for x, _y, _t in group],
                y=[y for _x, y, _t in group],
                mode="text", text=[t for _x, _y, t in group],
                textposition="middle center",
                textfont=dict(color=colour, size=size),
                hoverinfo="skip", showlegend=False,
                meta={"lod": level},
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
    sel_size = None
    sel_colour = theme.pin_select
    pulse_index = None
    pulse_info: dict[str, Any] = {}
    if selected_locality and selected_locality in place_counts:
        sel_x, sel_y = project(
            place_lon[selected_locality], place_lat[selected_locality]
        )
        sel_size = _pin_size(
            place_counts[selected_locality], max_count or 1, selected=True
        )
        sel_colour = place_colour.get(selected_locality, theme.pin_select)
        # A dedicated trace for the pulse.  The client breathes it by
        # restyling the marker, which is far more reliable than Plotly's
        # own animation and never makes Streamlit re-render the chart.
        fig.add_trace(go.Scatter(
            x=[sel_x], y=[sel_y],
            mode="markers",
            marker=dict(
                size=sel_size * 1.15,
                color=_rgba(sel_colour, 0),
                line=dict(color=_rgba(theme.pin_select, 0), width=1.6),
                symbol="circle",
            ),
            hoverinfo="skip",
            showlegend=False,
            visible=False,
        ))
        pulse_index = len(fig.data) - 1
        pulse_info = {
            "base_size": sel_size * 1.15,
            "rgb": _rgb_triplet(sel_colour),
            "line_rgb": _rgb_triplet(theme.pin_select),
            "cycle_ms": PULSE_CYCLE_MS,
        }

    layout = dict(
        autosize=True,
        margin=dict(l=0, r=0, t=0, b=0),
        showlegend=False,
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
        dragmode="pan",
        uirevision=f"tapal-{selected_locality or 'state'}-{theme.name}",
    )

    # The home range lets the client-side bridge reset the view without a
    # Streamlit rerun, and the pulse trace index lets it toggle the animation.
    layout["meta"] = {
        "home_range": {"x": [view_x0, view_x1], "y": [view_y0, view_y1]},
        "pulse_trace": pulse_index,
        "pulse": pulse_info,
        "full_span": view_x1 - view_x0,
        "lod_bands": LOD_BANDS,
        "lod_levels": [LOD_STATE, LOD_DISTRICT, LOD_TALUKA, LOD_DETAIL],
    }

    fig.update_layout(**layout)

    # Plotly names an unnamed trace "trace N", and that name can leak into
    # the canvas as a raw label.  Every trace here is anonymous, so the
    # names are blanked and the legend stays off.
    for trace in fig.data:
        if not trace.name:
            trace.name = ""
        trace.showlegend = False

    return fig


def empty_figure(dark_mode: bool = True) -> go.Figure:
    """Return a figure with just the Goa state outline, no pins."""
    return goa_map_figure({}, {}, {}, {}, {}, {}, {}, dark_mode=dark_mode)
