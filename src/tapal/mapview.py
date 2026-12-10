"""Plotly map view: real Goa boundary (state, districts, talukas) + locality pins."""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go

from tapal.config import CATEGORY_COLOURS, SEA_COLOUR
from tapal.geo import load_districts, load_state, load_talukas, projected_rings, project


def _polygon_centroid(ring: list[tuple[float, float]]) -> tuple[float, float]:
    """Simple centroid of a closed ring (lon, lat)."""
    pts = ring[:-1] if ring and ring[0] == ring[-1] else ring
    if not pts:
        return 0.0, 0.0
    lx = sum(p[0] for p in pts) / len(pts)
    ly = sum(p[1] for p in pts) / len(pts)
    return lx, ly


def goa_map_figure(
    taluka_counts: dict[str, int],
    taluka_colour: dict[str, str],
    place_counts: dict[str, int],
    place_colour: dict[str, str],
    place_hover: dict[str, str],
    place_lat: dict[str, float],
    place_lon: dict[str, float],
    highlighted_taluka: str | None = None,
) -> go.Figure:
    """Build the Goa map figure.

    Layers (bottom to top):
      1. State polygon filled #f5f1e6, 1.5 px border.
      2. Taluka polygons, thin grey borders (#aaa, 0.8 px), hover = taluka + article count.
         When a taluka filter is active, that taluka is filled light yellow.
      3. District border (North/South), thicker dark line.
      4. Taluka name labels at polygon centroids (computed from the polygon).
      5. Locality pins on top, sized by article count, coloured by category.
    """
    state_feats = load_state()
    district_feats = load_districts()
    taluka_feats = load_talukas()

    # Projected bounds of the state for axis ranges.
    state_pr = projected_rings(state_feats)
    all_x = [v for xs, _ in state_pr for v in xs]
    all_y = [v for _, ys in state_pr for v in ys]
    state_b = {"xmin": min(all_x), "xmax": max(all_x), "ymin": min(all_y), "ymax": max(all_y)}

    fig = go.Figure()

    # 1. State polygon.
    for xs, ys in projected_rings(state_feats):
        fig.add_trace(go.Scatter(
            x=xs, y=ys,
            mode="lines",
            fill="toself",
            fillcolor="#f5f1e6",
            line=dict(color="#888888", width=1.5),
            hoverinfo="skip",
            showlegend=False,
        ))

    # 2. Taluka polygons.
    taluka_traces: list[go.Scatter] = []
    for feat in taluka_feats:
        props = feat.get("properties", {})
        name = props.get("sdtname") or props.get("name") or ""
        if not name:
            continue
        count = taluka_counts.get(name, 0)
        fill = "#fff9c4" if highlighted_taluka == name else None
        for xs, ys in projected_rings([feat], tol=0.0005):
            tr = go.Scatter(
                x=xs, y=ys,
                mode="lines",
                fill="toself",
                fillcolor=fill,
                line=dict(color="#aaaaaa", width=0.8),
                hovertemplate=f"<b>{name}</b><br>Articles: {count}<extra></extra>",
                showlegend=False,
            )
            taluka_traces.append(tr)
    for tr in taluka_traces:
        fig.add_trace(tr)

    # 3. District borders (thicker dark line), drawn after talukas so they sit on top.
    for xs, ys in projected_rings(district_feats):
        fig.add_trace(go.Scatter(
            x=xs, y=ys,
            mode="lines",
            line=dict(color="#444444", width=2.0),
            hoverinfo="skip",
            showlegend=False,
        ))

    # 4. Taluka name labels at polygon centroids (computed, not hardcoded).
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
            mode="text",
            text=label_text,
            textposition="middle center",
            textfont=dict(color="#6b7280", size=8),
            hoverinfo="skip",
            showlegend=False,
        ))

    # 5. Legend entries: one invisible marker per category.
    for cat, colour in CATEGORY_COLOURS.items():
        fig.add_trace(go.Scatter(
            x=[None], y=[None],
            mode="markers",
            marker=dict(color=colour, size=10),
            name=cat.replace("_", " ").title(),
            showlegend=True,
            hoverinfo="skip",
        ))

    # 6. Locality pins on top.
    for name in place_counts:
        count = place_counts[name]
        if count <= 0:
            continue
        x, y = project(place_lon[name], place_lat[name])
        fig.add_trace(go.Scatter(
            x=[x], y=[y],
            mode="markers",
            marker=dict(
                size=max(12, min(40, 9 * count ** 0.5)),
                color=place_colour.get(name, "#000000"),
                line=dict(color="white", width=1.5),
                symbol="circle",
            ),
            name=name,
            hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]}<extra></extra>",
            customdata=[[name, place_hover.get(name, "")]],
            showlegend=False,
        ))

    # Label text beside pins (count >= 1), white text + dark outline shadow.
    label_points: list[list[float]] = []
    label_names: list[str] = []
    for name in place_counts:
        if place_counts[name] < 1:
            continue
        x, y = project(place_lon[name], place_lat[name])
        label_points.append([x + 0.012, y + 0.010])
        label_names.append(name)

    if label_points:
        nudged = _nudge(label_points)
        fig.add_trace(go.Scatter(
            x=[p[0] + 0.006 for p in nudged],
            y=[p[1] + 0.006 for p in nudged],
            mode="text",
            text=label_names,
            textposition="middle center",
            textfont=dict(color="rgba(0,0,0,0.55)", size=10),
            hoverinfo="skip",
            showlegend=False,
        ))
        fig.add_trace(go.Scatter(
            x=[p[0] for p in nudged],
            y=[p[1] for p in nudged],
            mode="text",
            text=label_names,
            textposition="middle center",
            textfont=dict(color="white", size=10),
            hoverinfo="skip",
            showlegend=False,
        ))

    fig.update_layout(
        width=720,
        height=580,
        showlegend=True,
        legend=dict(
            title="Category",
            bgcolor="rgba(255,255,255,0.7)",
            bordercolor="#888888",
            borderwidth=1,
            font=dict(size=10),
            itemsizing="constant",
        ),
        margin=dict(l=0, r=0, t=0, b=0),
        plot_bgcolor=SEA_COLOUR,
        paper_bgcolor=SEA_COLOUR,
        xaxis=dict(visible=False, range=[state_b["xmin"], state_b["xmax"]], scaleratio=1),
        yaxis=dict(visible=False, range=[state_b["ymin"], state_b["ymax"]], scaleanchor="x"),
    )
    return fig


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


def _rings_lonlat(feature: dict[str, Any]) -> list[list[tuple[float, float]]]:
    """Outer rings [(lon, lat), ...] from a single feature (Polygon/MultiPolygon)."""
    from tapal.geo import _rings_from_geometry

    return _rings_from_geometry(feature.get("geometry", {}))


def empty_figure() -> go.Figure:
    """Return a figure with just the Goa state outline, no pins."""
    return goa_map_figure({}, {}, {}, {}, {}, {}, {})
