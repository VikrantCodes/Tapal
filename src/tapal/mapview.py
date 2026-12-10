"""Plotly map view: drawn Goa outline + locality pins with labels, legend, taluka names."""

from __future__ import annotations

import math
from typing import Any

import plotly.graph_objects as go

from tapal.config import CATEGORY_COLOURS, SEA_COLOUR
from tapal.geo import bounds, load_geojson, polygons

_LAT0 = 15.35
_COS = math.cos(math.radians(_LAT0))

# Approximate taluka centroids (used only when taluka geometry is unavailable).
TALUKA_CENTROIDS: dict[str, tuple[float, float]] = {
    "Tiswadi": (15.495, 73.835),
    "Salcete": (15.280, 73.950),
    "Mormugao": (15.395, 73.810),
    "Bardez": (15.585, 73.825),
    "Ponda": (15.400, 74.010),
    "Bicholim": (15.585, 73.960),
    "Sattari": (15.530, 74.130),
    "Canacona": (15.020, 74.020),
    "Quepem": (15.210, 74.065),
    "Pernem": (15.720, 73.810),
    "Sanguem": (15.220, 74.250),
    "Dharbandora": (15.340, 74.280),
}


def _project(lon: float, lat: float) -> tuple[float, float]:
    return lon * _COS, lat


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


def goa_map_figure(place_counts: dict[str, int],
                   place_colour: dict[str, str],
                   place_hover: dict[str, str],
                   place_lat: dict[str, float],
                   place_lon: dict[str, float]) -> go.Figure:
    """Build the Goa map figure: filled polygons + pins + labels + legend + taluka names."""
    geojson = load_geojson()
    b = bounds(geojson)

    fig = go.Figure()

    # Land polygons (handles Polygon and MultiPolygon / all rings).
    for xs, ys in polygons(geojson):
        fig.add_trace(go.Scatter(
            x=xs, y=ys,
            mode="lines",
            fill="toself",
            fillcolor="#f5f1e6",
            line=dict(color="#888888", width=1.5),
            hoverinfo="skip",
            showlegend=False,
        ))

    # Legend entries: one invisible marker per category so a colour legend appears.
    for cat, colour in CATEGORY_COLOURS.items():
        fig.add_trace(go.Scatter(
            x=[None], y=[None],
            mode="markers",
            marker=dict(color=colour, size=10),
            name=cat.replace("_", " ").title(),
            showlegend=True,
            hoverinfo="skip",
        ))

    # Pins: one trace per locality (clickable), sized by article count.
    for name in place_counts:
        count = place_counts[name]
        if count <= 0:
            continue
        x, y = _project(place_lon[name], place_lat[name])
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

    # Label text beside pins (count >= 1), with white text + dark outline shadow.
    label_points: list[list[float]] = []
    label_names: list[str] = []
    for name in place_counts:
        if place_counts[name] < 1:
            continue
        x, y = _project(place_lon[name], place_lat[name])
        # offset label up-right of the pin
        label_points.append([x + 0.012, y + 0.010])
        label_names.append(name)

    if label_points:
        nudged = _nudge(label_points)
        # Shadow (outline) trace: dark, slightly offset.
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
        # Main label: white on top.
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

    # Taluka names in light grey at approximate centroids.
    taluka_x, taluka_y, taluka_text = [], [], []
    for taluka, (lat, lon) in TALUKA_CENTROIDS.items():
        x, y = _project(lon, lat)
        taluka_x.append(x)
        taluka_y.append(y)
        taluka_text.append(taluka)
    if taluka_text:
        fig.add_trace(go.Scatter(
            x=taluka_x, y=taluka_y,
            mode="text",
            text=taluka_text,
            textposition="bottom center",
            textfont=dict(color="#9aa5b1", size=8),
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
        xaxis=dict(visible=False, range=[b["xmin"], b["xmax"]], scaleratio=1),
        yaxis=dict(visible=False, range=[b["ymin"], b["ymax"]], scaleanchor="x"),
    )
    return fig


def empty_figure() -> go.Figure:
    """Return a figure with just the Goa outline, no pins."""
    return goa_map_figure({}, {}, {}, {}, {})
