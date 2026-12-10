"""Plotly map view: drawn Goa outline + locality pins."""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go

from tapal.config import CATEGORY_COLOURS, SEA_COLOUR
from tapal.geo import bounds, load_geojson, polygons


def goa_map_figure(place_counts: dict[str, int],
                   place_colour: dict[str, str],
                   place_hover: dict[str, str],
                   place_lat: dict[str, float],
                   place_lon: dict[str, float]) -> go.Figure:
    """Build the Goa map figure: filled polygons + one pin trace per locality."""
    geojson = load_geojson()
    b = bounds(geojson)

    fig = go.Figure()

    # Land polygons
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

    # Pins: one trace per locality so clicks are distinguishable
    for name in place_counts:
        count = place_counts[name]
        if count <= 0:
            continue
        fig.add_trace(go.Scatter(
            x=[place_lon[name] * __import__("math").cos(__import__("math").radians(15.35))],
            y=[place_lat[name]],
            mode="markers",
            marker=dict(
                size=max(14, min(40, 8 * count ** 0.5)),
                color=place_colour.get(name, "#000000"),
                line=dict(color="white", width=1.5),
                symbol="circle",
            ),
            name=name,
            hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]}<extra></extra>",
            customdata=[[name, place_hover.get(name, "")]],
        ))

    fig.update_layout(
        width=700,
        height=560,
        showlegend=False,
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
