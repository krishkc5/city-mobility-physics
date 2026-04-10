"""Publication-style visualizations for mobility, density, flow, and continuity."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence
from itertools import cycle

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
from matplotlib.colors import LogNorm, Normalize, TwoSlopeNorm
from shapely.geometry import LineString

from .config import DEFAULT_FIGURE_DPI, DEFAULT_PROJECTED_CRS, DAY_NAME_ORDER


def set_plot_style() -> None:
    """Apply a clean plotting theme shared across outputs."""

    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update(
        {
            "figure.dpi": DEFAULT_FIGURE_DPI,
            "axes.titlesize": 16,
            "axes.labelsize": 12,
            "axes.titleweight": "bold",
            "font.size": 11,
            "legend.frameon": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def save_figure(fig: plt.Figure, output_path: Path | str, dpi: int = DEFAULT_FIGURE_DPI) -> Path:
    """Save a Matplotlib figure with sensible defaults."""

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    return path


def _quantile_clip(
    values: pd.Series,
    lower_q: float = 0.02,
    upper_q: float = 0.98,
    symmetric: bool = False,
) -> tuple[float, float]:
    """Compute robust plot limits from quantiles."""

    clean = pd.Series(values).dropna()
    if clean.empty:
        return 0.0, 1.0

    if symmetric:
        bound = float(clean.abs().quantile(upper_q))
        bound = bound if np.isfinite(bound) and bound > 0 else float(clean.abs().max() or 1.0)
        return -bound, bound

    lower = float(clean.quantile(lower_q))
    upper = float(clean.quantile(upper_q))
    if not np.isfinite(lower):
        lower = float(clean.min())
    if not np.isfinite(upper) or upper <= lower:
        upper = float(clean.max() if clean.max() > lower else lower + 1.0)
    return lower, upper


def plot_hourly_demand(
    hourly_counts: pd.DataFrame,
    title: str,
    output_path: Path | None = None,
    rolling_window: int | None = None,
    ylabel: str = "Pickup count",
) -> plt.Figure:
    """Plot citywide demand over time, with optional smoothing for long spans."""

    set_plot_style()
    frame = hourly_counts.sort_values("time_bin").copy()
    fig, ax = plt.subplots(figsize=(12, 4.5))
    if rolling_window and len(frame) >= rolling_window:
        ax.plot(
            frame["time_bin"],
            frame["pickup_count"],
            linewidth=0.9,
            color="#99d1cb",
            alpha=0.55,
            label="Observed",
        )
        trend = frame["pickup_count"].rolling(rolling_window, min_periods=max(3, rolling_window // 4)).mean()
        ax.plot(frame["time_bin"], trend, linewidth=2.6, color="#0f766e", label=f"{rolling_window}-bin mean")
        ax.legend(loc="upper left")
    else:
        ax.plot(frame["time_bin"], frame["pickup_count"], linewidth=2.2, color="#0f766e")
    ax.set_title(title)
    ax.set_xlabel("Time")
    ax.set_ylabel(ylabel)
    fig.autofmt_xdate()

    if output_path:
        save_figure(fig, output_path)
    return fig


def plot_day_hour_heatmap(
    heatmap: pd.DataFrame,
    title: str,
    output_path: Path | None = None,
    cmap: str = "viridis",
) -> plt.Figure:
    """Plot the day-of-week by hour pickup demand heatmap."""

    set_plot_style()
    ordered = heatmap.reindex(DAY_NAME_ORDER)
    fig, ax = plt.subplots(figsize=(12, 4.8))
    image = ax.imshow(ordered.values, aspect="auto", cmap=cmap)
    ax.set_title(title)
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Day of week")
    ax.set_xticks(range(24))
    ax.set_yticks(range(len(ordered.index)))
    ax.set_yticklabels(ordered.index)
    colorbar = fig.colorbar(image, ax=ax, shrink=0.8)
    colorbar.set_label("Pickups")

    if output_path:
        save_figure(fig, output_path)
    return fig


def plot_weekday_weekend_comparison(
    profile: pd.DataFrame,
    title: str,
    output_path: Path | None = None,
) -> plt.Figure:
    """Compare weekday and weekend pickup profiles over the day."""

    set_plot_style()
    fig, ax = plt.subplots(figsize=(10, 4.5))

    for day_type, subset in profile.groupby("day_type"):
        ax.plot(subset["pickup_hour"], subset["pickup_count"], marker="o", linewidth=2.0, label=day_type.title())

    ax.set_title(title)
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Pickup count")
    ax.set_xticks(range(24))
    ax.legend()

    if output_path:
        save_figure(fig, output_path)
    return fig


def plot_borough_time_series(
    borough_counts: pd.DataFrame,
    title: str,
    output_path: Path | None = None,
    rolling_window: int | None = None,
) -> plt.Figure:
    """Plot borough-level demand trajectories over time."""

    set_plot_style()
    frame = borough_counts.copy()
    frame = frame.loc[~frame["pickup_borough"].fillna("").isin(["EWR", "Unknown", "N/A"])]
    borough_order = (
        frame.groupby("pickup_borough", dropna=False)["pickup_count"].sum().sort_values(ascending=False).index.tolist()
    )

    ncols = 2
    nrows = int(np.ceil(len(borough_order) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 3.8 * nrows), sharex=True)
    axes_array = np.atleast_1d(axes).ravel()
    palette = ["#b42318", "#0f766e", "#2563eb", "#7c3aed", "#f59e0b", "#64748b"]

    for ax, borough, color in zip(axes_array, borough_order, cycle(palette)):
        subset = frame.loc[frame["pickup_borough"] == borough].sort_values("time_bin")
        if rolling_window and len(subset) >= rolling_window:
            trend = subset["pickup_count"].rolling(rolling_window, min_periods=max(3, rolling_window // 4)).mean()
            ax.plot(subset["time_bin"], subset["pickup_count"], linewidth=0.8, color="#cbd5e1", alpha=0.35)
            ax.plot(subset["time_bin"], trend, linewidth=2.4, color=color)
        else:
            ax.plot(subset["time_bin"], subset["pickup_count"], linewidth=2.2, color=color)
        ax.set_title(str(borough), loc="left")
        ax.set_ylabel("Pickups")
        ax.tick_params(axis="x", rotation=25)

    for ax in axes_array[len(borough_order) :]:
        ax.set_visible(False)

    fig.suptitle(title, fontsize=20, y=0.98)
    fig.tight_layout()

    if output_path:
        save_figure(fig, output_path)
    return fig


def plot_zone_choropleth(
    zones_gdf: gpd.GeoDataFrame,
    value_col: str,
    title: str,
    output_path: Path | None = None,
    cmap: str = "viridis",
    quantile_clip: tuple[float, float] | None = (0.02, 0.98),
    log_scale: bool = False,
    symmetric: bool = False,
) -> plt.Figure:
    """Plot a zone-level choropleth on taxi zone polygons."""

    set_plot_style()
    plot_frame = zones_gdf.copy()
    plot_col = f"{value_col}__plot"
    plot_values = plot_frame[value_col].astype(float)

    norm = None
    if quantile_clip is not None:
        lower, upper = _quantile_clip(plot_values, quantile_clip[0], quantile_clip[1], symmetric=symmetric)
        plot_values = plot_values.clip(lower=lower, upper=upper)

    if symmetric:
        max_abs = float(np.nanmax(np.abs(plot_values))) if plot_values.notna().any() else 1.0
        max_abs = max(max_abs, 1e-9)
        norm = TwoSlopeNorm(vmin=-max_abs, vcenter=0.0, vmax=max_abs)
    elif log_scale:
        positive_values = plot_values[plot_values > 0]
        if not positive_values.empty:
            vmin = float(positive_values.min())
            vmax = float(positive_values.max())
            plot_values = plot_values.where(plot_values > 0, vmin)
            norm = LogNorm(vmin=max(vmin, 1e-6), vmax=max(vmax, vmin * 1.01))

    plot_frame[plot_col] = plot_values
    fig, ax = plt.subplots(figsize=(10, 10))
    plot_frame.plot(
        column=plot_col,
        ax=ax,
        cmap=cmap,
        linewidth=0.3,
        edgecolor="white",
        legend=True,
        norm=norm,
        missing_kwds={"color": "#e5e7eb", "label": "No data"},
    )
    ax.set_title(title)
    ax.set_axis_off()

    if output_path:
        save_figure(fig, output_path)
    return fig


def plot_density_animation(
    zone_time_gdf: gpd.GeoDataFrame,
    value_col: str,
    time_col: str,
    title: str,
    output_path: Path | None = None,
    quantile_clip: tuple[float, float] | None = (0.0, 0.98),
):
    """Build an interactive animated choropleth over zone polygons."""

    data = zone_time_gdf.to_crs("EPSG:4326").copy()
    data["time_label"] = pd.to_datetime(data[time_col]).dt.strftime("%Y-%m-%d %H:%M")
    base_geo = data[["location_id", "geometry"]].drop_duplicates("location_id")
    geojson = json.loads(base_geo.to_json())
    range_color = None
    if quantile_clip is not None and data[value_col].notna().any():
        lower = float(data[value_col].quantile(quantile_clip[0]))
        upper = float(data[value_col].quantile(quantile_clip[1]))
        range_color = (lower, upper if upper > lower else lower + 1.0)

    fig = px.choropleth(
        data_frame=data,
        geojson=geojson,
        locations="location_id",
        featureidkey="properties.location_id",
        color=value_col,
        animation_frame="time_label",
        color_continuous_scale="Viridis",
        range_color=range_color,
        title=title,
    )
    fig.update_geos(fitbounds="locations", visible=False)
    fig.update_layout(margin={"l": 0, "r": 0, "t": 50, "b": 0})

    if output_path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(path, include_plotlyjs="cdn")
    return fig


def plot_top_flow_corridors(
    zones_gdf: gpd.GeoDataFrame,
    corridors: pd.DataFrame,
    title: str,
    output_path: Path | None = None,
) -> plt.Figure:
    """Plot the strongest OD corridors as weighted lines between zone centroids."""

    set_plot_style()
    lookup = zones_gdf[["location_id", "centroid_lon", "centroid_lat"]].drop_duplicates("location_id")
    edges = (
        corridors.merge(
            lookup.rename(columns={"location_id": "origin_id", "centroid_lon": "origin_lon", "centroid_lat": "origin_lat"}),
            on="origin_id",
            how="left",
        )
        .merge(
            lookup.rename(
                columns={"location_id": "destination_id", "centroid_lon": "destination_lon", "centroid_lat": "destination_lat"}
            ),
            on="destination_id",
            how="left",
        )
        .dropna(subset=["origin_lon", "origin_lat", "destination_lon", "destination_lat"])
        .copy()
    )
    edges["geometry"] = [
        LineString([(row.origin_lon, row.origin_lat), (row.destination_lon, row.destination_lat)])
        for row in edges.itertuples(index=False)
    ]
    edge_gdf = gpd.GeoDataFrame(edges, geometry="geometry", crs="EPSG:4326")
    if edge_gdf.empty:
        fig, ax = plt.subplots(figsize=(10, 10))
        zones_gdf.plot(ax=ax, color="#e5e7eb", edgecolor="white", linewidth=0.25)
        ax.set_title(title)
        ax.set_axis_off()
        if output_path:
            save_figure(fig, output_path)
        return fig

    sqrt_counts = np.sqrt(edge_gdf["trip_count"].to_numpy())
    if np.isclose(sqrt_counts.max(), sqrt_counts.min()):
        widths = np.full(len(edge_gdf), 2.5)
    else:
        widths = np.interp(sqrt_counts, (sqrt_counts.min(), sqrt_counts.max()), (1.5, 5.5))

    fig, ax = plt.subplots(figsize=(10, 10))
    zones_gdf.plot(ax=ax, color="#e5e7eb", edgecolor="white", linewidth=0.25)
    edge_gdf.plot(ax=ax, linewidth=widths, color="#dc2626", alpha=0.72)
    endpoint_points = pd.concat(
        [
            edge_gdf[["origin_lon", "origin_lat"]].rename(columns={"origin_lon": "lon", "origin_lat": "lat"}),
            edge_gdf[["destination_lon", "destination_lat"]].rename(
                columns={"destination_lon": "lon", "destination_lat": "lat"}
            ),
        ],
        ignore_index=True,
    )
    ax.scatter(endpoint_points["lon"], endpoint_points["lat"], s=18, color="#b91c1c", alpha=0.65, zorder=5)

    xmin, ymin, xmax, ymax = edge_gdf.total_bounds
    xpad = max((xmax - xmin) * 0.25, 0.03)
    ypad = max((ymax - ymin) * 0.25, 0.03)
    ax.set_xlim(xmin - xpad, xmax + xpad)
    ax.set_ylim(ymin - ypad, ymax + ypad)
    ax.set_title(title)
    ax.set_axis_off()

    if output_path:
        save_figure(fig, output_path)
    return fig


def plot_net_flow_comparison(
    zones_gdf: gpd.GeoDataFrame,
    net_flow_periods: pd.DataFrame,
    title: str,
    output_path: Path | None = None,
    cmap: str = "coolwarm",
) -> plt.Figure:
    """Compare zone net flow across two or more named periods."""

    set_plot_style()
    periods = list(net_flow_periods["period"].dropna().unique())
    fig, axes = plt.subplots(1, len(periods), figsize=(6 * len(periods), 8))
    if len(periods) == 1:
        axes = [axes]

    _, max_abs = _quantile_clip(net_flow_periods["net_flow"], 0.02, 0.98, symmetric=True)
    max_abs = abs(max_abs)
    norm = TwoSlopeNorm(vmin=-max_abs, vcenter=0.0, vmax=max_abs)

    for ax, period in zip(axes, periods):
        period_gdf = zones_gdf.merge(
            net_flow_periods.loc[net_flow_periods["period"] == period, ["location_id", "net_flow"]],
            on="location_id",
            how="left",
        )
        period_gdf.plot(
            column="net_flow",
            cmap=cmap,
            linewidth=0.25,
            edgecolor="white",
            ax=ax,
            legend=False,
            norm=norm,
        )
        ax.set_title(str(period).replace("_", " ").title())
        ax.set_axis_off()

    fig.suptitle(title, y=0.95)
    if output_path:
        save_figure(fig, output_path)
    return fig


def plot_vector_field(
    zones_gdf: gpd.GeoDataFrame,
    vectors: pd.DataFrame,
    title: str,
    output_path: Path | None = None,
    top_n: int | None = 120,
) -> plt.Figure:
    """Plot aggregated displacement vectors over the taxi zone map."""

    set_plot_style()
    projected_map = zones_gdf.to_crs(DEFAULT_PROJECTED_CRS)
    plot_vectors = vectors.sort_values("trip_count", ascending=False).copy()
    if top_n is not None:
        plot_vectors = plot_vectors.head(top_n)

    fig, ax = plt.subplots(figsize=(10, 10))
    projected_map.plot(ax=ax, color="#f3f4f6", edgecolor="white", linewidth=0.25)
    quiver = ax.quiver(
        plot_vectors["origin_centroid_x"],
        plot_vectors["origin_centroid_y"],
        plot_vectors["mean_dx"],
        plot_vectors["mean_dy"],
        plot_vectors["vector_magnitude"],
        cmap="plasma",
        angles="xy",
        scale_units="xy",
        scale=1.0,
        width=0.003,
        headwidth=4.5,
        headlength=6.0,
        headaxislength=5.0,
        alpha=0.9,
    )
    fig.colorbar(quiver, ax=ax, shrink=0.8, label="Vector magnitude")
    ax.set_title(title)
    ax.set_axis_off()

    if output_path:
        save_figure(fig, output_path)
    return fig


def plot_source_sink_map(
    zones_gdf: gpd.GeoDataFrame,
    source_sink_scores: pd.DataFrame,
    title: str,
    output_path: Path | None = None,
    score_col: str = "source_sink_score",
) -> plt.Figure:
    """Plot effective source and sink scores over zones."""

    merged = zones_gdf.merge(
        source_sink_scores[["location_id", score_col]],
        on="location_id",
        how="left",
    )
    return plot_zone_choropleth(
        merged,
        value_col=score_col,
        title=title,
        output_path=output_path,
        cmap="coolwarm",
        symmetric=True,
        quantile_clip=(0.02, 0.95),
    )


def plot_adjacency_heatmap(
    adjacency_matrix: pd.DataFrame,
    title: str,
    output_path: Path | None = None,
) -> plt.Figure:
    """Plot an OD adjacency matrix as a dense heatmap."""

    set_plot_style()
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    image = ax.imshow(adjacency_matrix.values, cmap="magma", aspect="auto")
    ax.set_title(title)
    ax.set_xlabel("Destination zone")
    ax.set_ylabel("Origin zone")
    fig.colorbar(image, ax=ax, shrink=0.8, label="Trips")

    if output_path:
        save_figure(fig, output_path)
    return fig


def plot_summary_dashboard(
    hourly_counts: pd.DataFrame,
    heatmap: pd.DataFrame,
    density_gdf: gpd.GeoDataFrame,
    source_sink_gdf: gpd.GeoDataFrame,
    output_path: Path | None = None,
    density_col: str = "pickup_count",
    source_sink_col: str = "source_sink_score",
    rolling_window: int | None = None,
) -> plt.Figure:
    """Create a compact multi-panel summary figure for the portfolio story."""

    set_plot_style()
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))

    ordered_counts = hourly_counts.sort_values("time_bin")
    if rolling_window and len(ordered_counts) >= rolling_window:
        axes[0, 0].plot(
            ordered_counts["time_bin"],
            ordered_counts["pickup_count"],
            color="#99d1cb",
            linewidth=0.8,
            alpha=0.55,
        )
        trend = ordered_counts["pickup_count"].rolling(
            rolling_window,
            min_periods=max(3, rolling_window // 4),
        ).mean()
        axes[0, 0].plot(ordered_counts["time_bin"], trend, color="#0f766e", linewidth=2.6)
    else:
        axes[0, 0].plot(ordered_counts["time_bin"], ordered_counts["pickup_count"], color="#0f766e", linewidth=2.1)
    axes[0, 0].set_title("Citywide Demand Over Time")
    axes[0, 0].set_ylabel("Pickups")
    axes[0, 0].tick_params(axis="x", rotation=30)

    heatmap_ordered = heatmap.reindex(DAY_NAME_ORDER)
    image = axes[0, 1].imshow(heatmap_ordered.values, aspect="auto", cmap="viridis")
    axes[0, 1].set_title("Day x Hour Demand")
    axes[0, 1].set_xticks(range(24))
    axes[0, 1].set_yticks(range(len(heatmap_ordered.index)))
    axes[0, 1].set_yticklabels(heatmap_ordered.index)
    fig.colorbar(image, ax=axes[0, 1], shrink=0.7)

    density_values = density_gdf[density_col].astype(float)
    density_upper = density_values.quantile(0.98)
    density_plot = density_gdf.assign(
        __density_plot=density_values.clip(upper=density_upper).where(density_values > 0, np.nan)
    )
    density_positive = density_plot["__density_plot"].dropna()
    density_norm = None
    if not density_positive.empty:
        density_norm = LogNorm(vmin=max(float(density_positive.min()), 1e-6), vmax=float(density_positive.max()))
    density_plot.plot(
        column="__density_plot",
        cmap="viridis",
        ax=axes[1, 0],
        linewidth=0.25,
        edgecolor="white",
        legend=False,
        norm=density_norm,
        missing_kwds={"color": "#e5e7eb"},
    )
    axes[1, 0].set_title("Pickup Density Field")
    axes[1, 0].set_axis_off()

    source_values = source_sink_gdf[source_sink_col].astype(float)
    _, source_max_abs = _quantile_clip(source_values, 0.02, 0.98, symmetric=True)
    source_norm = TwoSlopeNorm(vmin=-abs(source_max_abs), vcenter=0.0, vmax=abs(source_max_abs))
    source_sink_gdf.assign(
        __source_plot=source_values.clip(lower=-abs(source_max_abs), upper=abs(source_max_abs))
    ).plot(
        column="__source_plot",
        cmap="coolwarm",
        ax=axes[1, 1],
        linewidth=0.25,
        edgecolor="white",
        legend=False,
        norm=source_norm,
    )
    axes[1, 1].set_title("Source / Sink Behavior")
    axes[1, 1].set_axis_off()

    fig.suptitle("NYC Taxi Mobility as a Spatiotemporal Flow System", fontsize=18, y=0.98)
    fig.tight_layout()

    if output_path:
        save_figure(fig, output_path)
    return fig
