#!/usr/bin/env python
"""Run the NYC taxi mobility processing and figure generation pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.clean import clean_taxi_trips
from src.config import (
    ANIMATIONS_DIR,
    DEFAULT_ZONE_GEOMETRY_PATH,
    DEFAULT_ZONE_LOOKUP_PATH,
    FIGURES_DIR,
    PROCESSED_DIR,
    TABLES_DIR,
    ensure_project_dirs,
)
from src.density import (
    build_pickup_density,
    complete_zone_time_grid,
    density_concentration_metrics,
    top_persistent_high_density_zones,
)
from src.features import (
    add_time_features,
    add_zone_attributes,
    assign_time_period,
    borough_temporal_demand,
    day_hour_heatmap,
    hourly_demand_counts,
    weekday_weekend_profile,
)
from src.flow import (
    aggregate_zone_vectors,
    build_od_flows,
    build_od_matrix,
    compute_network_metrics,
    detect_flow_communities,
    top_flow_corridors,
)
from src.io_utils import (
    download_default_zone_assets,
    list_raw_parquet_files,
    load_raw_trips,
    load_zone_lookup,
    prepare_zone_geodata,
    save_table,
)
from src.physics import build_continuity_table, citywide_unsteadiness, summarize_zone_roles
from src.viz import (
    plot_adjacency_heatmap,
    plot_borough_time_series,
    plot_day_hour_heatmap,
    plot_density_animation,
    plot_hourly_demand,
    plot_net_flow_comparison,
    plot_source_sink_map,
    plot_summary_dashboard,
    plot_top_flow_corridors,
    plot_vector_field,
    plot_weekday_weekend_comparison,
    plot_zone_choropleth,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs",
        nargs="*",
        default=None,
        help="Explicit parquet paths. If omitted, all matching files in data/raw are used.",
    )
    parser.add_argument(
        "--raw-glob",
        default="yellow_tripdata_*.parquet",
        help="Glob used when --inputs is omitted.",
    )
    parser.add_argument("--freq", default="1H", help="Primary time bin for density and flow analysis.")
    parser.add_argument("--max-files", type=int, default=None, help="Limit the number of raw parquet files loaded.")
    parser.add_argument(
        "--download-zones",
        action="store_true",
        help="Download official TLC zone assets if they are missing.",
    )
    parser.add_argument("--skip-figures", action="store_true", help="Skip figure and animation generation.")
    return parser


def _resolve_input_paths(args: argparse.Namespace) -> list[Path]:
    if args.inputs:
        paths = [Path(path) for path in args.inputs]
    else:
        paths = list_raw_parquet_files(args.raw_glob)

    if args.max_files is not None:
        paths = paths[: args.max_files]

    if not paths:
        raise FileNotFoundError("No parquet inputs were found. Add files to data/raw or pass --inputs.")

    return paths


def _load_zone_assets(download_if_missing: bool):
    lookup_exists = DEFAULT_ZONE_LOOKUP_PATH.exists()
    geometry_exists = DEFAULT_ZONE_GEOMETRY_PATH.exists()

    if download_if_missing and (not lookup_exists or not geometry_exists):
        download_default_zone_assets(overwrite=False)

    zone_lookup = None
    zone_geodata = None

    if DEFAULT_ZONE_LOOKUP_PATH.exists():
        zone_lookup = load_zone_lookup(DEFAULT_ZONE_LOOKUP_PATH)

    if DEFAULT_ZONE_GEOMETRY_PATH.exists():
        zone_geodata = prepare_zone_geodata(DEFAULT_ZONE_LOOKUP_PATH, DEFAULT_ZONE_GEOMETRY_PATH)

    return zone_lookup, zone_geodata


def _mean_vectors_for_hours(vectors: pd.DataFrame, start_hour: int, end_hour: int) -> pd.DataFrame:
    subset = vectors.loc[vectors["time_bin"].dt.hour.between(start_hour, end_hour)].copy()
    grouped = (
        subset.groupby("location_id", as_index=False)
        .agg(
            mean_dx=("mean_dx", "mean"),
            mean_dy=("mean_dy", "mean"),
            trip_count=("trip_count", "sum"),
            origin_centroid_x=("origin_centroid_x", "first"),
            origin_centroid_y=("origin_centroid_y", "first"),
            origin_centroid_lon=("origin_centroid_lon", "first"),
            origin_centroid_lat=("origin_centroid_lat", "first"),
        )
        .sort_values("trip_count", ascending=False)
    )
    grouped["vector_magnitude"] = np.hypot(grouped["mean_dx"], grouped["mean_dy"])
    return grouped


def _period_net_flow(continuity: pd.DataFrame) -> pd.DataFrame:
    frame = continuity.copy()
    frame["hour"] = pd.to_datetime(frame["time_bin"]).dt.hour
    frame["period"] = np.select(
        [frame["hour"].between(7, 10), frame["hour"].between(16, 19)],
        ["morning", "evening"],
        default=None,
    )
    period_flow = (
        frame.dropna(subset=["period"])
        .groupby(["period", "location_id"], as_index=False)["net_flow"]
        .mean()
        .sort_values(["period", "location_id"])
    )
    return period_flow


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    ensure_project_dirs()

    input_paths = _resolve_input_paths(args)
    print("Loading raw TLC parquet files...")
    raw_trips = load_raw_trips(input_paths)

    print("Cleaning trips...")
    cleaned_trips, cleaning_report = clean_taxi_trips(raw_trips)
    featured_trips = assign_time_period(add_time_features(cleaned_trips))

    zone_lookup, zone_geodata = _load_zone_assets(download_if_missing=args.download_zones)
    if zone_geodata is not None:
        print("Enriching trips with zone geometry metadata...")
        featured_trips = add_zone_attributes(featured_trips, zone_geodata)
    elif zone_lookup is not None:
        print("Geometry missing; enriching trips with zone lookup metadata only...")
        featured_trips = add_zone_attributes(featured_trips, zone_lookup)
    else:
        print("Zone assets are missing. Geospatial figures will be skipped.")

    print("Building analysis tables...")
    hourly_counts = hourly_demand_counts(featured_trips, freq=args.freq)
    heatmap = day_hour_heatmap(featured_trips)
    weekday_weekend = weekday_weekend_profile(featured_trips)
    pickup_density = build_pickup_density(featured_trips, freq=args.freq)
    density_metrics = density_concentration_metrics(pickup_density)
    persistent_zones = top_persistent_high_density_zones(pickup_density)
    flows = build_od_flows(featured_trips, freq=args.freq)
    corridors = top_flow_corridors(flows, top_k=30)
    continuity = build_continuity_table(featured_trips, freq=args.freq)
    zone_roles = summarize_zone_roles(continuity)
    unsteadiness = citywide_unsteadiness(continuity)
    network_metrics = compute_network_metrics(flows)
    communities = detect_flow_communities(flows)

    borough_counts = None
    if "pickup_borough" in featured_trips.columns:
        borough_counts = borough_temporal_demand(featured_trips, freq=args.freq)

    vectors = None
    if {"pickup_centroid_x", "pickup_centroid_y", "dropoff_centroid_x", "dropoff_centroid_y"}.issubset(featured_trips.columns):
        vectors = aggregate_zone_vectors(featured_trips, freq=args.freq)

    print("Saving processed tables...")
    save_table(featured_trips, PROCESSED_DIR / "trips_enriched.parquet")
    save_table(cleaning_report, TABLES_DIR / "cleaning_report.csv")
    save_table(hourly_counts, TABLES_DIR / "hourly_demand.csv")
    save_table(heatmap.reset_index(), TABLES_DIR / "day_hour_heatmap.csv")
    save_table(weekday_weekend, TABLES_DIR / "weekday_weekend_profile.csv")
    save_table(pickup_density, PROCESSED_DIR / f"pickup_density_{args.freq}.parquet")
    save_table(density_metrics, TABLES_DIR / "density_concentration_metrics.csv")
    save_table(persistent_zones, TABLES_DIR / "top_persistent_density_zones.csv")
    save_table(flows, PROCESSED_DIR / f"od_flows_{args.freq}.parquet")
    save_table(corridors, TABLES_DIR / "top_flow_corridors.csv")
    save_table(continuity, PROCESSED_DIR / f"continuity_{args.freq}.parquet")
    save_table(zone_roles, TABLES_DIR / "zone_source_sink_scores.csv")
    save_table(unsteadiness, TABLES_DIR / "citywide_unsteadiness.csv")
    save_table(network_metrics, TABLES_DIR / "network_metrics.csv")
    save_table(communities, TABLES_DIR / "network_communities.csv")
    if borough_counts is not None:
        save_table(borough_counts, TABLES_DIR / "borough_hourly_demand.csv")
    if vectors is not None:
        save_table(vectors, PROCESSED_DIR / f"zone_vectors_{args.freq}.parquet")

    if args.skip_figures or zone_geodata is None:
        print("Skipping figure generation.")
        return

    print("Rendering portfolio figures...")
    overall_density = (
        pickup_density.groupby("location_id", as_index=False)["pickup_count"]
        .sum()
        .sort_values("pickup_count", ascending=False)
    )
    density_gdf = zone_geodata.merge(overall_density, on="location_id", how="left").fillna({"pickup_count": 0})
    source_sink_gdf = zone_geodata.merge(
        zone_roles[["location_id", "source_sink_score"]],
        on="location_id",
        how="left",
    )

    plot_hourly_demand(
        hourly_counts,
        title="NYC Yellow Taxi Demand Over Time",
        output_path=FIGURES_DIR / "hourly_demand_timeseries.png",
    )
    plot_day_hour_heatmap(
        heatmap,
        title="Demand by Day of Week and Hour",
        output_path=FIGURES_DIR / "day_hour_demand_heatmap.png",
    )
    plot_weekday_weekend_comparison(
        weekday_weekend,
        title="Weekday vs Weekend Demand Profile",
        output_path=FIGURES_DIR / "weekday_weekend_comparison.png",
    )
    if borough_counts is not None:
        plot_borough_time_series(
            borough_counts,
            title="Borough-Level Pickup Demand",
            output_path=FIGURES_DIR / "borough_demand_timeseries.png",
        )

    plot_zone_choropleth(
        density_gdf,
        value_col="pickup_count",
        title="Pickup Density by Taxi Zone",
        output_path=FIGURES_DIR / "pickup_density_map.png",
    )
    plot_top_flow_corridors(
        zone_geodata,
        corridors,
        title="Top Mobility Corridors",
        output_path=FIGURES_DIR / "top_flow_corridors_map.png",
    )
    plot_source_sink_map(
        zone_geodata,
        zone_roles,
        title="Zone Source / Sink Score",
        output_path=FIGURES_DIR / "source_sink_score_map.png",
    )

    period_net_flow = _period_net_flow(continuity)
    plot_net_flow_comparison(
        zone_geodata,
        period_net_flow,
        title="Morning vs Evening Net Flow",
        output_path=FIGURES_DIR / "morning_evening_net_flow.png",
    )

    adjacency_matrix = build_od_matrix(flows)
    plot_adjacency_heatmap(
        adjacency_matrix,
        title="Flow Network Adjacency Heatmap",
        output_path=FIGURES_DIR / "flow_network_adjacency_heatmap.png",
    )

    if vectors is not None and not vectors.empty:
        morning_vectors = _mean_vectors_for_hours(vectors, 7, 10)
        plot_vector_field(
            zone_geodata,
            morning_vectors,
            title="Average Displacement Vector Field (Morning)",
            output_path=FIGURES_DIR / "average_displacement_vector_field.png",
        )

    plot_summary_dashboard(
        hourly_counts=hourly_counts,
        heatmap=heatmap,
        density_gdf=density_gdf,
        source_sink_gdf=source_sink_gdf,
        output_path=FIGURES_DIR / "summary_dashboard.png",
    )

    first_date = pd.to_datetime(featured_trips["pickup_date"]).min()
    one_day_trips = featured_trips.loc[featured_trips["pickup_date"] == first_date].copy()
    if not one_day_trips.empty:
        one_day_density = build_pickup_density(one_day_trips, freq=args.freq)
        one_day_density = complete_zone_time_grid(
            one_day_density,
            value_col="pickup_count",
            location_ids=pd.Index(zone_geodata["location_id"].unique()),
        )
        one_day_gdf = zone_geodata.merge(one_day_density, on="location_id", how="right")
        plot_density_animation(
            one_day_gdf,
            value_col="pickup_count",
            time_col="time_bin",
            title=f"Animated Pickup Density on {first_date.date()}",
            output_path=ANIMATIONS_DIR / "pickup_density_one_day.html",
        )

    print("Pipeline complete.")


if __name__ == "__main__":
    main()
