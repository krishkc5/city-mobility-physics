#!/usr/bin/env python
"""Run a scalable multi-year NYC yellow taxi mobility analysis."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.aggregate import (
    aggregate_flow_totals,
    aggregate_vector_periods,
    combine_grouped_frames,
    finalize_flow_totals,
    finalize_vector_periods,
)
from src.clean import clean_taxi_trips
from src.config import (
    ANIMATIONS_DIR,
    DAY_NAME_ORDER,
    DEFAULT_ZONE_GEOMETRY_PATH,
    DEFAULT_ZONE_LOOKUP_PATH,
    FIGURES_DIR,
    PROCESSED_DIR,
    TABLES_DIR,
    ensure_project_dirs,
)
from src.density import (
    build_dropoff_density,
    build_pickup_density,
    complete_zone_time_grid,
    density_concentration_metrics,
    top_persistent_high_density_zones,
)
from src.features import add_time_features, add_zone_attributes, assign_time_period
from src.flow import build_od_matrix, compute_network_metrics, detect_flow_communities, top_flow_corridors
from src.io_utils import (
    download_default_zone_assets,
    download_tlc_trip_months,
    list_raw_parquet_files,
    load_raw_trips,
    load_zone_lookup,
    prepare_zone_geodata,
    save_table,
)
from src.physics import build_continuity_from_densities, citywide_unsteadiness, summarize_zone_roles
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

REQUIRED_COLUMNS = [
    "pickup_datetime",
    "dropoff_datetime",
    "pu_location_id",
    "do_location_id",
    "trip_distance",
    "fare_amount",
    "passenger_count",
]

FILENAME_RE = re.compile(r"yellow_tripdata_(\d{4})-(\d{2})\.parquet$")
NON_CITY_BOROUGHS = {"Unknown", "N/A", "EWR"}
NON_CITY_ZONES = {"Unknown", "Outside of NYC", "N/A"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-year", type=int, default=2023, help="First calendar year to include.")
    parser.add_argument("--end-year", type=int, default=2025, help="Last calendar year to include.")
    parser.add_argument("--freq", default="1H", help="Time bin for density and continuity outputs.")
    parser.add_argument(
        "--download-data",
        action="store_true",
        help="Download all missing monthly yellow taxi parquet files for the requested year range.",
    )
    parser.add_argument(
        "--download-zones",
        action="store_true",
        help="Download official TLC zone lookup and geometry assets if missing.",
    )
    parser.add_argument(
        "--skip-figures",
        action="store_true",
        help="Skip figure and animation generation after the aggregate tables are written.",
    )
    parser.add_argument(
        "--focus-borough",
        default=None,
        help="Optional borough focus for a dedicated figure set, for example Manhattan.",
    )
    parser.add_argument(
        "--focus-rule",
        choices=["pickup", "either", "both"],
        default="both",
        help="How to apply --focus-borough. 'both' keeps only trips whose pickup and dropoff are in that borough.",
    )
    parser.add_argument(
        "--output-tag",
        default=None,
        help="Optional filename tag used to keep focused outputs separate from the default citywide outputs.",
    )
    return parser


def _match_scope(path: Path, start_year: int, end_year: int) -> bool:
    match = FILENAME_RE.match(path.name)
    if not match:
        return False
    year = int(match.group(1))
    return start_year <= year <= end_year


def _resolve_input_paths(start_year: int, end_year: int, download_data: bool) -> list[Path]:
    if download_data:
        for year in range(start_year, end_year + 1):
            download_tlc_trip_months(year, range(1, 13), overwrite=False)

    paths = [path for path in list_raw_parquet_files("yellow_tripdata_*.parquet") if _match_scope(path, start_year, end_year)]
    if not paths:
        raise FileNotFoundError("No monthly TLC parquet files were found for the requested year range.")
    return sorted(paths)


def _slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def _resolve_output_tag(args: argparse.Namespace) -> str | None:
    if args.output_tag:
        return _slugify(args.output_tag)
    if args.focus_borough:
        return f"{_slugify(args.focus_borough)}_{args.focus_rule}"
    return None


def _tagged_path(path: Path, tag: str | None) -> Path:
    if not tag:
        return path
    return path.with_name(f"{path.stem}_{tag}{path.suffix}")


def _expected_pickup_window(path: Path) -> tuple[pd.Timestamp, pd.Timestamp]:
    match = FILENAME_RE.match(path.name)
    if not match:
        raise ValueError(f"Could not parse a year-month scope from {path.name}.")

    year = int(match.group(1))
    month = int(match.group(2))
    start = pd.Timestamp(year=year, month=month, day=1)
    end = start + pd.offsets.MonthBegin(1)
    return start, end


def _enforce_month_scope(
    trips: pd.DataFrame,
    source_path: Path,
    cleaning_report: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    start, end = _expected_pickup_window(source_path)
    keep_mask = pd.to_datetime(trips["pickup_datetime"]).between(start, end, inclusive="left")
    filtered = trips.loc[keep_mask].copy()

    removed_rows = int((~keep_mask).sum())
    scope_row = pd.DataFrame(
        [
            {
                "rule": "drop_out_of_month_scope",
                "removed_rows": removed_rows,
                "removed_share": removed_rows / max(len(trips), 1),
                "remaining_rows": len(filtered),
            }
        ]
    )
    return filtered, pd.concat([cleaning_report, scope_row], ignore_index=True)


def _filter_trips_to_borough(trips: pd.DataFrame, borough: str, rule: str) -> pd.DataFrame:
    pickup_match = trips["pickup_borough"].fillna("").eq(borough)
    dropoff_match = trips["dropoff_borough"].fillna("").eq(borough)

    if rule == "pickup":
        mask = pickup_match
    elif rule == "either":
        mask = pickup_match | dropoff_match
    else:
        mask = pickup_match & dropoff_match

    return trips.loc[mask].copy()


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


def _summarize_cleaning_reports(cleaning_reports: list[pd.DataFrame]) -> pd.DataFrame:
    detailed = pd.concat(cleaning_reports, ignore_index=True) if cleaning_reports else pd.DataFrame()
    if detailed.empty:
        return detailed

    summary = detailed.groupby("rule", as_index=False)[["removed_rows", "remaining_rows"]].sum()
    input_rows = int(summary.loc[summary["rule"] == "input_rows", "remaining_rows"].sum())
    summary["removed_share"] = summary["removed_rows"] / input_rows if input_rows > 0 else 0.0
    return summary


def _period_net_flow(continuity: pd.DataFrame) -> pd.DataFrame:
    frame = continuity.copy()
    frame["hour"] = pd.to_datetime(frame["time_bin"]).dt.hour
    frame["period"] = np.select(
        [frame["hour"].between(7, 10), frame["hour"].between(16, 19)],
        ["morning", "evening"],
        default=None,
    )
    return (
        frame.dropna(subset=["period"])
        .groupby(["period", "location_id"], as_index=False)["net_flow"]
        .mean()
        .sort_values(["period", "location_id"])
    )


def _average_day_density(pickup_density: pd.DataFrame, location_ids: pd.Index) -> pd.DataFrame:
    avg_day = (
        pickup_density.assign(hour=pd.to_datetime(pickup_density["time_bin"]).dt.hour)
        .groupby(["hour", "location_id"], as_index=False)["pickup_count"]
        .mean()
    )
    avg_day["time_bin"] = pd.Timestamp("2025-01-01") + pd.to_timedelta(avg_day["hour"], unit="h")
    avg_day = avg_day.drop(columns=["hour"])
    return complete_zone_time_grid(avg_day, value_col="pickup_count", location_ids=location_ids)


def _daily_borough_counts(borough_counts: pd.DataFrame) -> pd.DataFrame:
    frame = borough_counts.copy()
    frame["time_bin"] = pd.to_datetime(frame["time_bin"]).dt.floor("D")
    return (
        frame.groupby(["time_bin", "pickup_borough"], as_index=False)["pickup_count"]
        .sum()
        .sort_values(["time_bin", "pickup_borough"])
    )


def _daily_counts(hourly_counts: pd.DataFrame) -> pd.DataFrame:
    frame = hourly_counts.copy()
    frame["time_bin"] = pd.to_datetime(frame["time_bin"]).dt.floor("D")
    return frame.groupby("time_bin", as_index=False)["pickup_count"].sum().sort_values("time_bin")


def _visual_zone_mask(zones: pd.DataFrame, exclude_airports: bool = False) -> pd.Series:
    borough = zones["borough"].fillna("")
    zone = zones["zone"].fillna("")
    mask = (~borough.isin(NON_CITY_BOROUGHS)) & (~zone.isin(NON_CITY_ZONES))
    if exclude_airports and "service_zone" in zones.columns:
        mask = mask & ~zones["service_zone"].fillna("").isin({"Airports", "EWR"})
    return mask


def _build_visual_corridors(flow_totals: pd.DataFrame, zones: pd.DataFrame) -> pd.DataFrame:
    zone_meta = zones[["location_id", "borough", "zone", "service_zone"]].copy()
    zone_meta["is_visual_zone"] = _visual_zone_mask(zone_meta)
    zone_meta["is_airport_zone"] = zone_meta["service_zone"].fillna("").isin({"Airports", "EWR"})

    corridors = (
        flow_totals.merge(
            zone_meta.rename(
                columns={
                    "location_id": "origin_id",
                    "is_visual_zone": "origin_visual",
                    "is_airport_zone": "origin_airport",
                }
            ),
            on="origin_id",
            how="left",
        )
        .merge(
            zone_meta.rename(
                columns={
                    "location_id": "destination_id",
                    "is_visual_zone": "destination_visual",
                    "is_airport_zone": "destination_airport",
                }
            ),
            on="destination_id",
            how="left",
            suffixes=("_origin", "_destination"),
        )
        .query("origin_id != destination_id")
        .loc[lambda frame: frame["origin_visual"].fillna(False).eq(True) & frame["destination_visual"].fillna(False).eq(True)]
        .loc[
            lambda frame: frame["origin_airport"].fillna(False).eq(False)
            & frame["destination_airport"].fillna(False).eq(False)
        ]
        .copy()
    )
    return corridors


def _top_city_corridor_pairs(
    flow_totals: pd.DataFrame,
    zones: pd.DataFrame,
    top_k: int = 20,
    min_mean_trip_distance: float = 2.0,
) -> pd.DataFrame:
    corridors = _build_visual_corridors(flow_totals, zones).copy()
    corridors = corridors.loc[corridors["mean_trip_distance"] >= min_mean_trip_distance].copy()
    corridors["origin_id_pair"] = corridors[["origin_id", "destination_id"]].min(axis=1)
    corridors["destination_id_pair"] = corridors[["origin_id", "destination_id"]].max(axis=1)
    corridors["weighted_distance"] = corridors["mean_trip_distance"] * corridors["trip_count"]
    corridors["weighted_duration"] = corridors["mean_duration_minutes"] * corridors["trip_count"]

    paired = (
        corridors.groupby(["origin_id_pair", "destination_id_pair"], as_index=False)
        .agg(
            trip_count=("trip_count", "sum"),
            weighted_distance=("weighted_distance", "sum"),
            weighted_duration=("weighted_duration", "sum"),
        )
        .rename(columns={"origin_id_pair": "origin_id", "destination_id_pair": "destination_id"})
    )
    paired["mean_trip_distance"] = paired["weighted_distance"] / paired["trip_count"]
    paired["mean_duration_minutes"] = paired["weighted_duration"] / paired["trip_count"]
    paired = paired.drop(columns=["weighted_distance", "weighted_duration"])
    return paired.sort_values("trip_count", ascending=False).head(top_k)


def _top_adjacency_matrix(flow_totals: pd.DataFrame, zones: pd.DataFrame, top_n: int = 60) -> pd.DataFrame:
    filtered = _build_visual_corridors(flow_totals, zones)
    strengths = (
        pd.concat(
            [
                filtered[["origin_id", "trip_count"]].rename(columns={"origin_id": "location_id"}),
                filtered[["destination_id", "trip_count"]].rename(columns={"destination_id": "location_id"}),
            ],
            ignore_index=True,
        )
        .groupby("location_id", as_index=False)["trip_count"]
        .sum()
        .sort_values("trip_count", ascending=False)
        .head(top_n)
    )
    top_nodes = set(strengths["location_id"])
    filtered = filtered.loc[
        filtered["origin_id"].isin(top_nodes) & filtered["destination_id"].isin(top_nodes),
        ["origin_id", "destination_id", "trip_count"],
    ]
    return build_od_matrix(filtered)


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    ensure_project_dirs()
    output_tag = _resolve_output_tag(args)

    input_paths = _resolve_input_paths(args.start_year, args.end_year, args.download_data)
    zone_lookup, zone_geodata = _load_zone_assets(download_if_missing=args.download_zones)
    if args.focus_borough and zone_geodata is None and zone_lookup is None:
        raise FileNotFoundError("Zone metadata is required for --focus-borough runs. Download zone assets first.")

    hourly_parts: list[pd.DataFrame] = []
    heatmap_parts: list[pd.DataFrame] = []
    heatmap_day_parts: list[pd.DataFrame] = []
    weekday_parts: list[pd.DataFrame] = []
    weekday_day_parts: list[pd.DataFrame] = []
    borough_parts: list[pd.DataFrame] = []
    pickup_density_parts: list[pd.DataFrame] = []
    dropoff_density_parts: list[pd.DataFrame] = []
    flow_total_parts: list[pd.DataFrame] = []
    vector_parts: list[pd.DataFrame] = []
    cleaning_reports: list[pd.DataFrame] = []
    file_summaries: list[dict[str, object]] = []

    for index, path in enumerate(input_paths, start=1):
        print(f"[{index}/{len(input_paths)}] Processing {path.name}...")
        raw_trips = load_raw_trips([path], columns=REQUIRED_COLUMNS)
        cleaned_trips, cleaning_report = clean_taxi_trips(raw_trips)
        cleaned_trips, cleaning_report = _enforce_month_scope(cleaned_trips, path, cleaning_report)
        featured_trips = assign_time_period(add_time_features(cleaned_trips))

        if zone_geodata is not None:
            featured_trips = add_zone_attributes(featured_trips, zone_geodata)
        elif zone_lookup is not None:
            featured_trips = add_zone_attributes(featured_trips, zone_lookup)

        if args.focus_borough:
            featured_trips = _filter_trips_to_borough(featured_trips, args.focus_borough, args.focus_rule)

        cleaning_report = cleaning_report.copy()
        cleaning_report["source_file"] = path.name
        cleaning_reports.append(cleaning_report)

        file_summaries.append(
            {
                "source_file": path.name,
                "raw_rows": int(len(raw_trips)),
                "cleaned_rows": int(len(cleaned_trips)),
                "focused_rows": int(len(featured_trips)),
                "start_pickup": str(pd.to_datetime(featured_trips["pickup_datetime"]).min()) if not featured_trips.empty else None,
                "end_pickup": str(pd.to_datetime(featured_trips["pickup_datetime"]).max()) if not featured_trips.empty else None,
            }
        )

        pickup_hourly = (
            featured_trips.assign(time_bin=pd.to_datetime(featured_trips["pickup_datetime"]).dt.floor("h"))
            .groupby("time_bin", as_index=False)
            .size()
            .rename(columns={"size": "pickup_count"})
        )
        hourly_parts.append(pickup_hourly)
        heatmap_parts.append(
            featured_trips.groupby(["pickup_day_name", "pickup_hour"], observed=False)
            .size()
            .rename("pickup_count")
            .reset_index()
        )
        heatmap_day_parts.append(
            featured_trips[["pickup_day_name", "pickup_date"]]
            .drop_duplicates()
            .groupby("pickup_day_name", as_index=False, observed=False)
            .size()
            .rename(columns={"size": "date_count"})
        )
        weekday_parts.append(
            featured_trips.groupby(["pickup_is_weekend", "pickup_hour"], observed=False)
            .size()
            .rename("pickup_count")
            .reset_index()
        )
        weekday_day_parts.append(
            featured_trips[["pickup_is_weekend", "pickup_date"]]
            .drop_duplicates()
            .groupby("pickup_is_weekend", as_index=False, observed=False)
            .size()
            .rename(columns={"size": "date_count"})
        )
        if "pickup_borough" in featured_trips.columns:
            borough_parts.append(
                featured_trips.assign(time_bin=pd.to_datetime(featured_trips["pickup_datetime"]).dt.floor("h"))
                .groupby(["time_bin", "pickup_borough"], as_index=False)
                .size()
                .rename(columns={"size": "pickup_count"})
            )

        pickup_density_parts.append(build_pickup_density(featured_trips, freq=args.freq))
        dropoff_density_parts.append(build_dropoff_density(featured_trips, freq=args.freq))
        flow_total_parts.append(aggregate_flow_totals(featured_trips))

        vector_part = aggregate_vector_periods(featured_trips)
        if not vector_part.empty:
            vector_parts.append(vector_part)

    print("Combining aggregate tables across all files...")
    hourly_counts = combine_grouped_frames(hourly_parts, ["time_bin"], ["pickup_count"], sort_cols=["time_bin"])
    daily_counts = _daily_counts(hourly_counts)

    heatmap_counts = combine_grouped_frames(
        heatmap_parts,
        ["pickup_day_name", "pickup_hour"],
        ["pickup_count"],
        sort_cols=["pickup_day_name", "pickup_hour"],
    )
    heatmap_day_counts = combine_grouped_frames(
        heatmap_day_parts,
        ["pickup_day_name"],
        ["date_count"],
        sort_cols=["pickup_day_name"],
    )
    heatmap_counts = heatmap_counts.merge(heatmap_day_counts, on="pickup_day_name", how="left")
    heatmap_counts["pickup_count"] = heatmap_counts["pickup_count"] / heatmap_counts["date_count"]
    heatmap = (
        heatmap_counts.pivot(index="pickup_day_name", columns="pickup_hour", values="pickup_count")
        .fillna(0)
        .reindex(DAY_NAME_ORDER)
    )

    weekday_weekend = combine_grouped_frames(
        weekday_parts,
        ["pickup_is_weekend", "pickup_hour"],
        ["pickup_count"],
        sort_cols=["pickup_is_weekend", "pickup_hour"],
    )
    weekday_day_counts = combine_grouped_frames(
        weekday_day_parts,
        ["pickup_is_weekend"],
        ["date_count"],
        sort_cols=["pickup_is_weekend"],
    )
    weekday_weekend = weekday_weekend.merge(weekday_day_counts, on="pickup_is_weekend", how="left")
    weekday_weekend["pickup_count"] = weekday_weekend["pickup_count"] / weekday_weekend["date_count"]
    weekday_weekend["day_type"] = np.where(weekday_weekend["pickup_is_weekend"], "weekend", "weekday")
    weekday_weekend = weekday_weekend[["day_type", "pickup_hour", "pickup_count"]]

    borough_counts = None
    borough_daily = None
    if borough_parts:
        borough_counts = combine_grouped_frames(
            borough_parts,
            ["time_bin", "pickup_borough"],
            ["pickup_count"],
            sort_cols=["time_bin", "pickup_borough"],
        )
        borough_daily = _daily_borough_counts(borough_counts)

    pickup_density = combine_grouped_frames(
        pickup_density_parts,
        ["time_bin", "location_id"],
        ["pickup_count"],
        sort_cols=["time_bin", "location_id"],
    )
    dropoff_density = combine_grouped_frames(
        dropoff_density_parts,
        ["time_bin", "location_id"],
        ["dropoff_count"],
        sort_cols=["time_bin", "location_id"],
    )

    density_metrics = density_concentration_metrics(pickup_density)
    persistent_zones = top_persistent_high_density_zones(pickup_density)

    flow_totals = combine_grouped_frames(
        flow_total_parts,
        ["origin_id", "destination_id"],
        ["trip_count", "trip_distance_sum", "trip_duration_sum", "fare_amount_sum", "fare_observations"],
        sort_cols=["origin_id", "destination_id"],
    )
    flow_totals = finalize_flow_totals(flow_totals)
    corridors = _top_city_corridor_pairs(flow_totals, zone_geodata, top_k=20) if zone_geodata is not None else top_flow_corridors(flow_totals, top_k=20)

    continuity = build_continuity_from_densities(pickup_density, dropoff_density)
    zone_roles = summarize_zone_roles(continuity)
    unsteadiness = citywide_unsteadiness(continuity)
    network_metrics = compute_network_metrics(flow_totals)
    communities = detect_flow_communities(flow_totals)

    vector_periods = finalize_vector_periods(
        combine_grouped_frames(
            vector_parts,
            ["time_period", "location_id"],
            ["dx_sum", "dy_sum", "trip_count"],
            sort_cols=["time_period", "location_id"],
        )
    )
    if not vector_periods.empty and zone_geodata is not None:
        centroids = zone_geodata[
            ["location_id", "centroid_x", "centroid_y", "centroid_lon", "centroid_lat"]
        ].rename(
            columns={
                "centroid_x": "origin_centroid_x",
                "centroid_y": "origin_centroid_y",
                "centroid_lon": "origin_centroid_lon",
                "centroid_lat": "origin_centroid_lat",
            }
        )
        vector_periods = vector_periods.drop(
            columns=[
                column
                for column in [
                    "origin_centroid_x",
                    "origin_centroid_y",
                    "origin_centroid_lon",
                    "origin_centroid_lat",
                ]
                if column in vector_periods.columns
            ],
            errors="ignore",
        ).merge(centroids, on="location_id", how="left")

    cleaning_report_detail = pd.concat(cleaning_reports, ignore_index=True)
    cleaning_report_summary = _summarize_cleaning_reports(cleaning_reports)
    file_summary_df = pd.DataFrame(file_summaries).sort_values("source_file")

    print("Writing aggregate outputs...")
    save_table(file_summary_df, _tagged_path(TABLES_DIR / "file_processing_summary.csv", output_tag))
    save_table(cleaning_report_detail, _tagged_path(TABLES_DIR / "cleaning_report_by_file.csv", output_tag))
    save_table(cleaning_report_summary, _tagged_path(TABLES_DIR / "cleaning_report.csv", output_tag))
    save_table(hourly_counts, _tagged_path(TABLES_DIR / "hourly_demand.csv", output_tag))
    save_table(daily_counts, _tagged_path(TABLES_DIR / "daily_demand.csv", output_tag))
    save_table(heatmap.reset_index(), _tagged_path(TABLES_DIR / "day_hour_heatmap.csv", output_tag))
    save_table(weekday_weekend, _tagged_path(TABLES_DIR / "weekday_weekend_profile.csv", output_tag))
    if borough_counts is not None:
        save_table(borough_counts, _tagged_path(TABLES_DIR / "borough_hourly_demand.csv", output_tag))
    if borough_daily is not None:
        save_table(borough_daily, _tagged_path(TABLES_DIR / "borough_daily_demand.csv", output_tag))
    save_table(density_metrics, _tagged_path(TABLES_DIR / "density_concentration_metrics.csv", output_tag))
    save_table(persistent_zones, _tagged_path(TABLES_DIR / "top_persistent_density_zones.csv", output_tag))
    save_table(corridors, _tagged_path(TABLES_DIR / "top_flow_corridors.csv", output_tag))
    save_table(zone_roles, _tagged_path(TABLES_DIR / "zone_source_sink_scores.csv", output_tag))
    save_table(unsteadiness, _tagged_path(TABLES_DIR / "citywide_unsteadiness.csv", output_tag))
    save_table(network_metrics, _tagged_path(TABLES_DIR / "network_metrics.csv", output_tag))
    save_table(communities, _tagged_path(TABLES_DIR / "network_communities.csv", output_tag))

    save_table(pickup_density, _tagged_path(PROCESSED_DIR / f"pickup_density_{args.freq}.parquet", output_tag))
    save_table(dropoff_density, _tagged_path(PROCESSED_DIR / f"dropoff_density_{args.freq}.parquet", output_tag))
    save_table(flow_totals, _tagged_path(PROCESSED_DIR / "od_flows_total.parquet", output_tag))
    save_table(continuity, _tagged_path(PROCESSED_DIR / f"continuity_{args.freq}.parquet", output_tag))
    if not vector_periods.empty:
        save_table(vector_periods, _tagged_path(PROCESSED_DIR / "zone_vectors_by_period.parquet", output_tag))

    metadata = {
        "analysis_scope": f"{args.start_year}-{args.end_year}",
        "focus_borough": args.focus_borough,
        "focus_rule": args.focus_rule if args.focus_borough else None,
        "file_count": len(input_paths),
        "total_raw_rows": int(file_summary_df["raw_rows"].sum()),
        "total_cleaned_rows": int(file_summary_df["cleaned_rows"].sum()),
        "total_focused_rows": int(file_summary_df["focused_rows"].sum()),
        "start_pickup": str(hourly_counts["time_bin"].min()) if not hourly_counts.empty else None,
        "end_pickup": str(hourly_counts["time_bin"].max()) if not hourly_counts.empty else None,
        "alpha": float(continuity.attrs["alpha"]),
        "zone_count": int(pickup_density["location_id"].nunique()) if not pickup_density.empty else 0,
    }
    _tagged_path(TABLES_DIR / "analysis_metadata.json", output_tag).write_text(json.dumps(metadata, indent=2))

    if args.skip_figures or zone_geodata is None:
        print("Skipping figure generation.")
        return

    print("Rendering figures and animation...")
    if args.focus_borough:
        visual_zones = zone_geodata.loc[
            zone_geodata["borough"].fillna("").eq(args.focus_borough)
        ].copy()
    else:
        visual_zones = zone_geodata.loc[_visual_zone_mask(zone_geodata, exclude_airports=True)].copy()
    average_hourly_density = (
        pickup_density.groupby("location_id", as_index=False)["pickup_count"]
        .mean()
        .rename(columns={"pickup_count": "average_hourly_pickup_count"})
        .sort_values("average_hourly_pickup_count", ascending=False)
    )
    density_gdf = visual_zones.merge(average_hourly_density, on="location_id", how="left").fillna(
        {"average_hourly_pickup_count": 0}
    )
    source_sink_display = zone_roles.assign(source_sink_display=zone_roles["residual_zscore"])
    source_sink_gdf = visual_zones.merge(
        source_sink_display[["location_id", "source_sink_display"]],
        on="location_id",
        how="left",
    )
    period_net_flow = _period_net_flow(continuity).loc[
        lambda frame: frame["location_id"].isin(set(visual_zones["location_id"]))
    ]
    adjacency_matrix = _top_adjacency_matrix(flow_totals, zone_geodata)
    scope_label = f"{args.start_year}-{args.end_year}"
    if args.focus_borough:
        scope_label = f"{scope_label}, {args.focus_borough}-only"

    plot_hourly_demand(
        daily_counts,
        title=f"NYC Yellow Taxi Demand Over Time ({scope_label})",
        output_path=_tagged_path(FIGURES_DIR / "hourly_demand_timeseries.png", output_tag),
        rolling_window=28,
        ylabel="Daily pickups",
    )
    plot_day_hour_heatmap(
        heatmap,
        title=f"Average Pickups by Day of Week and Hour ({scope_label})",
        output_path=_tagged_path(FIGURES_DIR / "day_hour_demand_heatmap.png", output_tag),
    )
    plot_weekday_weekend_comparison(
        weekday_weekend,
        title=f"Average Weekday vs Weekend Hourly Demand ({scope_label})",
        output_path=_tagged_path(FIGURES_DIR / "weekday_weekend_comparison.png", output_tag),
    )
    if borough_daily is not None:
        plot_borough_time_series(
            borough_daily,
            title=f"Borough-Level Pickup Demand ({scope_label})",
            output_path=_tagged_path(FIGURES_DIR / "borough_demand_timeseries.png", output_tag),
            rolling_window=28,
        )

    plot_zone_choropleth(
        density_gdf,
        value_col="average_hourly_pickup_count",
        title=f"Average Hourly Pickup Density ({scope_label})",
        output_path=_tagged_path(FIGURES_DIR / "pickup_density_map.png", output_tag),
        log_scale=True,
        quantile_clip=(0.0, 0.98),
        cmap="magma",
    )
    plot_top_flow_corridors(
        visual_zones,
        corridors,
        title=f"Top Mobility Corridors ({scope_label})",
        output_path=_tagged_path(FIGURES_DIR / "top_flow_corridors_map.png", output_tag),
    )
    plot_source_sink_map(
        visual_zones,
        source_sink_display,
        title=f"Zone Source / Sink Residual Z-Score ({scope_label})",
        output_path=_tagged_path(FIGURES_DIR / "source_sink_score_map.png", output_tag),
        score_col="source_sink_display",
    )
    plot_net_flow_comparison(
        visual_zones,
        period_net_flow,
        title="Morning vs Evening Net Flow",
        output_path=_tagged_path(FIGURES_DIR / "morning_evening_net_flow.png", output_tag),
    )
    plot_adjacency_heatmap(
        adjacency_matrix,
        title=f"Top-Zone Flow Adjacency Heatmap ({scope_label})",
        output_path=_tagged_path(FIGURES_DIR / "flow_network_adjacency_heatmap.png", output_tag),
    )

    if not vector_periods.empty:
        morning_vectors = vector_periods.loc[
            (vector_periods["time_period"] == "morning")
            & (vector_periods["location_id"].isin(set(visual_zones["location_id"])))
        ].copy()
        if not morning_vectors.empty:
            plot_vector_field(
                visual_zones,
                morning_vectors,
                title=f"Average Displacement Vector Field ({scope_label}, Morning)",
                output_path=_tagged_path(FIGURES_DIR / "average_displacement_vector_field.png", output_tag),
                top_n=110,
            )

    plot_summary_dashboard(
        hourly_counts=daily_counts,
        heatmap=heatmap,
        density_gdf=density_gdf,
        source_sink_gdf=source_sink_gdf,
        output_path=_tagged_path(FIGURES_DIR / "summary_dashboard.png", output_tag),
        density_col="average_hourly_pickup_count",
        source_sink_col="source_sink_display",
        rolling_window=28,
    )

    average_day_density = _average_day_density(
        pickup_density,
        location_ids=pd.Index(visual_zones["location_id"].unique()),
    )
    average_day_gdf = visual_zones.merge(average_day_density, on="location_id", how="right")
    plot_density_animation(
        average_day_gdf,
        value_col="pickup_count",
        time_col="time_bin",
        title=f"Average 24-Hour Pickup Density Cycle ({scope_label})",
        output_path=_tagged_path(ANIMATIONS_DIR / "pickup_density_one_day.html", output_tag),
        quantile_clip=(0.0, 0.98),
    )

    print("Multi-year pipeline complete.")


if __name__ == "__main__":
    main()
