"""Incremental aggregation helpers for large multi-file TLC analyses."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd


def combine_grouped_frames(
    frames: Iterable[pd.DataFrame],
    group_cols: list[str],
    sum_cols: list[str],
    sort_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Combine grouped partial frames by summing numeric columns over shared keys."""

    materialized = [frame for frame in frames if frame is not None and not frame.empty]
    if not materialized:
        return pd.DataFrame(columns=group_cols + sum_cols)

    combined = pd.concat(materialized, ignore_index=True)
    aggregated = combined.groupby(group_cols, as_index=False)[sum_cols].sum()
    if sort_cols:
        aggregated = aggregated.sort_values(sort_cols)
    return aggregated


def aggregate_flow_totals(trips: pd.DataFrame) -> pd.DataFrame:
    """Aggregate OD flows over a chunk using additive statistics."""

    frame = trips.copy()
    if "fare_amount" not in frame.columns:
        frame["fare_amount"] = np.nan

    frame["trip_distance_sum"] = frame["trip_distance"]
    frame["trip_duration_sum"] = frame["trip_duration_minutes"]
    frame["fare_amount_sum"] = frame["fare_amount"].fillna(0.0)
    frame["fare_observations"] = frame["fare_amount"].notna().astype("int32")

    grouped = (
        frame.groupby(["pu_location_id", "do_location_id"], as_index=False)
        .agg(
            trip_count=("pu_location_id", "size"),
            trip_distance_sum=("trip_distance_sum", "sum"),
            trip_duration_sum=("trip_duration_sum", "sum"),
            fare_amount_sum=("fare_amount_sum", "sum"),
            fare_observations=("fare_observations", "sum"),
        )
        .rename(columns={"pu_location_id": "origin_id", "do_location_id": "destination_id"})
    )
    return grouped


def finalize_flow_totals(flow_totals: pd.DataFrame) -> pd.DataFrame:
    """Convert additive OD flow totals into interpretable averages."""

    if flow_totals.empty:
        return pd.DataFrame(
            columns=[
                "origin_id",
                "destination_id",
                "trip_count",
                "mean_trip_distance",
                "mean_duration_minutes",
                "mean_fare_amount",
            ]
        )

    result = flow_totals.copy()
    result["mean_trip_distance"] = result["trip_distance_sum"] / result["trip_count"]
    result["mean_duration_minutes"] = result["trip_duration_sum"] / result["trip_count"]
    result["mean_fare_amount"] = np.divide(
        result["fare_amount_sum"],
        result["fare_observations"],
        out=np.zeros(len(result), dtype=float),
        where=result["fare_observations"] > 0,
    )
    return result.sort_values("trip_count", ascending=False)


def aggregate_vector_periods(trips: pd.DataFrame) -> pd.DataFrame:
    """Aggregate centroid displacement vectors by time period and origin zone."""

    required_columns = {
        "pickup_centroid_x",
        "pickup_centroid_y",
        "pickup_centroid_lon",
        "pickup_centroid_lat",
        "dropoff_centroid_x",
        "dropoff_centroid_y",
        "time_period",
    }
    if not required_columns.issubset(trips.columns):
        return pd.DataFrame()

    frame = trips.copy()
    frame["dx"] = frame["dropoff_centroid_x"] - frame["pickup_centroid_x"]
    frame["dy"] = frame["dropoff_centroid_y"] - frame["pickup_centroid_y"]

    grouped = (
        frame.groupby(["time_period", "pu_location_id"], as_index=False, observed=False)
        .agg(
            dx_sum=("dx", "sum"),
            dy_sum=("dy", "sum"),
            trip_count=("dx", "size"),
            origin_centroid_x=("pickup_centroid_x", "first"),
            origin_centroid_y=("pickup_centroid_y", "first"),
            origin_centroid_lon=("pickup_centroid_lon", "first"),
            origin_centroid_lat=("pickup_centroid_lat", "first"),
        )
        .rename(columns={"pu_location_id": "location_id"})
    )
    return grouped


def finalize_vector_periods(vector_totals: pd.DataFrame) -> pd.DataFrame:
    """Convert additive vector totals into mean displacement vectors."""

    if vector_totals.empty:
        return pd.DataFrame(
            columns=[
                "time_period",
                "location_id",
                "mean_dx",
                "mean_dy",
                "trip_count",
                "origin_centroid_x",
                "origin_centroid_y",
                "origin_centroid_lon",
                "origin_centroid_lat",
                "vector_magnitude",
            ]
        )

    result = vector_totals.copy()
    result["mean_dx"] = result["dx_sum"] / result["trip_count"]
    result["mean_dy"] = result["dy_sum"] / result["trip_count"]
    result["vector_magnitude"] = np.hypot(result["mean_dx"], result["mean_dy"])
    return result.sort_values(["time_period", "trip_count"], ascending=[True, False])

