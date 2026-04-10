"""Feature engineering and zone enrichment."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DAY_NAME_ORDER


def normalize_frequency(freq: str) -> str:
    """Normalize user-facing frequency aliases into pandas-compatible forms."""

    return (
        str(freq)
        .replace("MIN", "min")
        .replace("Min", "min")
        .replace("T", "min")
        .replace("H", "h")
    )


def add_time_features(trips: pd.DataFrame) -> pd.DataFrame:
    """Add standard timestamp-derived features used across the project."""

    frame = trips.copy()
    frame["pickup_datetime"] = pd.to_datetime(frame["pickup_datetime"], errors="coerce")
    frame["dropoff_datetime"] = pd.to_datetime(frame["dropoff_datetime"], errors="coerce")
    frame["trip_duration_minutes"] = (
        (frame["dropoff_datetime"] - frame["pickup_datetime"]).dt.total_seconds() / 60.0
    )
    frame["pickup_hour"] = frame["pickup_datetime"].dt.hour.astype("int8")
    frame["pickup_dayofweek"] = frame["pickup_datetime"].dt.dayofweek.astype("int8")
    frame["pickup_day_name"] = pd.Categorical(
        frame["pickup_datetime"].dt.day_name(),
        categories=DAY_NAME_ORDER,
        ordered=True,
    )
    frame["pickup_date"] = frame["pickup_datetime"].dt.normalize()
    frame["pickup_week"] = frame["pickup_datetime"].dt.isocalendar().week.astype("int16")
    frame["pickup_is_weekend"] = frame["pickup_dayofweek"] >= 5
    return frame


def add_time_bin(
    frame: pd.DataFrame,
    datetime_col: str = "pickup_datetime",
    freq: str = "1H",
    new_col: str = "time_bin",
) -> pd.DataFrame:
    """Floor a timestamp column into fixed time bins."""

    result = frame.copy()
    result[new_col] = pd.to_datetime(result[datetime_col]).dt.floor(normalize_frequency(freq))
    return result


def assign_time_period(
    frame: pd.DataFrame,
    hour_col: str = "pickup_hour",
    new_col: str = "time_period",
) -> pd.DataFrame:
    """Map hours into interpretable daily periods for story-driven visualizations."""

    result = frame.copy()
    bins = [-1, 5, 10, 15, 20, 23]
    labels = ["overnight", "morning", "afternoon", "evening", "late_night"]
    result[new_col] = pd.cut(result[hour_col], bins=bins, labels=labels)
    return result


def add_zone_attributes(trips: pd.DataFrame, zones: pd.DataFrame) -> pd.DataFrame:
    """Merge pickup and dropoff zone metadata, including centroids when available."""

    frame = trips.copy()
    zone_columns = [column for column in zones.columns if column != "geometry"]
    zone_frame = zones[zone_columns].drop_duplicates("location_id").copy()

    pickup_rename = {
        "location_id": "pickup_location_id",
        "borough": "pickup_borough",
        "zone": "pickup_zone",
        "service_zone": "pickup_service_zone",
        "centroid_x": "pickup_centroid_x",
        "centroid_y": "pickup_centroid_y",
        "centroid_lon": "pickup_centroid_lon",
        "centroid_lat": "pickup_centroid_lat",
    }
    dropoff_rename = {
        "location_id": "dropoff_location_id",
        "borough": "dropoff_borough",
        "zone": "dropoff_zone",
        "service_zone": "dropoff_service_zone",
        "centroid_x": "dropoff_centroid_x",
        "centroid_y": "dropoff_centroid_y",
        "centroid_lon": "dropoff_centroid_lon",
        "centroid_lat": "dropoff_centroid_lat",
    }

    pickup_lookup = zone_frame.rename(columns=pickup_rename)
    dropoff_lookup = zone_frame.rename(columns=dropoff_rename)

    frame = frame.merge(pickup_lookup, left_on="pu_location_id", right_on="pickup_location_id", how="left")
    frame = frame.merge(dropoff_lookup, left_on="do_location_id", right_on="dropoff_location_id", how="left")
    return frame


def hourly_demand_counts(trips: pd.DataFrame, freq: str = "1H") -> pd.DataFrame:
    """Aggregate total pickup demand into fixed time bins."""

    binned = add_time_bin(trips, datetime_col="pickup_datetime", freq=freq)
    counts = (
        binned.groupby("time_bin", as_index=False)
        .size()
        .rename(columns={"size": "pickup_count"})
        .sort_values("time_bin")
    )
    return counts


def day_hour_heatmap(trips: pd.DataFrame) -> pd.DataFrame:
    """Compute the day-of-week by hour pickup demand matrix."""

    grouped = (
        trips.groupby(["pickup_day_name", "pickup_hour"], observed=False)
        .size()
        .rename("pickup_count")
        .reset_index()
    )
    pivot = grouped.pivot(index="pickup_day_name", columns="pickup_hour", values="pickup_count").fillna(0)
    return pivot.reindex(DAY_NAME_ORDER)


def weekday_weekend_profile(trips: pd.DataFrame, freq: str = "1H") -> pd.DataFrame:
    """Compare pickup demand between weekdays and weekends over time of day."""

    grouped = (
        trips.groupby(["pickup_is_weekend", "pickup_hour"], observed=False)
        .size()
        .rename("pickup_count")
        .reset_index()
    )
    grouped["day_type"] = np.where(grouped["pickup_is_weekend"], "weekend", "weekday")
    return grouped[["day_type", "pickup_hour", "pickup_count"]]


def borough_temporal_demand(trips: pd.DataFrame, freq: str = "1H") -> pd.DataFrame:
    """Aggregate pickup demand by borough over time."""

    if "pickup_borough" not in trips.columns:
        raise ValueError("Trips must be enriched with zone metadata before borough aggregation.")

    binned = add_time_bin(trips, datetime_col="pickup_datetime", freq=freq)
    result = (
        binned.groupby(["time_bin", "pickup_borough"], as_index=False)
        .size()
        .rename(columns={"size": "pickup_count"})
        .sort_values(["time_bin", "pickup_borough"])
    )
    return result
