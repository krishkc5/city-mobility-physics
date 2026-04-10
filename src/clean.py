"""Cleaning rules for raw TLC trip tables."""

from __future__ import annotations

from typing import Iterable

import pandas as pd

from .config import CleaningConfig


def _assert_required_columns(frame: pd.DataFrame, required_columns: Iterable[str]) -> None:
    missing = sorted(set(required_columns) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns after normalization: {missing}")


def _apply_rule(
    frame: pd.DataFrame,
    keep_mask: pd.Series,
    rule_name: str,
    report_rows: list[dict[str, float]],
) -> pd.DataFrame:
    """Apply a single boolean cleaning mask and record its effect."""

    removed_rows = int((~keep_mask).sum())
    cleaned = frame.loc[keep_mask].copy()
    report_rows.append(
        {
            "rule": rule_name,
            "removed_rows": removed_rows,
            "removed_share": removed_rows / max(len(frame), 1),
            "remaining_rows": len(cleaned),
        }
    )
    return cleaned


def clean_taxi_trips(
    trips: pd.DataFrame,
    config: CleaningConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clean TLC trips and return the cleaned frame plus a rule-by-rule report."""

    config = config or CleaningConfig()
    cleaned = trips.copy()
    _assert_required_columns(cleaned, config.essential_columns)

    cleaned["pickup_datetime"] = pd.to_datetime(cleaned["pickup_datetime"], errors="coerce")
    cleaned["dropoff_datetime"] = pd.to_datetime(cleaned["dropoff_datetime"], errors="coerce")

    for column in ["pu_location_id", "do_location_id", "trip_distance", "fare_amount", "passenger_count"]:
        if column in cleaned.columns:
            cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

    report_rows: list[dict[str, float]] = [{"rule": "input_rows", "removed_rows": 0, "removed_share": 0.0, "remaining_rows": len(cleaned)}]

    essential_not_null = cleaned[config.essential_columns].notna().all(axis=1)
    cleaned = _apply_rule(cleaned, essential_not_null, "drop_missing_essential_fields", report_rows)

    positive_location_ids = (cleaned["pu_location_id"] > 0) & (cleaned["do_location_id"] > 0)
    cleaned = _apply_rule(cleaned, positive_location_ids, "drop_invalid_zone_ids", report_rows)

    ordered_timestamps = cleaned["dropoff_datetime"] > cleaned["pickup_datetime"]
    cleaned = _apply_rule(cleaned, ordered_timestamps, "drop_non_positive_trip_intervals", report_rows)

    cleaned["trip_duration_minutes"] = (
        (cleaned["dropoff_datetime"] - cleaned["pickup_datetime"]).dt.total_seconds() / 60.0
    )
    plausible_duration = cleaned["trip_duration_minutes"].between(
        config.min_trip_duration_minutes,
        config.max_trip_duration_minutes,
        inclusive="both",
    )
    cleaned = _apply_rule(cleaned, plausible_duration, "drop_absurd_trip_durations", report_rows)

    plausible_distance = cleaned["trip_distance"].between(
        config.min_trip_distance_miles,
        config.max_trip_distance_miles,
        inclusive="both",
    )
    cleaned = _apply_rule(cleaned, plausible_distance, "drop_non_positive_or_implausible_distances", report_rows)

    if config.enforce_positive_fares and "fare_amount" in cleaned.columns:
        nonnegative_fares = cleaned["fare_amount"] >= 0
        cleaned = _apply_rule(cleaned, nonnegative_fares, "drop_negative_fares", report_rows)

    cleaned["pu_location_id"] = cleaned["pu_location_id"].astype("int32")
    cleaned["do_location_id"] = cleaned["do_location_id"].astype("int32")

    report = pd.DataFrame(report_rows)
    return cleaned.reset_index(drop=True), report

