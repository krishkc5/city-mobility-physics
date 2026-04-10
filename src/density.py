"""Density-field construction for pickup and dropoff activity."""

from __future__ import annotations

import pandas as pd

from .features import add_time_bin
from .metrics import gini_coefficient, herfindahl_index, safe_divide, shannon_entropy


def build_pickup_density(
    trips: pd.DataFrame,
    freq: str = "1H",
    zone_col: str = "pu_location_id",
) -> pd.DataFrame:
    """Compute rho(z, t) as pickup count per zone and time bin."""

    binned = add_time_bin(trips, datetime_col="pickup_datetime", freq=freq)
    density = (
        binned.groupby(["time_bin", zone_col], as_index=False)
        .size()
        .rename(columns={zone_col: "location_id", "size": "pickup_count"})
        .sort_values(["time_bin", "location_id"])
    )
    return density


def build_dropoff_density(
    trips: pd.DataFrame,
    freq: str = "1H",
    zone_col: str = "do_location_id",
) -> pd.DataFrame:
    """Compute dropoff count per zone and time bin."""

    binned = add_time_bin(trips, datetime_col="dropoff_datetime", freq=freq)
    density = (
        binned.groupby(["time_bin", zone_col], as_index=False)
        .size()
        .rename(columns={zone_col: "location_id", "size": "dropoff_count"})
        .sort_values(["time_bin", "location_id"])
    )
    return density


def build_zone_time_matrix(
    density_frame: pd.DataFrame,
    value_col: str = "pickup_count",
) -> pd.DataFrame:
    """Pivot a long-form density table into a zone-by-time matrix."""

    return density_frame.pivot_table(
        index="location_id",
        columns="time_bin",
        values=value_col,
        fill_value=0,
    )


def complete_zone_time_grid(
    density_frame: pd.DataFrame,
    value_col: str,
    location_ids: pd.Index | None = None,
    time_bins: pd.Index | None = None,
) -> pd.DataFrame:
    """Expand a density table onto a complete zone-time grid with zeros for missing bins."""

    resolved_location_ids = pd.Index(location_ids if location_ids is not None else density_frame["location_id"].unique())
    resolved_time_bins = pd.Index(time_bins if time_bins is not None else density_frame["time_bin"].sort_values().unique())
    full_index = pd.MultiIndex.from_product(
        [resolved_time_bins, resolved_location_ids],
        names=["time_bin", "location_id"],
    )
    completed = (
        density_frame.set_index(["time_bin", "location_id"])[[value_col]]
        .reindex(full_index, fill_value=0)
        .reset_index()
    )
    return completed


def normalize_density_by_time(
    density_frame: pd.DataFrame,
    value_col: str = "pickup_count",
) -> pd.DataFrame:
    """Convert zone counts to within-bin shares of citywide demand."""

    frame = density_frame.copy()
    total_col = f"{value_col}_total"
    share_col = f"{value_col}_share"
    frame[total_col] = frame.groupby("time_bin")[value_col].transform("sum")
    frame[share_col] = safe_divide(frame[value_col], frame[total_col])
    return frame


def density_concentration_metrics(
    density_frame: pd.DataFrame,
    value_col: str = "pickup_count",
) -> pd.DataFrame:
    """Summarize how concentrated the density field is in each time bin."""

    rows: list[dict[str, float]] = []

    for time_bin, group in density_frame.groupby("time_bin"):
        values = group[value_col].to_numpy()
        rows.append(
            {
                "time_bin": time_bin,
                "entropy": shannon_entropy(values),
                "herfindahl_index": herfindahl_index(values),
                "gini": gini_coefficient(values),
                "active_zones": int((values > 0).sum()),
                "total_activity": float(values.sum()),
            }
        )

    return pd.DataFrame(rows).sort_values("time_bin")


def top_persistent_high_density_zones(
    density_frame: pd.DataFrame,
    top_n: int = 15,
    value_col: str = "pickup_count",
) -> pd.DataFrame:
    """Rank zones by sustained density rather than a single extreme spike."""

    summary = (
        density_frame.groupby("location_id")[value_col]
        .agg(
            total_activity="sum",
            mean_activity="mean",
            median_activity="median",
            peak_activity="max",
            active_bins=lambda series: int((series > 0).sum()),
        )
        .reset_index()
    )
    summary["persistence_score"] = summary["mean_activity"] * summary["active_bins"]
    return summary.sort_values("persistence_score", ascending=False).head(top_n)


def join_density_to_zones(zones, density_frame: pd.DataFrame, value_col: str = "pickup_count"):
    """Join a zone-level density frame onto a taxi zone GeoDataFrame."""

    return zones.merge(
        density_frame[["location_id", value_col]],
        on="location_id",
        how="left",
    )
