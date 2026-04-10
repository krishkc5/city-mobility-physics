"""Continuity-style empirical analysis for zone-based mobility."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .density import build_dropoff_density, build_pickup_density, complete_zone_time_grid
from .metrics import robust_zscore


def estimate_alpha(delta_rho: pd.Series, net_flow: pd.Series) -> float:
    """Estimate the best-fit scalar alpha in delta_rho ~= alpha * net_flow."""

    valid = pd.concat([delta_rho, net_flow], axis=1).dropna()
    if valid.empty:
        return 1.0

    x = valid.iloc[:, 1].to_numpy(dtype=float)
    y = valid.iloc[:, 0].to_numpy(dtype=float)
    denominator = float(np.dot(x, x))
    if np.isclose(denominator, 0.0):
        return 1.0
    return float(np.dot(x, y) / denominator)


def build_continuity_from_densities(
    pickup_density: pd.DataFrame,
    dropoff_density: pd.DataFrame,
    alpha: float | None = None,
) -> pd.DataFrame:
    """Build a discrete continuity approximation from precomputed densities."""

    all_location_ids = pd.Index(
        sorted(set(pickup_density["location_id"].unique()).union(dropoff_density["location_id"].unique()))
    )
    all_time_bins = pd.Index(
        sorted(set(pickup_density["time_bin"].unique()).union(dropoff_density["time_bin"].unique()))
    )
    pickup_density = complete_zone_time_grid(
        pickup_density,
        value_col="pickup_count",
        location_ids=all_location_ids,
        time_bins=all_time_bins,
    )
    dropoff_density = complete_zone_time_grid(
        dropoff_density,
        value_col="dropoff_count",
        location_ids=all_location_ids,
        time_bins=all_time_bins,
    )

    continuity = pickup_density.merge(
        dropoff_density,
        on=["time_bin", "location_id"],
        how="outer",
    ).fillna(0)
    continuity = continuity.sort_values(["location_id", "time_bin"]).reset_index(drop=True)
    continuity["delta_rho"] = continuity.groupby("location_id")["pickup_count"].diff()
    continuity["net_flow"] = continuity["dropoff_count"] - continuity["pickup_count"]

    fitted_alpha = alpha if alpha is not None else estimate_alpha(continuity["delta_rho"], continuity["net_flow"])
    continuity["alpha"] = fitted_alpha
    continuity["predicted_delta_rho"] = fitted_alpha * continuity["net_flow"]
    continuity["residual"] = continuity["delta_rho"] - continuity["predicted_delta_rho"]
    continuity["abs_residual"] = continuity["residual"].abs()
    continuity["conservation_error_ratio"] = np.where(
        continuity["delta_rho"].abs() > 0,
        continuity["abs_residual"] / continuity["delta_rho"].abs().replace(0, np.nan),
        np.nan,
    )
    continuity.attrs["alpha"] = fitted_alpha
    return continuity


def build_continuity_table(
    trips: pd.DataFrame,
    freq: str = "1H",
    alpha: float | None = None,
) -> pd.DataFrame:
    """Build a discrete continuity approximation at the taxi-zone level."""

    pickup_density = build_pickup_density(trips, freq=freq)
    dropoff_density = build_dropoff_density(trips, freq=freq)
    return build_continuity_from_densities(pickup_density, dropoff_density, alpha=alpha)


def summarize_zone_roles(continuity_table: pd.DataFrame) -> pd.DataFrame:
    """Classify zones as effective sources, sinks, or near-conservative regions."""

    summary = (
        continuity_table.groupby("location_id", as_index=False)
        .agg(
            mean_pickup_density=("pickup_count", "mean"),
            mean_dropoff_density=("dropoff_count", "mean"),
            mean_net_flow=("net_flow", "mean"),
            mean_delta_rho=("delta_rho", "mean"),
            mean_residual=("residual", "mean"),
            mean_abs_residual=("abs_residual", "mean"),
            residual_std=("residual", "std"),
            observation_count=("time_bin", "count"),
        )
        .fillna({"residual_std": 0.0})
    )
    summary["residual_zscore"] = robust_zscore(summary["mean_residual"])

    source_threshold = summary["mean_residual"].quantile(0.8)
    sink_threshold = summary["mean_residual"].quantile(0.2)
    conservative_threshold = summary["mean_abs_residual"].quantile(0.3)

    summary["zone_role"] = "intermediate"
    summary.loc[summary["mean_residual"] >= source_threshold, "zone_role"] = "effective_source"
    summary.loc[summary["mean_residual"] <= sink_threshold, "zone_role"] = "effective_sink"
    summary.loc[summary["mean_abs_residual"] <= conservative_threshold, "zone_role"] = "quasi_conservative"
    summary["source_sink_score"] = summary["mean_residual"]

    return summary.sort_values("source_sink_score", ascending=False)


def citywide_unsteadiness(continuity_table: pd.DataFrame) -> pd.DataFrame:
    """Summarize how far the system is from steady state over time."""

    result = (
        continuity_table.groupby("time_bin", as_index=False)
        .agg(
            mean_abs_residual=("abs_residual", "mean"),
            mean_abs_delta_rho=("delta_rho", lambda series: series.abs().mean()),
            mean_abs_net_flow=("net_flow", lambda series: series.abs().mean()),
            active_zones=("location_id", "nunique"),
        )
        .sort_values("time_bin")
    )
    return result
