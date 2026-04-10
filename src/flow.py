"""Directed mobility flow, displacement vectors, and network views."""

from __future__ import annotations

from typing import Any

import networkx as nx
import numpy as np
import pandas as pd

from .features import add_time_bin


def build_od_flows(trips: pd.DataFrame, freq: str = "1H") -> pd.DataFrame:
    """Aggregate trips into an origin-destination flow field F(i, j, t)."""

    binned = add_time_bin(trips, datetime_col="pickup_datetime", freq=freq)
    flow = (
        binned.groupby(["time_bin", "pu_location_id", "do_location_id"], as_index=False)
        .agg(
            trip_count=("pu_location_id", "size"),
            mean_trip_distance=("trip_distance", "mean"),
            mean_fare_amount=("fare_amount", "mean") if "fare_amount" in binned.columns else ("trip_distance", "mean"),
            mean_duration_minutes=("trip_duration_minutes", "mean"),
        )
        .rename(columns={"pu_location_id": "origin_id", "do_location_id": "destination_id"})
        .sort_values(["time_bin", "trip_count"], ascending=[True, False])
    )
    return flow


def build_od_matrix(flow_frame: pd.DataFrame, time_bin: Any | None = None) -> pd.DataFrame:
    """Construct a weighted adjacency matrix for a selected time bin or the full period."""

    if time_bin is None:
        grouped = (
            flow_frame.groupby(["origin_id", "destination_id"], as_index=False)["trip_count"]
            .sum()
            .sort_values("trip_count", ascending=False)
        )
    else:
        grouped = flow_frame.loc[flow_frame["time_bin"] == time_bin, ["origin_id", "destination_id", "trip_count"]]

    return grouped.pivot_table(
        index="origin_id",
        columns="destination_id",
        values="trip_count",
        fill_value=0,
    )


def compute_inbound_outbound(flow_frame: pd.DataFrame) -> pd.DataFrame:
    """Compute inbound and outbound flow totals by zone and time bin."""

    inbound = (
        flow_frame.groupby(["time_bin", "destination_id"], as_index=False)["trip_count"]
        .sum()
        .rename(columns={"destination_id": "location_id", "trip_count": "inbound_trips"})
    )
    outbound = (
        flow_frame.groupby(["time_bin", "origin_id"], as_index=False)["trip_count"]
        .sum()
        .rename(columns={"origin_id": "location_id", "trip_count": "outbound_trips"})
    )

    result = inbound.merge(outbound, on=["time_bin", "location_id"], how="outer").fillna(0)
    result["net_flow"] = result["inbound_trips"] - result["outbound_trips"]
    return result.sort_values(["time_bin", "location_id"])


def top_flow_corridors(
    flow_frame: pd.DataFrame,
    top_k: int = 25,
    min_trip_count: int = 25,
) -> pd.DataFrame:
    """Return the strongest OD links over the full analysis period."""

    grouped = (
        flow_frame.groupby(["origin_id", "destination_id"], as_index=False)
        .agg(
            trip_count=("trip_count", "sum"),
            mean_trip_distance=("mean_trip_distance", "mean"),
            mean_duration_minutes=("mean_duration_minutes", "mean"),
        )
        .query("trip_count >= @min_trip_count")
        .sort_values("trip_count", ascending=False)
        .head(top_k)
    )
    return grouped


def build_trip_displacement_vectors(trips: pd.DataFrame) -> pd.DataFrame:
    """Compute trip-level centroid displacement vectors for downstream aggregation."""

    required_columns = [
        "pickup_centroid_x",
        "pickup_centroid_y",
        "dropoff_centroid_x",
        "dropoff_centroid_y",
    ]
    missing = [column for column in required_columns if column not in trips.columns]
    if missing:
        raise ValueError(f"Trips must include centroid columns to compute displacement vectors: {missing}")

    frame = trips.copy()
    frame["dx"] = frame["dropoff_centroid_x"] - frame["pickup_centroid_x"]
    frame["dy"] = frame["dropoff_centroid_y"] - frame["pickup_centroid_y"]
    frame["vector_magnitude"] = np.hypot(frame["dx"], frame["dy"])
    frame["vector_angle_radians"] = np.arctan2(frame["dy"], frame["dx"])
    return frame


def aggregate_zone_vectors(trips: pd.DataFrame, freq: str = "1H") -> pd.DataFrame:
    """Aggregate mean displacement vectors by origin zone and time bin."""

    vector_trips = build_trip_displacement_vectors(trips)
    vector_trips = add_time_bin(vector_trips, datetime_col="pickup_datetime", freq=freq)

    result = (
        vector_trips.groupby(["time_bin", "pu_location_id"], as_index=False)
        .agg(
            mean_dx=("dx", "mean"),
            mean_dy=("dy", "mean"),
            trip_count=("dx", "size"),
            origin_centroid_x=("pickup_centroid_x", "first"),
            origin_centroid_y=("pickup_centroid_y", "first"),
            origin_centroid_lon=("pickup_centroid_lon", "first"),
            origin_centroid_lat=("pickup_centroid_lat", "first"),
        )
        .rename(columns={"pu_location_id": "location_id"})
        .sort_values(["time_bin", "location_id"])
    )
    result["vector_magnitude"] = np.hypot(result["mean_dx"], result["mean_dy"])
    return result


def build_flow_network(flow_frame: pd.DataFrame, time_bin: Any | None = None) -> nx.DiGraph:
    """Create a directed weighted graph from aggregated flows."""

    if time_bin is None:
        edges = (
            flow_frame.groupby(["origin_id", "destination_id"], as_index=False)["trip_count"]
            .sum()
            .query("trip_count > 0")
        )
    else:
        edges = flow_frame.loc[flow_frame["time_bin"] == time_bin].query("trip_count > 0").copy()

    graph = nx.DiGraph()
    for edge in edges.itertuples(index=False):
        weight = float(edge.trip_count)
        graph.add_edge(int(edge.origin_id), int(edge.destination_id), weight=weight, distance=1.0 / weight)

    return graph


def compute_network_metrics(flow_frame: pd.DataFrame, time_bin: Any | None = None) -> pd.DataFrame:
    """Compute weighted centrality and hub metrics for the OD network."""

    graph = build_flow_network(flow_frame, time_bin=time_bin)
    if graph.number_of_nodes() == 0:
        return pd.DataFrame(columns=["location_id", "in_degree", "out_degree", "in_strength", "out_strength"])

    in_degree = dict(graph.in_degree())
    out_degree = dict(graph.out_degree())
    in_strength = dict(graph.in_degree(weight="weight"))
    out_strength = dict(graph.out_degree(weight="weight"))
    pagerank = nx.pagerank(graph, weight="weight")
    betweenness = nx.betweenness_centrality(graph, weight="distance", normalized=True)

    records = []
    for node in graph.nodes():
        records.append(
            {
                "location_id": int(node),
                "in_degree": float(in_degree.get(node, 0)),
                "out_degree": float(out_degree.get(node, 0)),
                "in_strength": float(in_strength.get(node, 0.0)),
                "out_strength": float(out_strength.get(node, 0.0)),
                "total_strength": float(in_strength.get(node, 0.0) + out_strength.get(node, 0.0)),
                "pagerank": float(pagerank.get(node, 0.0)),
                "betweenness": float(betweenness.get(node, 0.0)),
            }
        )

    return pd.DataFrame(records).sort_values("total_strength", ascending=False)


def detect_flow_communities(flow_frame: pd.DataFrame, time_bin: Any | None = None) -> pd.DataFrame:
    """Find coarse mobility communities in the aggregated flow graph."""

    graph = build_flow_network(flow_frame, time_bin=time_bin).to_undirected()
    if graph.number_of_nodes() == 0:
        return pd.DataFrame(columns=["location_id", "community_id"])

    if hasattr(nx.community, "louvain_communities"):
        communities = nx.community.louvain_communities(graph, weight="weight", seed=42)
    else:  # pragma: no cover - fallback for older networkx
        communities = list(nx.community.greedy_modularity_communities(graph, weight="weight"))

    rows = []
    for community_id, community in enumerate(communities):
        for node in community:
            rows.append({"location_id": int(node), "community_id": community_id})

    return pd.DataFrame(rows).sort_values(["community_id", "location_id"])

