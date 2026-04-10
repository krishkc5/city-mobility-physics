"""Data access, download helpers, and zone asset loading."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Iterable, Sequence
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd
import pyarrow.parquet as pq

try:
    import geopandas as gpd
except ImportError:  # pragma: no cover - optional until dependencies are installed
    gpd = None

from .config import (
    CANONICAL_COLUMN_ALIASES,
    DEFAULT_GEOGRAPHIC_CRS,
    DEFAULT_PROJECTED_CRS,
    DEFAULT_TRIP_GLOB,
    DEFAULT_ZONE_GEOMETRY_PATH,
    DEFAULT_ZONE_LOOKUP_PATH,
    EXTERNAL_DIR,
    PROCESSED_DIR,
    RAW_DIR,
    TAXI_ZONE_GEOMETRY_URL,
    TAXI_ZONE_LOOKUP_URL,
    TLC_TRIPDATA_BASE_URL,
    ZONE_COLUMN_ALIASES,
    ensure_project_dirs,
)


def list_raw_parquet_files(pattern: str = DEFAULT_TRIP_GLOB, raw_dir: Path = RAW_DIR) -> list[Path]:
    """Return sorted raw trip parquet paths matching the given pattern."""

    return sorted(raw_dir.glob(pattern))


def download_file(url: str, output_path: Path, overwrite: bool = False) -> Path:
    """Download a file to disk using standard library tooling."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and not overwrite:
        return output_path

    with urlopen(url) as response, output_path.open("wb") as handle:  # noqa: S310
        shutil.copyfileobj(response, handle)

    return output_path


def download_tlc_trip_months(
    year: int,
    months: Iterable[int],
    output_dir: Path = RAW_DIR,
    overwrite: bool = False,
) -> list[Path]:
    """Download one or more monthly yellow taxi parquet files from TLC storage."""

    ensure_project_dirs()
    saved_paths: list[Path] = []

    for month in months:
        if not 1 <= month <= 12:
            raise ValueError(f"Month must be between 1 and 12, got {month}.")

        filename = f"yellow_tripdata_{year}-{month:02d}.parquet"
        url = f"{TLC_TRIPDATA_BASE_URL}/{filename}"
        saved_paths.append(download_file(url, output_dir / filename, overwrite=overwrite))

    return saved_paths


def download_default_zone_assets(
    external_dir: Path = EXTERNAL_DIR,
    overwrite: bool = False,
) -> dict[str, Path]:
    """Download the standard TLC taxi zone lookup and geometry assets."""

    ensure_project_dirs()
    lookup_path = external_dir / DEFAULT_ZONE_LOOKUP_PATH.name
    geometry_path = external_dir / DEFAULT_ZONE_GEOMETRY_PATH.name

    return {
        "lookup": download_file(TAXI_ZONE_LOOKUP_URL, lookup_path, overwrite=overwrite),
        "geometry": download_file(TAXI_ZONE_GEOMETRY_URL, geometry_path, overwrite=overwrite),
    }


def _build_rename_map(columns: Sequence[str], aliases: dict[str, list[str]]) -> dict[str, str]:
    """Map present columns to canonical names using a case-insensitive alias table."""

    available = {column.casefold(): column for column in columns}
    rename_map: dict[str, str] = {}

    for canonical_name, alias_list in aliases.items():
        for alias in alias_list:
            actual = available.get(alias.casefold())
            if actual:
                rename_map[actual] = canonical_name
                break

    return rename_map


def normalize_trip_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Rename trip columns into the canonical project schema."""

    rename_map = _build_rename_map(frame.columns, CANONICAL_COLUMN_ALIASES)
    return frame.rename(columns=rename_map)


def normalize_zone_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Rename zone metadata columns into the canonical project schema."""

    rename_map = _build_rename_map(frame.columns, ZONE_COLUMN_ALIASES)
    return frame.rename(columns=rename_map)


def _resolve_actual_trip_columns(path: Path, canonical_columns: Sequence[str] | None = None) -> list[str]:
    """Resolve canonical trip column names to the actual parquet schema for a single file."""

    schema_columns = pq.ParquetFile(path).schema.names
    rename_map = _build_rename_map(schema_columns, CANONICAL_COLUMN_ALIASES)
    canonical_to_actual = {canonical: actual for actual, canonical in rename_map.items()}

    requested = list(canonical_columns or CANONICAL_COLUMN_ALIASES)
    resolved = [canonical_to_actual[name] for name in requested if name in canonical_to_actual]
    return list(dict.fromkeys(resolved))


def load_raw_trips(
    paths: str | Path | Iterable[str | Path] | None = None,
    columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Load one or more raw TLC parquet files into a single normalized DataFrame."""

    ensure_project_dirs()
    if paths is None:
        resolved_paths = list_raw_parquet_files()
    elif isinstance(paths, (str, Path)):
        resolved_paths = [Path(paths)]
    else:
        resolved_paths = [Path(path) for path in paths]

    if not resolved_paths:
        raise FileNotFoundError("No raw parquet files were found.")

    loaded_frames: list[pd.DataFrame] = []

    for path in resolved_paths:
        actual_columns = _resolve_actual_trip_columns(path, columns)
        frame = pd.read_parquet(path, columns=actual_columns or None)
        frame = normalize_trip_columns(frame)
        frame["source_file"] = path.name
        loaded_frames.append(frame)

    return pd.concat(loaded_frames, ignore_index=True)


def load_zone_lookup(lookup_path: Path | None = None) -> pd.DataFrame:
    """Load taxi zone metadata from a CSV or parquet file."""

    path = Path(lookup_path or DEFAULT_ZONE_LOOKUP_PATH)
    if not path.exists():
        raise FileNotFoundError(
            f"Zone lookup file not found at {path}. Download it with scripts/download_tlc_data.py --download-zones."
        )

    if path.suffix.lower() == ".parquet":
        frame = pd.read_parquet(path)
    else:
        frame = pd.read_csv(path)

    frame = normalize_zone_columns(frame)
    return frame


def load_zone_geometries(geometry_path: Path | None = None):
    """Load taxi zone polygon geometries from shapefile-compatible assets."""

    if gpd is None:
        raise ImportError("geopandas is required to load taxi zone geometries.")

    path = Path(geometry_path or DEFAULT_ZONE_GEOMETRY_PATH)
    if not path.exists():
        raise FileNotFoundError(
            f"Zone geometry file not found at {path}. Download it with scripts/download_tlc_data.py --download-zones."
        )

    suffix = path.suffix.lower()
    if suffix == ".parquet":
        zone_gdf = gpd.read_parquet(path)
    elif suffix == ".zip":
        with ZipFile(path) as archive:
            shapefiles = [name for name in archive.namelist() if name.lower().endswith(".shp")]
        if not shapefiles:
            raise FileNotFoundError(f"No shapefile was found inside {path}.")
        zone_gdf = gpd.read_file(f"zip://{path}!{shapefiles[0]}")
    else:
        zone_gdf = gpd.read_file(path)

    zone_gdf = normalize_zone_columns(zone_gdf)
    return zone_gdf


def prepare_zone_geodata(
    lookup_path: Path | None = None,
    geometry_path: Path | None = None,
    projected_crs: str = DEFAULT_PROJECTED_CRS,
    geographic_crs: str = DEFAULT_GEOGRAPHIC_CRS,
):
    """Build a taxi zone GeoDataFrame with metadata and centroid coordinates."""

    if gpd is None:
        raise ImportError("geopandas is required to prepare taxi zone geodata.")

    geometry_gdf = load_zone_geometries(geometry_path)
    lookup_df = load_zone_lookup(lookup_path)

    if "location_id" not in geometry_gdf.columns:
        raise ValueError("Zone geometries must include a location_id column after normalization.")

    if geometry_gdf.crs is None:
        geometry_gdf = geometry_gdf.set_crs(projected_crs, allow_override=True)

    projected = geometry_gdf.to_crs(projected_crs)
    centroid_points = projected.geometry.centroid
    centroid_geo = gpd.GeoSeries(centroid_points, crs=projected_crs).to_crs(geographic_crs)

    geometry_gdf = geometry_gdf.to_crs(geographic_crs).merge(
        lookup_df[["location_id", "borough", "zone", "service_zone"]].drop_duplicates("location_id"),
        on="location_id",
        how="left",
        suffixes=("_geometry", "_lookup"),
    )
    for column in ["borough", "zone"]:
        geometry_col = f"{column}_geometry"
        lookup_col = f"{column}_lookup"
        if geometry_col in geometry_gdf.columns or lookup_col in geometry_gdf.columns:
            geometry_gdf[column] = geometry_gdf.get(geometry_col).combine_first(geometry_gdf.get(lookup_col))
            geometry_gdf = geometry_gdf.drop(columns=[c for c in [geometry_col, lookup_col] if c in geometry_gdf.columns])
    geometry_gdf["centroid_x"] = centroid_points.x
    geometry_gdf["centroid_y"] = centroid_points.y
    geometry_gdf["centroid_lon"] = centroid_geo.x
    geometry_gdf["centroid_lat"] = centroid_geo.y

    return geometry_gdf


def save_table(frame: pd.DataFrame, output_path: Path, index: bool = False) -> Path:
    """Persist a pandas DataFrame to CSV, parquet, or JSON."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = output_path.suffix.lower()

    if suffix == ".csv":
        frame.to_csv(output_path, index=index)
    elif suffix == ".parquet":
        frame.to_parquet(output_path, index=index)
    elif suffix == ".json":
        output_path.write_text(frame.to_json(orient="records", indent=2))
    else:
        raise ValueError(f"Unsupported output format for {output_path}.")

    return output_path


def save_geojson(zone_gdf, output_path: Path) -> Path:
    """Persist a GeoDataFrame to GeoJSON."""

    if gpd is None:
        raise ImportError("geopandas is required to save GeoJSON outputs.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(json.loads(zone_gdf.to_json())))
    return output_path
