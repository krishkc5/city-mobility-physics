"""Project configuration, paths, and column conventions."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
EXTERNAL_DIR = DATA_DIR / "external"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"
TABLES_DIR = OUTPUT_DIR / "tables"
ANIMATIONS_DIR = OUTPUT_DIR / "animations"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

TLC_TRIPDATA_BASE_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data"
TAXI_ZONE_LOOKUP_URL = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv"
TAXI_ZONE_GEOMETRY_URL = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip"

DEFAULT_ZONE_LOOKUP_PATH = EXTERNAL_DIR / "taxi_zone_lookup.csv"
DEFAULT_ZONE_GEOMETRY_PATH = EXTERNAL_DIR / "taxi_zones.zip"
DEFAULT_TRIP_GLOB = "yellow_tripdata_*.parquet"
DEFAULT_FIGURE_DPI = 220
DEFAULT_PROJECTED_CRS = "EPSG:2263"
DEFAULT_GEOGRAPHIC_CRS = "EPSG:4326"

ESSENTIAL_CANONICAL_COLUMNS = [
    "pickup_datetime",
    "dropoff_datetime",
    "pu_location_id",
    "do_location_id",
    "trip_distance",
]

OPTIONAL_TRIP_COLUMNS = [
    "vendor_id",
    "passenger_count",
    "fare_amount",
    "total_amount",
    "payment_type",
    "rate_code_id",
    "store_and_fwd_flag",
    "extra",
    "mta_tax",
    "tip_amount",
    "tolls_amount",
    "improvement_surcharge",
    "congestion_surcharge",
    "airport_fee",
]

CANONICAL_COLUMN_ALIASES = {
    "vendor_id": ["VendorID", "vendor_id"],
    "pickup_datetime": ["tpep_pickup_datetime", "pickup_datetime", "lpep_pickup_datetime"],
    "dropoff_datetime": ["tpep_dropoff_datetime", "dropoff_datetime", "lpep_dropoff_datetime"],
    "passenger_count": ["passenger_count"],
    "trip_distance": ["trip_distance"],
    "rate_code_id": ["RatecodeID", "rate_code_id"],
    "store_and_fwd_flag": ["store_and_fwd_flag"],
    "pu_location_id": ["PULocationID", "pu_location_id", "pickup_location_id"],
    "do_location_id": ["DOLocationID", "do_location_id", "dropoff_location_id"],
    "payment_type": ["payment_type"],
    "fare_amount": ["fare_amount"],
    "extra": ["extra"],
    "mta_tax": ["mta_tax"],
    "tip_amount": ["tip_amount"],
    "tolls_amount": ["tolls_amount"],
    "improvement_surcharge": ["improvement_surcharge"],
    "total_amount": ["total_amount"],
    "congestion_surcharge": ["congestion_surcharge"],
    "airport_fee": ["airport_fee"],
}

ZONE_COLUMN_ALIASES = {
    "location_id": ["LocationID", "location_id", "OBJECTID"],
    "borough": ["Borough", "borough"],
    "zone": ["Zone", "zone"],
    "service_zone": ["service_zone", "service_zone ", "service_zone_name", "Service Zone"],
}

DAY_NAME_ORDER = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]


@dataclass(slots=True)
class CleaningConfig:
    """Configurable thresholds for TLC trip cleaning."""

    essential_columns: list[str] = field(default_factory=lambda: ESSENTIAL_CANONICAL_COLUMNS.copy())
    min_trip_distance_miles: float = 0.01
    max_trip_distance_miles: float = 80.0
    min_trip_duration_minutes: float = 1.0
    max_trip_duration_minutes: float = 240.0
    enforce_positive_fares: bool = False


def ensure_project_dirs() -> None:
    """Create the standard project directory tree if it does not exist."""

    for path in [
        RAW_DIR,
        PROCESSED_DIR,
        EXTERNAL_DIR,
        FIGURES_DIR,
        TABLES_DIR,
        ANIMATIONS_DIR,
        NOTEBOOKS_DIR,
    ]:
        path.mkdir(parents=True, exist_ok=True)

