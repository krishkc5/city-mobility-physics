#!/usr/bin/env python
"""Download monthly TLC yellow taxi parquet files and zone assets."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DEFAULT_ZONE_GEOMETRY_PATH, DEFAULT_ZONE_LOOKUP_PATH, ensure_project_dirs
from src.io_utils import download_default_zone_assets, download_tlc_trip_months


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", type=int, required=True, help="Four-digit year for yellow taxi files.")
    parser.add_argument(
        "--months",
        type=int,
        nargs="+",
        required=True,
        help="One or more month numbers, for example: --months 1 2 3",
    )
    parser.add_argument(
        "--download-zones",
        action="store_true",
        help="Also download the TLC taxi zone lookup CSV and geometry zip.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing files if present.")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    ensure_project_dirs()

    trip_paths = download_tlc_trip_months(args.year, args.months, overwrite=args.overwrite)
    print("Downloaded trip files:")
    for path in trip_paths:
        print(f"  - {path.relative_to(PROJECT_ROOT)}")

    if args.download_zones:
        assets = download_default_zone_assets(overwrite=args.overwrite)
        print("\nDownloaded zone assets:")
        print(f"  - {Path(assets['lookup']).relative_to(PROJECT_ROOT)}")
        print(f"  - {Path(assets['geometry']).relative_to(PROJECT_ROOT)}")
    else:
        print("\nZone assets not requested.")
        print(f"Expected lookup path: {DEFAULT_ZONE_LOOKUP_PATH.relative_to(PROJECT_ROOT)}")
        print(f"Expected geometry path: {DEFAULT_ZONE_GEOMETRY_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()

