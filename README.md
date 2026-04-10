# city_mobility_physics

`city_mobility_physics` models NYC yellow taxi activity as a driven spatiotemporal flow system rather than a flat trip table. The project treats pickup intensity as a density field over taxi zones, origin-destination traffic as a directed flow field, centroid displacement as a velocity-like vector field, and the mismatch between changing density and net inflow as an empirical continuity-style residual.

The result is an analysis pipeline that moves from raw TLC parquet files to cleaned tables, reusable geospatial features, network statistics, and insightful figures. The framing is intentionally systems-oriented:

> NYC taxi mobility behaves like a dynamic urban transport medium with structured density, directional transport, and time-dependent source-sink behavior.

## Why This Is Interesting

Massive trip data often gets reduced to generic EDA: busiest hour, busiest borough, top fares. This project aims higher. It asks whether millions of individual taxi trips exhibit coherent macroscopic structure:

- When does the city move?
- Where does demand condense?
- How does directed flow reorganize across the day?
- Which zones behave like sources, sinks, hubs, or channels?
- How close can a discrete continuity approximation get on real urban mobility data?

That framing connects data science, geospatial analysis, network analysis, and physics-inspired interpretation in one coherent story.

## Dataset Assumptions

This repository is built for NYC TLC yellow taxi parquet files such as:

- `data/raw/yellow_tripdata_2023-01.parquet`

The loader expects columns aligned with the published TLC yellow taxi schema, including:

- `tpep_pickup_datetime`
- `tpep_dropoff_datetime`
- `PULocationID`
- `DOLocationID`
- `trip_distance`
- `fare_amount`
- `passenger_count`

The project does **not** assume raw latitude/longitude fields exist in yellow taxi parquet files. Spatial enrichment is done through TLC taxi zones:

- Zone lookup CSV: `taxi_zone_lookup.csv`
- Zone polygons: `taxi_zones.zip`

The included downloader pulls these assets from the same TLC-hosted CloudFront distribution used for trip data.

## Physics Framing

The project works with four complementary objects:

1. Density field `rho(z, t)`
   Pickup count in zone `z` during time bin `t`.
2. Flow field `F(i, j, t)`
   Directed trip count from origin zone `i` to destination zone `j` during time bin `t`.
3. Velocity-like field
   Mean centroid displacement vectors aggregated by origin zone and time bin.
4. Continuity-style balance
   A discrete approximation of
   `delta rho(z, t) + divergence(flow) ~= source_sink(z, t)`

The continuity analysis is empirical rather than doctrinaire. It uses:

- `delta_rho(z, t) = rho(z, t + 1) - rho(z, t)`
- `net_flow(z, t) = inbound(z, t) - outbound(z, t)`
- `residual(z, t) = delta_rho(z, t) - alpha * net_flow(z, t)`

where `alpha` is estimated from the data when not supplied manually. The residual is interpreted as exogenous forcing, measurement mismatch, or genuinely non-conservative urban behavior.

## Methods

### 1. Data ingestion and cleaning

- Load one parquet file or many monthly files
- Normalize column names into a canonical schema
- Remove null essential fields
- Remove invalid timestamps and impossible intervals
- Filter non-positive or implausible trip distances
- Filter absurd trip durations
- Save a rule-by-rule cleaning report

### 2. Temporal structure

- Hourly citywide demand
- Day-of-week by hour heatmap
- Weekday vs weekend demand profile
- Borough-level demand over time

### 3. Density field

- Zone-by-time pickup density matrices
- Normalized zone density shares
- Concentration metrics: entropy, HHI, Gini
- Persistent high-density zone ranking
- Animated zone-level demand over a full day

### 4. Directed flow field

- Origin-destination flow tables
- Weighted adjacency matrices
- Top flow corridors
- Inbound vs outbound totals
- Morning-evening directional asymmetry

### 5. Velocity-like field

- Trip displacement vectors computed from zone centroids
- Mean origin-zone displacement vectors by time bin
- Quiver plots over taxi zone geometry

### 6. Continuity and network analysis

- Discrete continuity approximation at the zone level
- Residual-based source and sink scoring
- Network centrality, hub scores, betweenness, communities

## Key Figures

The pipeline exports a portfolio set of visuals to `outputs/figures/` and `outputs/animations/`, including:

- Day-of-week by hour demand heatmap
- Pickup density choropleth by taxi zone
- Animated one-day pickup density
- Top mobility corridors map
- Morning vs evening net flow comparison
- Average displacement vector field
- Zone source-sink score map
- Flow adjacency heatmap
- Borough demand time series
- Four-panel summary dashboard

## Main Findings This Framework Is Built To Surface

The analysis is designed to reveal the following kinds of structure in a first-month run:

- Demand concentrates into predictable weekday and weekend temporal regimes rather than behaving like white noise.
- High-density activity persists in a relatively small set of zones, producing measurable concentration and low-entropy intervals.
- Flow is strongly directional and asymmetric, with commuting windows producing different corridor structure than leisure-heavy periods.
- Some zones behave approximately conservatively under the continuity approximation, while others act as persistent effective sources or sinks.
- A small subset of zones emerges as network hubs and transport channels linking much larger sections of the city.

## Limitations

- Taxi zones are coarse spatial units; within-zone movement is unresolved.
- Pickup density is a demand proxy, not a direct stock of vehicles or passengers.
- Continuity-style balance is an empirical approximation, not a first-principles conservation law.
- Centroid displacement compresses full route geometry into origin-destination vectors.
- A single month captures daily and weekly structure well, but not full annual seasonality.

## How To Run

### 1. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Add raw trip parquet files

One sample file is already expected at:

```text
data/raw/yellow_tripdata_2023-01.parquet
```

To download more months and zone assets:

```bash
python scripts/download_tlc_data.py --year 2023 --months 2 3 4 --download-zones
```

### 3. Run the full pipeline

```bash
python scripts/run_pipeline.py --download-zones
```

This will:

- clean and enrich trips
- save processed parquet and CSV tables
- generate the main figures
- create an animated density HTML export for one full day

### 4. Open the notebooks in VS Code

The notebooks are organized as a guided research narrative:

- `01_data_audit.ipynb`
- `02_temporal_patterns.ipynb`
- `03_density_field.ipynb`
- `04_flow_field.ipynb`
- `05_continuity_analysis.ipynb`
- `06_portfolio_visuals.ipynb`

## Project Structure

```text
city_mobility_physics/
  README.md
  requirements.txt
  .gitignore
  data/
    raw/
    processed/
    external/
  notebooks/
    01_data_audit.ipynb
    02_temporal_patterns.ipynb
    03_density_field.ipynb
    04_flow_field.ipynb
    05_continuity_analysis.ipynb
    06_portfolio_visuals.ipynb
  scripts/
    download_tlc_data.py
    run_pipeline.py
  src/
    __init__.py
    config.py
    io_utils.py
    clean.py
    features.py
    density.py
    flow.py
    physics.py
    viz.py
    metrics.py
  outputs/
    figures/
    tables/
    animations/
```

## Project Summary

I modeled NYC taxi mobility as a spatiotemporal density and flow system, extracted structured transport behavior from millions of trips, and built a continuity-inspired analysis of urban movement.
