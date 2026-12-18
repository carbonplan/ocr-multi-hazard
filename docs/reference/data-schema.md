# Data schema

Open Climate Risk (OCR) produces two primary types of output data: **raster (tensor) datasets** and **vector (polygon) datasets**. This page documents the structure, variables, and schema of both output types.

## Overview

```mermaid
%%{init: {'theme':'neutral', 'themeVariables': {'primaryColor':'#2563eb','primaryTextColor':'#1f2937','primaryBorderColor':'#3b82f6','lineColor':'#6b7280','secondaryColor':'#7c3aed','tertiaryColor':'#10b981','background':'#ffffff','mainBkg':'#f3f4f6','secondBkg':'#e5e7eb','tertiaryBkg':'#d1d5db','primaryTextColor':'#111827','lineColor':'#6b7280','textColor':'#374151','mainContrastColor':'#1f2937','darkMode':false}}}%%
graph TB
    %% Input Data Sources
    subgraph Inputs["<b>Input Data Sources</b>"]
        USFS[USFS Fire Risk<br/>Scott et al. 2024<br/>Riley et al. 2025]
        CONUS[CONUS404 Climate<br/>Rasmussen et al. 2023]
        Buildings[Overture Maps<br/>Building Footprints]
    end

    %% Processing Pipeline
    subgraph Pipeline["<b>OCR Processing Pipeline</b>"]
        ProcessRegion[Process Region<br/>Wind-Adjusted Risk Calculation]
        WindCalc[Wind Direction<br/>Distribution]
        Sample[Sample Risk Values<br/>at Building Locations]
    end

    %% Raster Outputs
    subgraph RasterOutputs["<b>Raster Datasets (30m resolution)</b>"]
        RiskLayers["<b>Fire Risk Variables</b><br/>• rps_2011, rps_2047<br/>• bp_2011, bp_2047<br/>• Reference: rps_scott, crps_scott<br/>• Reference: bp_2011_riley, bp_2047_riley"]
        WindDist["<b>Wind Distribution</b><br/>• wind_direction_distribution<br/>• 8 cardinal/ordinal directions<br/>• Derived from CONUS404"]
    end

    %% Vector Outputs
    subgraph VectorOutputs["<b>Vector Datasets (polygon)</b>"]
        BuildingRisk["<b>Building-Level Risk</b><br/>• Same variables as raster<br/>• Sampled at building centroids<br/>• CONUS-wide coverage<br/>"]
    end

    %% Storage Formats
    subgraph Storage["<b>Storage Formats</b>"]
        Icechunk[("<b>Icechunk</b><br/>Zarr-based<br/>S3-backed<br/>Versioned")]
        GeoParquet[("<b>GeoParquet</b><br/>Hive-partitioned")]
    end

    %% Data Flow
    USFS --> ProcessRegion
    CONUS --> ProcessRegion
    CONUS --> WindCalc
    Buildings --> Sample

    ProcessRegion --> RiskLayers
    WindCalc --> WindDist
    ProcessRegion --> Sample

    RiskLayers --> Icechunk
    WindDist --> Icechunk
    Sample --> BuildingRisk
    BuildingRisk --> GeoParquet

    %% Styling
    classDef input fill:#e0f2fe,stroke:#0284c7,stroke-width:2px,color:#075985
    classDef process fill:#ede9fe,stroke:#7c3aed,stroke-width:2px,color:#5b21b6
    classDef raster fill:#fef3c7,stroke:#f59e0b,stroke-width:2px,color:#92400e
    classDef vector fill:#dcfce7,stroke:#22c55e,stroke-width:2px,color:#166534
    classDef storage fill:#fce7f3,stroke:#ec4899,stroke-width:2px,color:#9f1239

    class USFS,CONUS,Buildings input
    class ProcessRegion,WindCalc,Sample process
    class RiskLayers,WindDist raster
    class BuildingRisk vector
    class Icechunk,GeoParquet storage
```

## Raster (tensor) datasets

Raster datasets are gridded geospatial layers stored in the Icechunk format. Fire's are at 30m resolution in EPSG:4326 (WGS84), organized by region; [flood](#flood-risk-variables) and [hurricane](#hurricane-risk-variables) are below.

### Fire spatial characteristics

| Property           | Value                  |
| ------------------ | ---------------------- |
| **Resolution**     | 30m (~0.00028 degrees) |
| **Projection**     | EPSG:4326 (WGS84)      |
| **Extent**         | CONUS                  |
| **Chunking**       | Regional chunks        |
| **Storage Format** | Icechunk (Zarr-based)  |

### Fire risk variables

The primary output dataset contains the following variables. To support transparency we also include previously published datasests we used as inputs or for comparison. For clarity, we append a `variable_{name}` modifier to any variable name describing previously-published data. We are the authors of any data without a `_{name}` modifier.

#### Core risk variables

| Variable   | Type    | Units         | Description                                                                                                           |
| ---------- | ------- | ------------- | --------------------------------------------------------------------------------------------------------------------- |
| `rps_2011` | float32 | %             | Annual relative risk to potential structures (RPS) for ~2011 climate conditions. Calculated as `bp_2011 × crps_scott` |
| `rps_2047` | float32 | %             | Annual risk to potential structures (RPS) for ~2047 climate conditions. Calculated as `bp_2047 × crps_scott`          |
| `bp_2011`  | float32 | dimensionless | Annual burn probability for ~2011 climate conditions                                                                  |
| `bp_2047`  | float32 | dimensionless | Annual burn probability for ~2047 climate conditions                                                                  |

#### Reference variables (data from USFS and Wildfire Risk to Communities project)

| Variable        | Type    | Units         | Description                                                               |
| --------------- | ------- | ------------- | ------------------------------------------------------------------------- |
| `rps_scott`     | float32 | %             | Annual risk to potential structures from Scott et al., (2024)             |
| `crps_scott`    | float32 | %             | Conditional risk to potential structures (cRPS) from Scott et al., (2024) |
| `bp_2011_riley` | float32 | dimensionless | Burn probability for ~2011 from Riley et al. (2025) (RDS-2025-0006)       |
| `bp_2047_riley` | float32 | dimensionless | Burn probability for ~2047 from Riley et al. (2025)                       |

#### Coordinate variables

| Variable    | Type    | Description                          |
| ----------- | ------- | ------------------------------------ |
| `latitude`  | float64 | Latitude in decimal degrees (WGS84)  |
| `longitude` | float64 | Longitude in decimal degrees (WGS84) |

### Wind direction distribution dataset

A separate dataset provides the statistical distribution of wind directions during fire-weather conditions:

| Variable                      | Type    | Dimensions                            | Description                                                                                                            |
| ----------------------------- | ------- | ------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| `wind_direction_distribution` | float32 | (latitude, longitude, wind_direction) | Fraction of fire-weather hours coming from each of 8 cardinal/ordinal directions derived from Rasmussen et al., (2023) |

**Wind direction dimension:**
The `wind_direction` coordinate contains 8 direction labels: `['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW']`

**Properties:**

- Values sum to 1.0 for all pixels (normalized probability distribution)
- Derived from CONUS404 data (Rasmussen et al, 2023) using 99th percentile Fosberg Fire Weather Index (FFWI) as threshold

(flood-risk-variables)=

### Flood risk variables

Flood risk is CarbonPlan's refit of the USGS Flood Damage Probability (FDP) model ([USGS data release](https://doi.org/10.5066/P954TTQN)), one random forest per HUC-2 watershed, mosaicked into one store. The [flood methods overview](../methods/flood-risk/overview.md) describes the model.

| Property           | Value                                               |
| ------------------ | --------------------------------------------------- |
| **Resolution**     | 100m                                                |
| **Projection**     | EPSG:5070 (NAD83 / CONUS Albers)                    |
| **Extent**         | CONUS (HUC-2 watersheds 01–18)                      |
| **Storage Format** | Icechunk (Zarr-based), `output/flood/v{version}/store.icechunk` |

#### Groups

| Group       | Contents                                                                                                      |
| ----------- | ------------------------------------------------------------------------------------------------------------- |
| `0`         | Full-resolution variables, chunked for map tiles                                                              |
| `1` ... `N` | The same variables averaged 2× per level for the map; `dominant_driver` is recomputed from each level's `contribution` |
| `point`     | Every variable at full resolution in one array, chunked for reading one location                             |

#### Core risk variables

`fdp`, `fdp_se` and `contribution` are stored as int16 with `scale_factor` 1e-4 and `_FillValue` -32768; xarray decodes them to floats with NaN.

| Variable          | Type  | Dimensions     | Units         | Description                                                                                                                 |
| ----------------- | ----- | -------------- | ------------- | --------------------------------------------------------------------------------------------------------------------------- |
| `fdp`             | int16 | (y, x)         | dimensionless | Probability of flood damage                                                                                                 |
| `fdp_se`          | int16 | (y, x)         | dimensionless | Standard error of `fdp` (infinitesimal jackknife)                                                                           |
| `contribution`    | int16 | (driver, y, x) | dimensionless | Change in `fdp` credited to each driver (Saabas attribution). Per cell, the watershed's baseline + the sum over drivers = `fdp` |
| `dominant_driver` | uint8 | (y, x)         | -             | Index of the driver with the largest `contribution`; 255 where missing                                                      |

(drivers)=

#### Drivers

The `driver` coordinate indexes the model's predictors; its `flag_meanings` attribute and the group's `drivers` attribute name them in order.

| Index | Name         | Description                    |
| ----- | ------------ | ------------------------------ |
| 0     | `floodplain` | Within the 100-year floodplain |
| 1     | `distwater`  | Distance to stream             |
| 2     | `elevation`  | Elevation                      |
| 3     | `hand`       | Height above nearest drainage  |
| 4     | `nlcd`       | Land cover                     |
| 5     | `pcurv`      | Profile curvature              |
| 6     | `hydric`     | Hydric soils                   |
| 7     | `twi`        | Topographic wetness index      |
| 8     | `channel`    | Channelization                 |
| 9     | `roads`      | Road density                   |
| 10    | `m3dp`       | Maximum 3-day precipitation    |

#### Point group

| Variable | Type  | Dimensions    | Description                                                                                                                   |
| -------- | ----- | ------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| `values` | int16 | (layer, y, x) | `fdp`, `fdp_se`, then `contribution_{driver}` for each driver, packed as above; the `layer` coordinate's `flag_meanings` names them |

Chunks are 13 × 32 × 32, so reading every value at one location fetches a single ~26 KB chunk.

#### Group attributes

| Attribute     | Description                                                      |
| ------------- | ---------------------------------------------------------------- |
| `drivers`     | Driver names, in `driver` order                                  |
| `baselines`   | Each watershed's baseline probability, keyed by HUC-2 code       |
| `hucs`        | Watersheds in the store                                          |
| `run`         | Model run, e.g. `noaa-200612-202512` (NOAA reports, Dec 2006–Dec 2025) |
| `attribution` | Attribution method                                               |
| `software`    | Each watershed's R and R package versions, keyed by HUC-2 code   |
| `models`      | Each watershed's forest, as the S3 ETag of its `rf.rds`, keyed by HUC-2 code |

(hurricane-risk-variables)=

### Hurricane risk variables

Hurricane risk applies the Eberenz et al. (2021) NA2 impact function to the CHAZ tropical-cyclone wind hazard maps of Meiler et al. (2026) (`input/hurricane/meiler-et-al-2026/wind-hazard.icechunk`), for ERA5 (`2000`: 1981–2019) and the six-GCM median of one scenario and humidity variant (`2050`: 2041–2060, `2090`: 2081–2100; default `ssp370`, `CRH`).

| Property           | Value                                                               |
| ------------------ | ------------------------------------------------------------------- |
| **Resolution**     | 1/24° (~4.5 km; GCM 1/12° cells nested cleanly, ERA5 1/20° raster nearest-sampled) |
| **Projection**     | EPSG:4326 (WGS84)                                                   |
| **Extent**         | CONUS (cells touching the TIGER nation outline)                     |
| **Storage Format** | Icechunk (Zarr-based), `output/hurricane/v{version}/store.icechunk` |

#### Groups

| Group       | Contents                                                                              |
| ----------- | ------------------------------------------------------------------------------------- |
| `0`         | Full-resolution variables, chunked for map tiles (one return period per chunk)        |
| `1` ... `N` | The same variables averaged 2× per level for the map                                  |
| `point`     | All 75 layers at full resolution in one array, chunked for reading one click location |

#### Core risk variables

One set per period `P` in `2000` (ERA5 1981–2019), `2050` (2041–2060), and `2090` (2081–2100). The `return_period` coordinate is `[10, 25, 50, 100, 250, 1000]` years.

| Variable         | Type    | Dimensions                  | Units  | Description                                                                   |
| ---------------- | ------- | --------------------------- | ------ | ----------------------------------------------------------------------------- |
| `ead_{P}`        | float32 | (lat, lon)                  | yr⁻¹   | Expected annual damage at unit exposure (fraction of asset value per year)    |
| `ead_lower_{P}`  | float32 | (lat, lon)                  | yr⁻¹   | Expected annual damage with `v_half` at its 75th percentile (lower damage)    |
| `ead_upper_{P}`  | float32 | (lat, lon)                  | yr⁻¹   | Expected annual damage with `v_half` at its 25th percentile (higher damage)   |
| `wind_speed_{P}` | float32 | (return_period, lat, lon)   | m s⁻¹  | 1-min sustained 10-m wind speed at each return period                         |

#### Point group

| Variable | Type    | Dimensions        | Description                                                                                                                                                                     |
| -------- | ------- | ----------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `values` | float32 | (layer, lat, lon) | All 75 layers across the three periods: `ead*`, `rp_exceed_{33,50}_{P}`, `wind_speed_{P}_{T}`, `damage_fraction_{P}_{T}`, and (for `2050`/`2090`) GCM `wind_speed_{lower,upper}_{P}_{T}`; named by `layer`'s `flag_meanings` |

Chunks are 75 × 16 × 16, so reading every layer at one location fetches a single ~77 KB chunk.

#### Group attributes

| Attribute                     | Description                                                          |
| ----------------------------- | -------------------------------------------------------------------- |
| `scenario`, `variant`         | CMIP6 scenario and CHAZ humidity variant for `2050` and `2090`       |
| `periods`                     | Source description per period (`2000`, `2050`, `2090`)               |
| `impact_function`             | Impact function reference and evaluation convention                  |
| `v_thresh`, `v_half*`         | NA2 sigmoid parameters (`v_half`, `v_half_lower`, `v_half_upper`)    |
| `ead_convention`, `wind_cap`  | Return-period integration grid and upper wind cap (90 m/s)           |
| `source`, `source_version`    | Dryad DOI and dataset version of the raw CHAZ maps                   |
| `input_store`, `input_snapshot` | Input icechunk URI and snapshot id read by `score`                 |
| `mask`                        | CONUS TIGER nation outline mask description                          |

### Fire data processing flow

```mermaid
%%{init: {'theme':'neutral', 'themeVariables': {'primaryColor':'#2563eb','primaryTextColor':'#1f2937','primaryBorderColor':'#3b82f6','lineColor':'#6b7280','secondaryColor':'#7c3aed','tertiaryColor':'#10b981','background':'#ffffff','mainBkg':'#f3f4f6','secondBkg':'#e5e7eb','tertiaryBkg':'#d1d5db','primaryTextColor':'#111827','lineColor':'#6b7280','textColor':'#374151','mainContrastColor':'#1f2937','darkMode':false}}}%%
flowchart LR
    %% Input Data
    subgraph Inputs["<b>Input Data</b>"]
        BP_Riley["<b>Riley et al. (2025)</b><br/>Burn Probability<br/>• bp_2011_riley<br/>• bp_2047_riley"]
        CRPS["<b>Scott et al. (2024)</b><br/>Conditional RPS<br/>• crps_scott"]
        WindDist["<b>CONUS404</b><br/>Wind Distribution<br/>• 8 directions<br/>• Fire-weather hours"]
    end

    %% Processing Steps
    subgraph Processing["<b>Wind-Adjustment Processing</b>"]
        Convolve["<b>Directional Convolution</b><br/>Apply elliptical kernel<br/>for each wind direction<br/>30m resolution"]
        Weight["<b>Weighted Composite</b><br/>Combine 8 directions<br/>using wind frequency<br/>as weights"]
    end

    %% Intermediate Results
    WindAdjBP["<b>Wind-Adjusted BP</b><br/>bp_2011, bp_2047<br/>Accounts for directional<br/>fire spread"]

    %% Final Output
    FinalRPS["<b>Risk to Potential Structures</b><br/>rps_2011, rps_2047<br/>Annual risk [%]<br/>Ready for sampling"]

    %% Data Flow
    BP_Riley --> Convolve
    WindDist --> Weight
    Convolve --> Weight
    Weight --> WindAdjBP
    WindAdjBP --> |"Multiply"| FinalRPS
    CRPS --> |"Multiply"| FinalRPS

    %% Styling
    classDef input fill:#e0f2fe,stroke:#0284c7,stroke-width:2px,color:#075985
    classDef process fill:#ede9fe,stroke:#7c3aed,stroke-width:2px,color:#5b21b6
    classDef intermediate fill:#fef3c7,stroke:#f59e0b,stroke-width:2px,color:#92400e
    classDef output fill:#dcfce7,stroke:#22c55e,stroke-width:2px,color:#166534

    class BP_Riley,CRPS,WindDist input
    class Convolve,Weight process
    class WindAdjBP intermediate
    class FinalRPS output
```

## Vector (polygon) datasets

Vector datasets contain building-level risk samples stored as a consolidated GeoParquet file covering all buildings across CONUS.

### Schema

#### Geometry column

| Column     | Type          | Description                            |
| ---------- | ------------- | -------------------------------------- |
| `geometry` | WKB (Polygon) | Building polygon location in EPSG:4326 |

#### Risk attribute columns

Vector datasets contain the same risk variables as raster datasets, sampled at each building location. Fire:

| Column          | Type    | Description                                                                        |
| --------------- | ------- | ---------------------------------------------------------------------------------- |
| `rps_2011`      | float32 | Annual risk to potential structures for ~2011 at building location                 |
| `rps_2047`      | float32 | Annual risk to potential structures for ~2047 at building location                 |
| `bp_2011`       | float32 | Annual burn probability for ~2011 at building location                             |
| `bp_2047`       | float32 | Annual burn probability for ~2047 at building location                             |
| `rps_scott`     | float32 | Annual risk to potential structures (Scott et al., 2024) at building location      |
| `crps_scott`    | float32 | Conditional risk to potential structures (Scott et al., 2024) at building location |
| `bp_2011_riley` | float32 | Annual burn probability ~2011 (Riley et al, 2025) at building location             |
| `bp_2047_riley` | float32 | Annual burn probability ~2047 (Riley et al, 2025) at building location             |

Flood:

| Column                  | Type    | Description                                                                          |
| ----------------------- | ------- | ------------------------------------------------------------------------------------ |
| `fdp`                   | float32 | Probability of flood damage at building location                                     |
| `fdp_se`                | float32 | Standard error of `fdp` at building location                                         |
| `contribution_{driver}` | float32 | One column per [driver](#drivers): change in `fdp` credited to it at building location |
| `dominant_driver`       | uint8   | Index of the driver with the largest contribution at building location               |

Hurricane (`P` in `2000`, `2050`, `2090`; `T` in `10`, `25`, `50`, `100`, `250`, `1000`):

| Column               | Type    | Description                                                                        |
| -------------------- | ------- | ---------------------------------------------------------------------------------- |
| `ead_{P}`            | float32 | Expected annual damage (yr⁻¹) for period `P` at building location                  |
| `ead_lower_{P}`      | float32 | Expected annual damage lower bound (`v_half` 75th percentile) at building location |
| `ead_upper_{P}`      | float32 | Expected annual damage upper bound (`v_half` 25th percentile) at building location |
| `wind_speed_{P}_{T}` | float32 | 1-min sustained 10-m wind speed (m/s) for period `P` and return period `T` years   |

#### Region column

| Column  | Type   | Description                                                                                  |
| ------- | ------ | -------------------------------------------------------------------------------------------- |
| `GEOID` | string | Census TIGER block holding the building's sampling point; buildings in no CONUS block are dropped |

#### Map columns

The file also carries the columns the web map draws tiles from. `lod` is about 28% of the file,
and `SELECT *` or a read without a column list downloads it, so leave these columns out of analysis
reads: `SELECT * EXCLUDE (bbox, hilbert, lod)` in DuckDB, or `columns=[...]` in GeoPandas. A query can
still filter on `bbox` without selecting it.

| Column    | Type   | Description                                                                                                                            |
| --------- | ------ | -------------------------------------------------------------------------------------------------------------------------------------- |
| `bbox`    | struct | Bounding box covering (float32, rounded outward), with page statistics                                                                 |
| `hilbert` | int64  | Hilbert index of each building's tile, the file's sort order                                                                           |
| `lod`     | struct | Simplified geometry for each overview zoom, with `rps_2011` and `rps_2047` (flood: `fdp`; hurricane: `ead_2000`, `ead_2050`, `ead_2090`) at half precision, in the [geoparquet-lod][lod] packed form |

[lod]: https://github.com/Shane98c/geoparquet-lod

### Storage characteristics

| Property              | Value                                                                          |
| --------------------- | ------------------------------------------------------------------------------ |
| **Format**            | GeoParquet (schema version 1.1.0)                                              |
| **Compression**       | zstd                                                                           |
| **Geometry Encoding** | WKB                                                                            |
| **Spatial Index**     | Covering bounding box (bbox), Hilbert order and a geoparquet-lod spatial index |
| **Coverage**          | CONUS-wide, single consolidated file                                           |
| **Aggregation**       | Consolidated from regional processing via DuckDB and geoparquet-lod            |

### Data quality

- Buildings with NaN values (outside CONUS) are excluded
- Building locations sourced from Overture Maps dataset

### File location

The consolidated building dataset is available at:

```text
output/{risk}/v{version}/vector/buildings.geoparquet
```

This single-file format enables:

- Efficient CONUS-wide spatial queries
- Direct access for analysis tools and workflows
- Simplified data distribution and versioning

## Regional statistics datasets

Regional statistics are published as GeoParquet, one dataset per region level, with each region's full
TIGER geometry. Each region gets `building_count`, plus `{var}_mean`, `{var}_median` and `{var}_missing`
(NULL or NaN count) for every building value except class codes (flood's `dominant_driver`), and `{var}_hist` for the risk's histogram variables.
Buildings roll up from their block `GEOID`, so levels nest. The web map reads its region statistics from these files.

### Layout

```text
output/{risk}/v{version}/vector/regions/
  nation.geoparquet
  states.geoparquet
  counties/state_fips=SS/data.geoparquet
  tracts/state_fips=SS/county_fips=CCC/data.geoparquet
  blocks/state_fips=SS/county_fips=CCC/data.geoparquet
```

Partitions are Hive-style, so a query over a level's glob can filter on `state_fips` and `county_fips` and read
only the matching files:

```sql
SELECT GEOID, building_count, rps_2011_median
FROM read_parquet('output/fire/v{version}/vector/regions/blocks/*/*/data.geoparquet', hive_partitioning = true)
WHERE state_fips = '08' AND county_fips = '013';
```

### Columns

| Column                                         | Type                          | Description                                      |
| ---------------------------------------------- | ----------------------------- | ------------------------------------------------ |
| `GEOID`                                        | string                        | Census GEOID, with leading zeros                 |
| `STUSPS`                                       | string                        | State abbreviation (states only)                 |
| `NAME`                                         | string                        | Region name (nation, states and counties)        |
| `{var}_hist` (e.g. `rps_2011_hist`)            | list&lt;int64&gt;             | Building count per bin: see below                |
| `bbox`                                         | struct                        | Bounding box covering, with page statistics      |
| `geometry`                                     | WKB (Polygon or MultiPolygon) | Full region geometry in EPSG:4269 (NAD83, from TIGER) longitude/latitude |

There are no `longitude` and `latitude` columns; the centroid follows from the geometry.

A hist with bin edges `b` (file metadata `bins`) is `[x = 0, x <= b[0], b[0] < x <= b[1], ..., x > b[-2]]`:
negatives fall in the first nonzero bin and values above `b[-2]` in the last, so it sums to the
non-null count. The last edge `b[-1]` is only a display cap for the last bin's label: values above it
are still counted there (fire's legacy hist dropped them). NaN counts as missing. File metadata also carries `version`, `tiger_vintage` and the
Overture release.

### Storage characteristics

| Property        | Value                                                                                  |
| --------------- | -------------------------------------------------------------------------------------- |
| **Format**      | GeoParquet (schema version 1.1.0)                                                      |
| **Compression** | zstd                                                                                   |
| **Row order**   | GEOID                                                                                  |
| **Indexes**     | Statistics and page indexes on `GEOID` and `bbox`                                      |
| **Pages**       | At most 1 row per page for nation, states and counties, 8 for tracts and 32 for blocks |

## Data validation

### Expected value ranges

| Variable                                        | Expected Range | Notes                                                                                            |
| ----------------------------------------------- | -------------- | ------------------------------------------------------------------------------------------------ |
| Risk to potential structures (RPS)              | [0, 100]       | Annual risk of loss [%] to potential structures. Product of BP and cRPS.                         |
| Conditional risk to potential structures (cRPS) | [0, 100]       | Risk of loss [%] to a hypothetical structure if it were to burn                                  |
| Burn probability (BP)                           | [0, 1]         | Annual likelihood [-] of a pixel burning                                                         |
| Wind Distribution                               | [0, 1]         | Sums to 1.0 per pixel (normalized probability distribution across 8 cardinal/ordinal directions) |
| Flood damage probability (FDP)                  | [0, 1]         | Likelihood [-] that a location has had flood damage                                              |
| FDP standard error                              | >= 0           | No upper bound from the model; the store holds up to 3.2767 and score fails above it             |
| Driver contribution                             | [-1, 1]        | Baseline + contributions = FDP within 1.15e-3 (11 drivers + FDP, each rounded to 1e-4)           |
| Hurricane expected annual damage (EAD)          | [0, 1]         | Annual damage fraction [yr⁻¹]; `ead_lower <= ead <= ead_upper`                                   |
| Hurricane damage fraction                       | [0, 1]         | Event mean damage ratio from the NA2 impact function; non-decreasing with return period          |
| Hurricane wind speed                            | [0, 90)        | 1-min sustained 10-m wind [m/s]; non-decreasing with return period and below `WIND_CAP` (90 m/s) |

### Quality checks

1. **Spatial consistency**: All raster layers share identical coordinate systems and extents
2. **Missing data**: NaN values appear only in unburnable areas (water, urban, etc.)

3. **Normalization**: Wind direction distributions sum to 1.0 (within tolerance of 1e-5) where valid

## Metadata attributes

All datasets include descriptive metadata attributes:

- `description`: Human-readable description of the variable
- `long_name`: Extended variable name
- `units`: Physical units (if applicable)
- `composition`: Method used for compositing (e.g., "weighted")
- `direction_labels`: Cardinal/ordinal direction labels for wind data
- `weights_source`: Source of weights used in calculations

## Access patterns

### Raster data

- **By region**: Query specific regional chunks using latitude/longitude slices
- **Full CONUS**: Access complete dataset via Icechunk storage

### Vector data

- **Full dataset**: Query the consolidated CONUS-wide building dataset
- **Spatial query**: Use bounding box attributes for efficient spatial filtering; the file is in Hilbert order, so a bounding box filter skips most of it
- **Attribute query**: Filter by risk threshold using Parquet predicate pushdown with DuckDB or similar tools
- **Regional subset**: Extract specific areas using spatial predicates on latitude/longitude

## Related documentation

- [Access data](../access-data.md): Information on accessing and downloading datasets
- [Data pipeline](../how-to/data-pipeline.md): How the outputs are produced and where they are stored
